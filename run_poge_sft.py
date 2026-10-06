"""SFT then DPO on high-scoring polymers harvested from PoGE RL runs.

SFT imitates unique SMILES with ExtraTrees reward ≥ ``--min-reward``.
DPO then prefers those over low-reward / prior samples (Rafailov et al. 2023).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import RDLogger
from transformers import GPT2LMHeadModel

RDLogger.DisableLog("rdApp.*")

from run_poge_grpo import uniqueness_bonus
from run_poge_ppo import (
    ROOT,
    TokenizerWrapper,
    decode_smiles,
    evaluate_batch,
    generate_batch,
    save_jsonl,
    set_seed,
    token_logprobs,
)
from src.scoring import ScoringFunction, is_polymer_smiles


def harvest(paths: list[Path], min_reward: float, max_reject: float) -> tuple[list[str], list[str], dict]:
    chosen: dict[str, float] = {}
    rejected: dict[str, float] = {}
    n_rows = 0
    for path in paths:
        if not path.exists():
            continue
        with path.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                n_rows += 1
                smi = str(row.get("smiles", ""))
                if not is_polymer_smiles(smi):
                    continue
                r = float(row.get("reward", 0.0))
                if r >= min_reward:
                    chosen[smi] = max(r, chosen.get(smi, -1.0))
                elif r <= max_reject:
                    rejected[smi] = min(r, rejected.get(smi, 1.0)) if smi in rejected else r
    meta = {"n_rows": n_rows, "n_chosen": len(chosen), "n_rejected": len(rejected),
            "chosen_mean": float(np.mean(list(chosen.values()))) if chosen else 0.0}
    ch = [s for s, _ in sorted(chosen.items(), key=lambda x: -x[1])]
    rj = list(rejected.keys())
    return ch, rj, meta


def encode_batch(tokenizer, smiles: list[str], device, max_length: int = 256):
    enc = tokenizer.encode(smiles, add_special_tokens=True, max_length=max_length)
    ids = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)
    if (ids < 0).any():
        eos = tokenizer.tokenizer.eos_id()
        ids = ids.masked_fill(ids < 0, eos)
    labels = ids.clone()
    labels = labels.masked_fill(mask == 0, -100)
    return ids, mask, labels


def seq_logprob(model, ids, mask) -> torch.Tensor:
    token_lp, m, _ = token_logprobs(model, ids, mask)
    return (token_lp * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def sample_eval(model, tokenizer, scorer, labeled, device, n: int, temperature: float) -> tuple[list[dict], dict]:
    model.eval()
    smiles, raws = [], []
    left = n
    with torch.no_grad():
        while left > 0:
            bs = min(64, left)
            seq, _, spec = generate_batch(model, tokenizer, bs, device, temperature)
            smi = decode_smiles(tokenizer, seq, spec["pad"], spec["eos"], spec["bos"])
            _, raw = scorer.reward(smi, mode="expected", return_raw=True)
            smiles.extend(smi)
            raws.extend(np.asarray(raw).tolist())
            left -= bs
    stats = evaluate_batch(smiles, np.array(raws), labeled)
    _, intdiv = uniqueness_bonus(smiles)
    stats["intdiv"] = intdiv
    rows = [{"smiles": s, "reward": float(r), "valid": is_polymer_smiles(s)}
            for s, r in zip(smiles, raws)]
    rows.sort(key=lambda x: -x["reward"])
    return rows, stats


def main():
    p = argparse.ArgumentParser(description="SFT+DPO extraction from high-reward RL polymers")
    p.add_argument("--scorer", choices=["full500", "good325"], default="good325")
    p.add_argument("--min-reward", type=float, default=0.7)
    p.add_argument("--max-reject", type=float, default=0.35)
    p.add_argument("--prior-frac", type=float, default=0.2)
    p.add_argument("--sft-epochs", type=int, default=12)
    p.add_argument("--sft-batch", type=int, default=32)
    p.add_argument("--sft-lr", type=float, default=2e-5)
    p.add_argument("--dpo-steps", type=int, default=200)
    p.add_argument("--dpo-batch", type=int, default=16)
    p.add_argument("--dpo-lr", type=float, default=1e-5)
    p.add_argument("--dpo-beta", type=float, default=0.1)
    p.add_argument("--n-eval", type=int, default=256)
    p.add_argument("--temperature", type=float, default=1.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output-dir", default=None)
    args = p.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output_dir or ROOT / "results_v3" / "poge_sft_dpo_good325")
    out_dir.mkdir(parents=True, exist_ok=True)

    jsonls = sorted(ROOT.glob("results_v3/**/*.jsonl"))
    chosen, rejected, meta = harvest(jsonls, args.min_reward, args.max_reject)
    print(f"Harvested chosen={meta['n_chosen']} (mean ET={meta['chosen_mean']:.3f}) "
          f"rejected={meta['n_rejected']} from {meta['n_rows']} rows")
    if len(chosen) < 16:
        raise RuntimeError("Not enough high-reward SMILES for SFT")

    prior_path = ROOT / "results_v3" / "poge_prior_sample.jsonl"
    prior_smi = []
    if prior_path.exists():
        for line in prior_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            s = row.get("smiles", "")
            if is_polymer_smiles(s):
                prior_smi.append(s)
                if float(row.get("reward", 1.0)) <= args.max_reject:
                    rejected.append(s)
    rejected = list(dict.fromkeys(rejected))
    if not rejected:
        rejected = prior_smi[: max(32, len(chosen))]
    print(f"Prior polymers={len(prior_smi)}  DPO rejected pool={len(rejected)}")

    scorer = ScoringFunction.load(str(ROOT / "models" / f"{args.scorer}_et.joblib"))
    tokenizer = TokenizerWrapper(str(ROOT / "poge" / "data" / "smiles_bpe_tokenizer_543.model"))
    labeled: set[str] = set()
    csv_path = ROOT / "polysas_data_clear.csv"
    if csv_path.exists():
        import pandas as pd
        labeled = set(pd.read_csv(csv_path, index_col=0)["smiles"].astype(str))

    model = GPT2LMHeadModel.from_pretrained(str(ROOT / "poge" / "data" / "sft")).to(device)
    model.train()
    optim = torch.optim.AdamW(model.parameters(), lr=args.sft_lr, betas=(0.9, 0.95), weight_decay=0.01)

    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    n_sft = 0
    for epoch in range(1, args.sft_epochs + 1):
        mix = list(chosen)
        n_prior = int(len(mix) * args.prior_frac) if prior_smi else 0
        if n_prior:
            mix = mix + rng.choice(prior_smi, size=min(n_prior, len(prior_smi)), replace=True).tolist()
        rng.shuffle(mix)
        losses = []
        for i in range(0, len(mix), args.sft_batch):
            batch = mix[i:i + args.sft_batch]
            ids, mask, labels = encode_batch(tokenizer, batch, device)
            out = model(input_ids=ids, attention_mask=mask, labels=labels)
            optim.zero_grad(set_to_none=True)
            out.loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            losses.append(float(out.loss.detach()))
            n_sft += 1
        print(f"[SFT {epoch:02d}/{args.sft_epochs}] loss={np.mean(losses):.4f} n={len(mix)} t={time.time()-t0:.0f}s")

    model.save_pretrained(out_dir / "sft")
    sft_rows, sft_stats = sample_eval(model, tokenizer, scorer, labeled, device, args.n_eval, args.temperature)
    save_jsonl(out_dir / "sft_sample.jsonl", sft_rows)
    print("SFT sample:", {k: round(v, 4) if isinstance(v, float) else v for k, v in sft_stats.items()})

    # DPO against frozen SFT-ref? Standard is freeze the *original* prior as reference.
    ref = GPT2LMHeadModel.from_pretrained(str(ROOT / "poge" / "data" / "sft")).to(device)
    ref.eval()
    for p_ in ref.parameters():
        p_.requires_grad_(False)

    model.train()
    optim = torch.optim.AdamW(model.parameters(), lr=args.dpo_lr, betas=(0.9, 0.95), weight_decay=0.01)
    dpo_losses = []
    for step in range(1, args.dpo_steps + 1):
        yw = rng.choice(chosen, size=args.dpo_batch, replace=True).tolist()
        yl = rng.choice(rejected, size=args.dpo_batch, replace=True).tolist()
        ids_w, mask_w, _ = encode_batch(tokenizer, yw, device)
        ids_l, mask_l, _ = encode_batch(tokenizer, yl, device)
        logp_w = seq_logprob(model, ids_w, mask_w)
        logp_l = seq_logprob(model, ids_l, mask_l)
        with torch.no_grad():
            ref_w = seq_logprob(ref, ids_w, mask_w)
            ref_l = seq_logprob(ref, ids_l, mask_l)
        delta = (logp_w - logp_l) - (ref_w - ref_l)
        loss = -F.logsigmoid(args.dpo_beta * delta).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        dpo_losses.append(float(loss.detach()))
        if step == 1 or step % 40 == 0 or step == args.dpo_steps:
            print(f"[DPO {step:04d}/{args.dpo_steps}] loss={np.mean(dpo_losses[-40:]):.4f} "
                  f"Δ={float(delta.mean()):.3f} t={time.time()-t0:.0f}s")

    model.save_pretrained(out_dir / "dpo")
    dpo_rows, dpo_stats = sample_eval(model, tokenizer, scorer, labeled, device, args.n_eval, args.temperature)
    save_jsonl(out_dir / "dpo_sample.jsonl", dpo_rows)
    print("DPO sample:", {k: round(v, 4) if isinstance(v, float) else v for k, v in dpo_stats.items()})

    final = {
        "harvest": meta,
        "sft": sft_stats,
        "dpo": dpo_stats,
        "wall_s": time.time() - t0,
        "args": vars(args),
    }
    with (out_dir / "final_stats.json").open("w") as fh:
        json.dump(final, fh, indent=2)
    save_jsonl(out_dir / "final_sample.jsonl", dpo_rows)
    print(f"Done. Artifacts in {out_dir}")


if __name__ == "__main__":
    main()
