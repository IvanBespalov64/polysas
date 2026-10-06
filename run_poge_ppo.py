"""PPO extraction of a specialized polymer generator from PoGE.

PoGE (GPT-2, 6×256) is the frozen prior / teacher. A copy is the trainable
agent. The reward is the PolySAS ExtraTrees scoring function (expected
expert score, normalized to [0, 1]). Invalid non-polymers get reward 0.

This follows the polymer / molecule RL literature:

* Olivecrona et al., J. Cheminform. 2017 — REINVENT: prior + scoring function
* Loeffler et al., J. Cheminform. 2024 — REINVENT 4 (same augmented-likelihood idea)
* PolyRL (Digital Discovery 2025) — GPT-2 polymer generator + PPO/REINFORCE
  with a surrogate property model as reward
* Schulman et al. 2017 — PPO-clip
* Czarnecki / PPD 2024 — Proximal Policy Distillation: PPO + KL(teacher)

The extracted agent is kept close to PoGE by a token-level KL penalty, so
generation stays in the polymer manifold while the scoring function pulls
toward high-score structures.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import random
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.scoring import ScoringFunction, is_polymer_smiles


def _load_poge_module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "poge" / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_tok_mod = _load_poge_module("poge_tokenizer", "src/tokenizer.py")
TokenizerWrapper = _tok_mod.TokenizerWrapper


POGE_GEN_PARAMS = {
    "top_p": 0.984812443971915,
    "top_k": 398,
    "temperature": 1.2145357744010563,
    "max_new_tokens": 255,
}


class ValueHead(nn.Module):
    """Scalar critic on the last non-pad hidden state."""

    def __init__(self, n_embd: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, n_embd),
            nn.Tanh(),
            nn.Linear(n_embd, 1),
        )

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        lengths = attention_mask.sum(dim=1) - 1
        lengths = lengths.clamp(min=0)
        idx = lengths.view(-1, 1, 1).expand(-1, 1, hidden.size(-1))
        pooled = hidden.gather(1, idx).squeeze(1)
        return self.net(pooled).squeeze(-1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def decode_smiles(tokenizer, sequences: torch.Tensor, pad_id: int, eos_id: int, bos_id: int) -> list:
    cpu = sequences.detach().cpu().tolist()
    out = []
    for ids in cpu:
        trimmed = []
        for tok in ids:
            if tok == bos_id:
                continue
            if tok == pad_id or tok == eos_id:
                break
            trimmed.append(tok)
        out.append(tokenizer.tokenizer.decode(trimmed))
    return out


@torch.no_grad()
def generate_batch(model, tokenizer, batch_size: int, device: torch.device, temperature: float):
    bos = model.config.bos_token_id
    eos = model.config.eos_token_id
    pad = tokenizer.pad_token_id
    if pad is None or pad < 0 or pad == eos:
        pad = eos
    input_ids = torch.full((batch_size, 1), bos, dtype=torch.long, device=device)
    attn0 = torch.ones_like(input_ids)
    sequences = model.generate(
        input_ids,
        attention_mask=attn0,
        do_sample=True,
        pad_token_id=pad,
        eos_token_id=eos,
        bos_token_id=bos,
        top_p=POGE_GEN_PARAMS["top_p"],
        top_k=POGE_GEN_PARAMS["top_k"],
        temperature=temperature,
        max_new_tokens=POGE_GEN_PARAMS["max_new_tokens"],
    )
    attention_mask = (sequences != pad).to(torch.long)
    return sequences, attention_mask, {"bos": bos, "eos": eos, "pad": pad}


def token_logprobs(model, sequences: torch.Tensor, attention_mask: torch.Tensor):
    """Per-token log π(a_t | s_t) for t = 1..T-1, plus last hidden states."""
    outputs = model(input_ids=sequences, attention_mask=attention_mask, output_hidden_states=True)
    logits = outputs.logits[:, :-1, :]
    targets = sequences[:, 1:]
    logp = F.log_softmax(logits, dim=-1)
    token_lp = logp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mask = attention_mask[:, 1:].to(logp.dtype)
    hidden = outputs.hidden_states[-1]
    return token_lp, mask, hidden


def ppo_loss(
    token_lp: torch.Tensor,
    old_lp: torch.Tensor,
    mask: torch.Tensor,
    advantages: torch.Tensor,
    clip: float,
):
    """Token-level PPO-clip; advantage is broadcast across the sequence."""
    adv = advantages.unsqueeze(1)
    ratio = torch.exp((token_lp - old_lp).clamp(-20, 20))
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv
    surr = torch.min(unclipped, clipped)
    denom = mask.sum().clamp(min=1.0)
    return -(surr * mask).sum() / denom


def kl_to_prior(agent_lp: torch.Tensor, prior_lp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    kl = (agent_lp - prior_lp) * mask
    denom = mask.sum().clamp(min=1.0)
    return kl.sum() / denom


def entropy_of(token_lp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum().clamp(min=1.0)
    return -(token_lp * mask).sum() / denom


def evaluate_batch(smiles, rewards, labeled: set) -> dict:
    n = len(smiles)
    valid = sum(is_polymer_smiles(s) for s in smiles)
    uniq = len(set(smiles))
    novel = sum(s not in labeled for s in smiles)
    return {
        "n": n,
        "valid": valid / max(n, 1),
        "unique": uniq / max(n, 1),
        "novel_vs_labeled": novel / max(n, 1),
        "reward_mean": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "reward_max": float(np.max(rewards)),
        "reward_p90": float(np.quantile(rewards, 0.9)),
    }


def save_jsonl(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def main():
    parser = argparse.ArgumentParser(description="PPO extraction of a scorer-aligned agent from PoGE")
    parser.add_argument("--scorer", choices=["full500", "good325", "llm"], default="good325",
                        help="Which scoring function provides the reward")
    parser.add_argument("--reward-mode", choices=["expected", "high", "class", "smooth"], default="expected")
    parser.add_argument("--score-temp", type=float, default=None,
                        help=">1 flattens ExtraTrees class probs (smooth default 2.0)")
    parser.add_argument("--reward-power", type=float, default=None,
                        help="<1 concave map; unused by the smooth tanh preset")
    parser.add_argument("--reward-center", type=float, default=None,
                        help="tanh center; smooth default 0.27 = PoGE prior mean")
    parser.add_argument("--reward-tau", type=float, default=0.7,
                        help="tanh scale; larger = gentler slope")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--kl-coef", type=float, default=0.05,
                        help="Weight of KL(agent || PoGE prior), as in RLHF / PolyRL")
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--final-samples", type=int, default=256)
    args = parser.parse_args()
    if args.final_samples < 1:parser.error("final-samples must be positive")

    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.output_dir or ROOT / "results_v3" / f"poge_ppo_{args.scorer}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "config.json").open("w") as fh:
        json.dump(vars(args), fh, indent=2)

    if args.scorer == "llm":
        from experiments.polymer_rl_judge.bridge import JudgeScorer
        scorer = JudgeScorer()
        scorer_path = "LLM judge file queue"
    else:
        scorer_path = ROOT / "models" / f"{args.scorer}_et.joblib"
        if not scorer_path.exists():
            raise FileNotFoundError(f"Missing scorer {scorer_path}. Run train_scoring_functions.py first.")
        scorer = ScoringFunction.load(str(scorer_path))
    print(f"Loaded scorer {scorer.name} from {scorer_path}")
    print(f"Reward mode={args.reward_mode} score_temp={args.score_temp} "
          f"center={args.reward_center} tau={args.reward_tau}")
    reward_kw = dict(
        mode=args.reward_mode,
        score_temp=args.score_temp,
        reward_power=args.reward_power,
        center=args.reward_center,
        tau=args.reward_tau,
        return_raw=True,
    )

    labeled = set()
    csv_path = ROOT / "polysas_data_clear.csv"
    if csv_path.exists():
        import pandas as pd
        labeled = set(pd.read_csv(csv_path, index_col=0)["smiles"].astype(str))

    tok_path = ROOT / "poge" / "data" / "smiles_bpe_tokenizer_543.model"
    poge_dir = ROOT / "poge" / "data" / "sft"
    tokenizer = TokenizerWrapper(str(tok_path))

    print(f"Loading PoGE prior from {poge_dir} on {device}...")
    prior = GPT2LMHeadModel.from_pretrained(str(poge_dir)).to(device)
    prior.eval()
    for p in prior.parameters():
        p.requires_grad_(False)

    agent = GPT2LMHeadModel.from_pretrained(str(poge_dir)).to(device)
    agent.train()
    critic = ValueHead(agent.config.n_embd).to(device)

    params = list(agent.parameters()) + list(critic.parameters())
    optim = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    log_path = out_dir / "train_log.csv"
    with log_path.open("w", newline="") as fh:
        csv.writer(fh).writerow(
            ["step", "reward_mean", "reward_max", "score_mean", "valid", "unique",
             "kl", "policy_loss", "value_loss", "entropy", "lr"]
        )

    best_reward = -1e9
    t0 = time.time()

    for step in range(1, args.steps + 1):
        agent.eval()
        sequences, attn, spec = generate_batch(agent, tokenizer, args.batch_size, device, args.temperature)
        smiles = decode_smiles(tokenizer, sequences, spec["pad"], spec["eos"], spec["bos"])
        rewards_np, raw_np = scorer.reward(smiles, **reward_kw)
        rewards = torch.tensor(rewards_np, dtype=torch.float32, device=device)

        with torch.no_grad():
            old_lp, mask, hidden = token_logprobs(agent, sequences, attn)
            prior_lp, _, _ = token_logprobs(prior, sequences, attn)
            values = critic(hidden, attn)
            advantages = rewards - values
            adv_mean = advantages.mean()
            adv_std = advantages.std().clamp(min=1e-6)
            advantages = (advantages - adv_mean) / adv_std
            returns = rewards

        # Keep dropout off so the PPO ratio is computed against the same
        # distribution that produced `old_lp`; gradients still flow.
        agent.eval()
        critic.train()
        policy_loss_acc = 0.0
        value_loss_acc = 0.0
        kl_acc = 0.0
        ent_acc = 0.0
        for _ in range(args.ppo_epochs):
            token_lp, mask_t, hidden_t = token_logprobs(agent, sequences, attn)
            values_t = critic(hidden_t, attn)
            loss_pi = ppo_loss(token_lp, old_lp, mask_t, advantages.detach(), args.clip)
            loss_v = F.mse_loss(values_t, returns)
            kl = kl_to_prior(token_lp, prior_lp, mask_t)
            ent = entropy_of(token_lp, mask_t)
            loss = loss_pi + args.vf_coef * loss_v + args.kl_coef * kl - args.ent_coef * ent

            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, args.max_grad_norm)
            optim.step()

            policy_loss_acc += float(loss_pi.detach())
            value_loss_acc += float(loss_v.detach())
            kl_acc += float(kl.detach())
            ent_acc += float(ent.detach())

        n_ep = args.ppo_epochs
        stats = evaluate_batch(smiles, raw_np, labeled)
        row = {
            "step": step,
            "reward_mean": float(np.mean(rewards_np)),
            "reward_max": float(np.max(rewards_np)),
            "score_mean": stats["reward_mean"],
            "valid": stats["valid"],
            "unique": stats["unique"],
            "kl": kl_acc / n_ep,
            "policy_loss": policy_loss_acc / n_ep,
            "value_loss": value_loss_acc / n_ep,
            "entropy": ent_acc / n_ep,
            "lr": args.lr,
        }
        with log_path.open("a", newline="") as fh:
            csv.writer(fh).writerow([row[k] for k in
                                     ["step", "reward_mean", "reward_max", "score_mean", "valid", "unique",
                                      "kl", "policy_loss", "value_loss", "entropy", "lr"]])

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            elapsed = time.time() - t0
            print(
                f"[{step:04d}/{args.steps}] score={stats['reward_mean']:.3f} "
                f"R={row['reward_mean']:.3f} max={row['reward_max']:.3f} "
                f"valid={stats['valid']:.2f} uniq={stats['unique']:.2f} "
                f"kl={row['kl']:.4f} t={elapsed:.0f}s"
            )
            ranked = sorted(zip(smiles, raw_np, rewards_np), key=lambda x: -x[1])[:8]
            dump = [{"smiles": s, "reward": float(raw), "shaped": float(sh), "valid": is_polymer_smiles(s)}
                    for s, raw, sh in ranked]
            save_jsonl(out_dir / f"top_step_{step:04d}.jsonl", dump)

        if stats["reward_mean"] > best_reward:
            best_reward = stats["reward_mean"]
            ckpt = out_dir / "best_agent"
            agent.save_pretrained(ckpt)
            torch.save(critic.state_dict(), ckpt / "value_head.pt")

        if step % args.save_every == 0 or step == args.steps:
            ckpt = out_dir / f"ckpt_step_{step:04d}"
            agent.save_pretrained(ckpt)
            torch.save(critic.state_dict(), ckpt / "value_head.pt")

    # Final sample from the best agent
    print(f"\nSampling {args.final_samples} molecules from the extracted agent...")
    best_dir = out_dir / "best_agent"
    if best_dir.exists():
        agent = GPT2LMHeadModel.from_pretrained(str(best_dir)).to(device)
    agent.eval()
    all_s, all_raw, all_sh = [], [], []
    with torch.no_grad():
        for offset in range(0, args.final_samples, 64):
            seq, _, spec = generate_batch(agent, tokenizer, min(64, args.final_samples-offset), device, args.temperature)
            smi = decode_smiles(tokenizer, seq, spec["pad"], spec["eos"], spec["bos"])
            sh, raw = scorer.reward(smi, **reward_kw)
            all_s.extend(smi)
            all_raw.extend(raw.tolist())
            all_sh.extend(sh.tolist())
    final_stats = evaluate_batch(all_s, np.array(all_raw), labeled)
    final_stats["shaped_mean"] = float(np.mean(all_sh))
    print("Final sample:", {k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in final_stats.items()})
    ranked = sorted(zip(all_s, all_raw, all_sh), key=lambda x: -x[1])
    save_jsonl(
        out_dir / "final_sample.jsonl",
        [{"smiles": s, "reward": float(raw), "shaped": float(sh), "valid": is_polymer_smiles(s)}
         for s, raw, sh in ranked],
    )
    with (out_dir / "final_stats.json").open("w") as fh:
        json.dump(final_stats, fh, indent=2)
    print(f"Done. Artifacts in {out_dir}")


if __name__ == "__main__":
    main()
