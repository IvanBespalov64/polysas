"""GRPO extraction of a specialized polymer generator from PoGE.

DeepSeek-style Group Relative Policy Optimization (Shao et al. 2024):
no learned critic. For each batch (one unconditional BOS prompt) we sample
G completions and set

    A_i = (r_i - mean_G(r)) / std_G(r)

so the baseline is the group itself. Optional diversity bonus (leave-one-out
mean Tanimoto distance, in the spirit of SGRPO / utility–diversity RL) is
added to the scoring-function reward before grouping.

The extracted agent is kept close to PoGE by a **target KL**: we adapt β so
KL(π_agent || π_PoGE) stays near `--kl-target`. Without that controller a
fixed β=0.05 loses to the scoring function and the run is ordinary RL
finetuning, not extraction.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

from run_poge_ppo import (
    ROOT,
    decode_smiles,
    entropy_of,
    evaluate_batch,
    generate_batch,
    kl_to_prior,
    save_jsonl,
    set_seed,
    token_logprobs,
)
from src.scoring import (
    ScoringFunction,
    MPOReward,
    ScaffoldMemory,
    _morgan_bits,
    is_polymer_smiles,
    parse_mol,
)
from transformers import GPT2LMHeadModel


def gpu_mem_mb() -> dict:
    if not torch.cuda.is_available():
        return {"allocated": 0.0, "reserved": 0.0, "peak": 0.0}
    return {
        "allocated": torch.cuda.memory_allocated() / 1024**2,
        "reserved": torch.cuda.memory_reserved() / 1024**2,
        "peak": torch.cuda.max_memory_allocated() / 1024**2,
    }


def pairwise_tanimoto(fps: np.ndarray) -> np.ndarray:
    dots = fps @ fps.T
    norms = fps.sum(axis=1)
    den = norms[:, None] + norms[None, :] - dots
    return np.divide(dots, np.maximum(den, 1e-9))


def uniqueness_bonus(smiles: list[str]) -> tuple[np.ndarray, float]:
    """Leave-one-out (1 - mean Tanimoto) for valid polymers; IntDiv on the side."""
    n = len(smiles)
    bonus = np.zeros(n, dtype=np.float64)
    idx, fps = [], []
    for i, s in enumerate(smiles):
        if not is_polymer_smiles(s):
            continue
        mol = parse_mol(s)
        if mol is None:
            continue
        idx.append(i)
        fps.append(_morgan_bits(mol))
    if len(fps) < 2:
        return bonus, 0.0
    X = np.stack(fps)
    sim = pairwise_tanimoto(X)
    tri = sim[np.triu_indices(len(fps), k=1)]
    intdiv = float(1.0 - tri.mean()) if len(tri) else 0.0
    np.fill_diagonal(sim, 0.0)
    uniq = 1.0 - sim.sum(axis=1) / (len(fps) - 1)
    for i, u in zip(idx, uniq):
        bonus[i] = float(u)
    return bonus, intdiv


class FingerprintMemory:
    """Rolling archive of generated polymers for novelty search."""

    def __init__(self, cap: int = 1024):
        self.cap = cap
        self.fps: list[np.ndarray] = []

    def novelty(self, smiles: list[str]) -> np.ndarray:
        """1 - max Tanimoto to memory. Empty memory → 1 for valid polymers."""
        n = len(smiles)
        out = np.zeros(n, dtype=np.float64)
        new_fps = []
        mem = np.stack(self.fps) if self.fps else None
        for i, s in enumerate(smiles):
            if not is_polymer_smiles(s):
                continue
            mol = parse_mol(s)
            if mol is None:
                continue
            fp = _morgan_bits(mol)
            new_fps.append(fp)
            if mem is None:
                out[i] = 1.0
            else:
                dots = mem @ fp
                norms = mem.sum(axis=1)
                den = norms + fp.sum() - dots
                sim = np.divide(dots, np.maximum(den, 1e-9))
                out[i] = float(1.0 - sim.max())
        if new_fps:
            self.fps.extend(new_fps)
            if len(self.fps) > self.cap:
                self.fps = self.fps[-self.cap:]
        return out


def adapt_kl_coef(kl_coef: float, kl: float, target: float, lo: float = 0.03, hi: float = 2.0) -> float:
    """RLHF-style controller: keep KL(agent || PoGE) near a target."""
    if target is None or target <= 0:
        return kl_coef
    if kl > 1.2 * target:
        return min(hi, kl_coef * 1.15)
    if kl < 0.8 * target:
        return max(lo, kl_coef / 1.15)
    return kl_coef


def group_advantages(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    """Standardize rewards within groups of ``group_size`` (last group may be smaller)."""
    b = rewards.numel()
    gs = group_size if group_size > 0 else b
    chunks = []
    for start in range(0, b, gs):
        r = rewards[start:start + gs]
        if r.numel() == 1:
            chunks.append(r.new_zeros(1))
            continue
        std = r.std(unbiased=False).clamp(min=1e-6)
        chunks.append((r - r.mean()) / std)
    return torch.cat(chunks)


def grpo_loss(token_lp, old_lp, mask, advantages, clip: float):
    """Per-sequence mean of clipped surrogate, then mean over the group."""
    adv = advantages.unsqueeze(1)
    ratio = torch.exp((token_lp - old_lp).clamp(-20, 20))
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv
    surr = torch.min(unclipped, clipped)
    per_seq = (surr * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
    return -per_seq.mean()


def main():
    parser = argparse.ArgumentParser(description="GRPO extraction from PoGE")
    parser.add_argument("--scorer", choices=["full500", "good325", "llm"], default="good325")
    parser.add_argument("--reward-mode", choices=["expected", "high", "class", "smooth", "mpo"], default="expected")
    parser.add_argument("--score-temp", type=float, default=None)
    parser.add_argument("--reward-power", type=float, default=None)
    parser.add_argument("--reward-center", type=float, default=None)
    parser.add_argument("--reward-tau", type=float, default=0.7)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--group-size", type=int, default=64,
                        help="GRPO group size G; batch is split into B/G groups")
    parser.add_argument("--grpo-epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--kl-target", type=float, default=None,
                        help="If set, adapt kl-coef to hold KL(agent||PoGE) near this value")
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--diversity-coef", type=float, default=0.0,
                        help="Weight of leave-one-out Tanimoto uniqueness bonus")
    parser.add_argument("--novelty-coef", type=float, default=0.0,
                        help="Weight of 1 - max Tanimoto to a rolling generation memory")
    parser.add_argument("--memory-size", type=int, default=1024)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=1.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--init-from", default=None,
                        help="Load agent weights from a checkpoint dir (for KL-drop restart)")
    parser.add_argument("--start-step", type=int, default=1)
    parser.add_argument("--scaffold-bucket", type=int, default=0,
                        help="REINVENT Murcko bucket size; 0 disables the diversity filter")
    parser.add_argument("--final-samples", type=int, default=256)
    args = parser.parse_args()
    if args.final_samples < 1:parser.error("final-samples must be positive")

    set_seed(args.seed)
    device = torch.device(args.device)
    tag = "div" if args.diversity_coef > 0 else "grpo"
    out_dir = Path(args.output_dir or ROOT / "results_v3" / f"poge_{tag}_{args.scorer}")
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
            raise FileNotFoundError(f"Missing scorer {scorer_path}")
        scorer = ScoringFunction.load(str(scorer_path))
    print(f"Loaded scorer {scorer.name} from {scorer_path}")
    mpo_scorer = None
    if args.reward_mode == "mpo":
        mpo_scorer = MPOReward.from_project(scorer, ROOT)
        print(f"MPO enabled: MW~{mpo_scorer.mw_mu:.0f}±{mpo_scorer.mw_sig:.0f} et_clip={mpo_scorer.et_clip}")
    buckets = ScaffoldMemory(args.scaffold_bucket) if args.scaffold_bucket > 0 else None
    if buckets:
        print(f"Scaffold memory bucket={args.scaffold_bucket}")
    print(f"GRPO G={args.group_size} diversity={args.diversity_coef} "
          f"novelty={args.novelty_coef} kl={args.kl_coef} kl_target={args.kl_target} "
          f"ent={args.ent_coef} T={args.temperature} reward={args.reward_mode}")
    reward_kw = dict(
        mode="expected" if args.reward_mode == "mpo" else args.reward_mode,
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

    from run_poge_ppo import TokenizerWrapper

    tok_path = ROOT / "poge" / "data" / "smiles_bpe_tokenizer_543.model"
    poge_dir = ROOT / "poge" / "data" / "sft"
    tokenizer = TokenizerWrapper(str(tok_path))

    print(f"Loading PoGE prior from {poge_dir} on {device}...")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    prior = GPT2LMHeadModel.from_pretrained(str(poge_dir)).to(device)
    prior.eval()
    for p in prior.parameters():
        p.requires_grad_(False)

    agent = GPT2LMHeadModel.from_pretrained(str(poge_dir)).to(device)
    if args.init_from:
        print(f"Restart: loading agent from {args.init_from} at step {args.start_step}")
        agent = GPT2LMHeadModel.from_pretrained(args.init_from).to(device)
    agent.train()
    optim = torch.optim.AdamW(agent.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    log_path = out_dir / "train_log.csv"
    new_log = args.start_step <= 1 or not log_path.exists()
    if new_log:
        with log_path.open("w", newline="") as fh:
            csv.writer(fh).writerow(
                ["step", "reward_mean", "reward_max", "score_mean", "valid", "unique",
                 "intdiv", "novelty", "kl", "kl_coef", "policy_loss", "entropy", "gpu_peak_mb", "lr"]
            )

    best_reward = -1e9
    best_extract = -1e9
    kl_coef = float(args.kl_coef)
    memory = FingerprintMemory(args.memory_size) if args.novelty_coef > 0 else None
    t0 = time.time()

    for step in range(args.start_step, args.steps + 1):
        agent.eval()
        sequences, attn, spec = generate_batch(agent, tokenizer, args.batch_size, device, args.temperature)
        smiles = decode_smiles(tokenizer, sequences, spec["pad"], spec["eos"], spec["bos"])
        if mpo_scorer is not None:
            shaped_np, raw_np, _ = mpo_scorer.reward(smiles, return_raw=True)
        else:
            shaped_np, raw_np = scorer.reward(smiles, **reward_kw)
        if buckets is not None:
            shaped_np = shaped_np * buckets.multiplier(smiles, shaped_np)
        div_np, intdiv = uniqueness_bonus(smiles)
        nov_np = memory.novelty(smiles) if memory is not None else np.zeros(len(smiles))
        rewards_np = shaped_np + args.diversity_coef * div_np + args.novelty_coef * nov_np
        rewards = torch.tensor(rewards_np, dtype=torch.float32, device=device)

        with torch.no_grad():
            old_lp, mask, _ = token_logprobs(agent, sequences, attn)
            prior_lp, _, _ = token_logprobs(prior, sequences, attn)
            advantages = group_advantages(rewards, args.group_size)

        policy_loss_acc = 0.0
        kl_acc = 0.0
        ent_acc = 0.0
        for _ in range(args.grpo_epochs):
            token_lp, mask_t, _ = token_logprobs(agent, sequences, attn)
            loss_pi = grpo_loss(token_lp, old_lp, mask_t, advantages.detach(), args.clip)
            kl = kl_to_prior(token_lp, prior_lp, mask_t)
            ent = entropy_of(token_lp, mask_t)
            loss = loss_pi + kl_coef * kl - args.ent_coef * ent

            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
            optim.step()

            policy_loss_acc += float(loss_pi.detach())
            kl_acc += float(kl.detach())
            ent_acc += float(ent.detach())

        n_ep = args.grpo_epochs
        kl_mean = kl_acc / n_ep
        kl_coef = adapt_kl_coef(kl_coef, kl_mean, args.kl_target)
        stats = evaluate_batch(smiles, raw_np, labeled)
        mem = gpu_mem_mb()
        row = {
            "step": step,
            "reward_mean": float(np.mean(rewards_np)),
            "reward_max": float(np.max(rewards_np)),
            "score_mean": stats["reward_mean"],
            "valid": stats["valid"],
            "unique": stats["unique"],
            "intdiv": intdiv,
            "novelty": float(np.mean(nov_np)),
            "kl": kl_mean,
            "kl_coef": kl_coef,
            "policy_loss": policy_loss_acc / n_ep,
            "entropy": ent_acc / n_ep,
            "gpu_peak_mb": mem["peak"],
            "lr": args.lr,
        }
        with log_path.open("a", newline="") as fh:
            csv.writer(fh).writerow([row[k] for k in
                                     ["step", "reward_mean", "reward_max", "score_mean", "valid",
                                      "unique", "intdiv", "novelty", "kl", "kl_coef",
                                      "policy_loss", "entropy", "gpu_peak_mb", "lr"]])

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            elapsed = time.time() - t0
            print(
                f"[{step:04d}/{args.steps}] score={stats['reward_mean']:.3f} "
                f"R={row['reward_mean']:.3f} valid={stats['valid']:.2f} "
                f"uniq={stats['unique']:.2f} intdiv={intdiv:.3f} "
                f"nov={row['novelty']:.3f} kl={kl_mean:.4f} β={kl_coef:.3f} "
                f"t={elapsed:.0f}s"
            )
            ranked = sorted(zip(smiles, raw_np, rewards_np), key=lambda x: -x[1])[:8]
            dump = [{"smiles": s, "reward": float(raw), "shaped": float(sh), "valid": is_polymer_smiles(s)}
                    for s, raw, sh in ranked]
            save_jsonl(out_dir / f"top_step_{step:04d}.jsonl", dump)

        extract = stats["reward_mean"] + 0.4 * intdiv
        if args.kl_target:
            extract -= max(0.0, kl_mean - args.kl_target)
        if extract > best_extract:
            best_extract = extract
            agent.save_pretrained(out_dir / "best_agent")

        if stats["reward_mean"] > best_reward:
            best_reward = stats["reward_mean"]
            agent.save_pretrained(out_dir / "best_score_agent")

        if step % args.save_every == 0 or step == args.steps:
            agent.save_pretrained(out_dir / f"ckpt_step_{step:04d}")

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
            if mpo_scorer is not None:
                sh, raw, _ = mpo_scorer.reward(smi, return_raw=True)
            else:
                sh, raw = scorer.reward(smi, **reward_kw)
            all_s.extend(smi)
            all_raw.extend(np.asarray(raw).tolist())
            all_sh.extend(np.asarray(sh).tolist())
    final_stats = evaluate_batch(all_s, np.array(all_raw), labeled)
    _, intdiv = uniqueness_bonus(all_s)
    final_stats["intdiv"] = intdiv
    final_stats["shaped_mean"] = float(np.mean(all_sh))
    final_stats["kl_target"] = args.kl_target
    final_stats["extract_metric"] = best_extract
    final_stats["gpu"] = gpu_mem_mb()
    final_stats["wall_s"] = time.time() - t0
    print("Final sample:", {k: (round(v, 4) if isinstance(v, float) else v)
                            for k, v in final_stats.items() if k != "gpu"})
    print("GPU peak:", final_stats["gpu"])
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
