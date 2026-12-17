"""PoGE alignment from released weights. No network unless --live is set."""
import argparse
import csv
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
import sentencepiece as spm
import torch
from torch.nn import functional as F
from transformers import GPT2Config, GPT2LMHeadModel
from safetensors.torch import load_file

KEYS = [f"question_{i}" for i in range(1, 6)]


def score(labels):
    if set(labels) != set(KEYS):
        raise ValueError("Expected five answers")
    values = [labels[k] for k in KEYS]
    if any(type(x) != int or not 1 <= x <= limit
           for x, limit in zip(values, [5, 5, 6, 5, 10])):
        raise ValueError("Invalid questionnaire answer")
    return sum(w * max(0, 1 - (x - 1) / n)
               for x, w, n in zip(values, [.20, .35, .20, .25], [3, 3, 4, 3]))


def template(stage, data):
    spec = json.loads(Path(__file__).with_name("judges.json").read_text())
    with (data / "questionnaire_demo_holdout_labels.csv").open() as fp:
        pool = {r["structure_id"]: r for r in csv.DictReader(fp) if r["split"] == "demo_pool"}
    messages = [dict(role="system", content=spec["prompt"])]
    for key in spec[stage]["examples"]:
        row = pool[key]
        labels = {q: int(float(row[f"q{i}"])) for i, q in enumerate(KEYS, 1)}
        score(labels)
        messages.extend([dict(role="user", content="SMILES: " + row["smiles"]),
                         dict(role="assistant", content=json.dumps(labels))])
    return dict(spec[stage]["settings"], messages=messages)


def canonical(smiles):
    from rdkit import Chem
    if smiles.count("*") != 2:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        mol = Chem.MolFromSmiles(smiles.replace("*", "[*]"))
    if mol is None:
        return None
    stars = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(stars) != 2 or any(a.GetDegree() != 1 for a in stars):
        return None
    if len({a.GetBonds()[0].GetBondType() for a in stars}) != 1:
        return None
    return Chem.MolToSmiles(mol)


def logp(model, tokens, mask):
    logits = model(input_ids=tokens, attention_mask=mask, use_cache=False).logits[:, :-1]
    return F.log_softmax(logits, dim=-1).gather(-1, tokens[:, 1:, None]).squeeze(-1)


def model_from(path, device):
    cfg = GPT2Config(n_layer=6, n_head=8, n_embd=256, n_positions=256,
                     vocab_size=546, bos_token_id=1, eos_token_id=2)
    model = GPT2LMHeadModel(cfg)
    missing, extra = model.load_state_dict(load_file(str(path)), strict=False)
    if extra or set(missing) - {"lm_head.weight"}:
        raise ValueError((missing, extra))
    model.tie_weights()
    return model.to(device)


def update(loss, agent, opt):
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite loss")
    opt.zero_grad()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(agent.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    return float(norm)


def dpo(args, prior, agent, tok, opt):
    pairs = json.loads((args.repo / "sampled_sbs_data.json").read_text())
    if [len(pairs[k]) for k in ("train", "val")] != [12189, 2239]:
        raise ValueError("Unexpected pair counts")

    def margin(batch, key):
        seq = tok.encode([r[key] for r in batch], add_bos=True, add_eos=True)
        x = torch.nn.utils.rnn.pad_sequence([torch.tensor(s[:256]) for s in seq],
                                            batch_first=True, padding_value=tok.pad_id()).to(args.device)
        mask = x.ne(tok.pad_id()).long()
        return ((logp(agent, x, mask) - logp(prior, x, mask)) * mask[:, 1:]).sum(1)

    for epoch in range(1 if args.smoke else 5):
        for split in ("train", "val"):
            train = split == "train"
            agent.train(train)
            rows = pairs[split][:4] if args.smoke else pairs[split]
            losses = []
            with torch.set_grad_enabled(train):
                for i in range(0, len(rows), 64):
                    batch = rows[i:i+64]
                    diff = margin(batch, "winner") - margin(batch, "loser")
                    loss = -F.logsigmoid((.1 * diff).clamp(-10, 10)).mean()
                    if train:
                        update(loss, agent, opt)
                    losses.append(loss.item())
            record(args, dict(epoch_index=epoch, split=split, loss=sum(losses)/len(losses)))
        agent.save_pretrained(args.out / f"epoch_{epoch}", safe_serialization=True)


def record(args, row):
    print(row, flush=True)
    with (args.out / "metrics.jsonl").open("a") as out:
        out.write(json.dumps(row) + "\n")


def grpo(args, prior, agent, tok, opt):
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.error")
    body = template(args.stage, args.data)
    (args.out / "request_template.json").write_text(json.dumps(body, ensure_ascii=False))
    cache = {}
    if args.replay:
        for line in args.replay.read_text().splitlines():
            r = json.loads(line)
            if r["model"] != body["model"]:
                raise ValueError("Judge model mismatch")
            cache[r["smiles"]] = score(r["answers"])

    def reward(smiles):
        key = canonical(smiles)
        if not key:
            return 0.
        if key in cache:
            return cache[key]
        if args.smoke:
            return 1 / (1 + len(key))
        if not args.live or len(cache) >= args.max_calls:
            raise RuntimeError("Missing cached answer or API call limit reached")
        messages = body["messages"] + [dict(role="user", content="SMILES: " + key)]
        request = Request("https://openrouter.ai/api/v1/chat/completions",
                          json.dumps(dict(body, messages=messages)).encode(),
                          {"Content-Type": "application/json",
                           "Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"]})
        with urlopen(request, timeout=180) as response:
            result = json.load(response)
        answers = json.loads(result["choices"][0]["message"]["content"])
        cache[key] = score(answers)
        with (args.out / "answers.jsonl").open("a") as fp:
            fp.write(json.dumps(dict(model=body["model"], smiles=key, answers=answers)) + "\n")
        return cache[key]

    agent.eval()
    pad = tok.pad_id() if tok.pad_id() >= 0 else 2
    for step in range(1, 2 if args.smoke else 49):
        bos = torch.ones((16, 1), dtype=torch.long, device=args.device)
        x = agent.generate(bos, attention_mask=torch.ones_like(bos), do_sample=True,
                           max_new_tokens=255, top_k=398, top_p=.984812443971915,
                           temperature=1.2, pad_token_id=pad, eos_token_id=2)
        strings = []
        for row in x.tolist():
            ids = []
            for t in row:
                if t in (pad, 2):
                    break
                if t != 1:
                    ids.append(t)
            strings.append(tok.decode(ids))
        rewards = [reward(s) for s in strings]
        (args.out / f"draws_{step:02}.json").write_text(json.dumps(dict(smiles=strings, rewards=rewards)))
        r = torch.tensor(rewards, device=args.device)
        adv = (r - r.mean()) / r.std(unbiased=False).clamp_min(1e-6)
        mask = x.ne(pad).long()
        m = mask[:, 1:]
        lp = logp(agent, x, mask)
        ref = logp(prior, x, mask)
        ratio = (lp - lp.detach()).clamp(-20, 20).exp()
        surrogate = torch.minimum(ratio * adv[:, None], ratio.clamp(.8, 1.2) * adv[:, None])
        policy = -((surrogate * m).sum(1) / m.sum(1).clamp_min(1)).mean()
        loss = policy + (((.05 * (lp - ref) + .01 * lp) * m).sum() / m.sum().clamp_min(1))
        norm = update(loss, agent, opt)
        record(args, dict(step=step, mean_reward=r.mean().item(), loss=loss.item(), gradient_norm=norm))
        if step % 16 == 0 or args.smoke:
            agent.save_pretrained(args.out / f"step_{step:02}", safe_serialization=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["dpo", "qwen", "grok"])
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--init", type=Path, help="Qwen step 48 safetensors for Grok")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-calls", type=int, default=0)
    args = parser.parse_args()
    if args.stage != "grok" and args.init:
        parser.error("--init applies to grok only")
    if args.stage != "dpo" and not (args.data and (args.live or args.replay or args.smoke)):
        parser.error("GRPO needs --data and one of --live, --replay or --smoke")
    if args.live and (args.max_calls < 1 or not os.getenv("OPENROUTER_API_KEY")):
        parser.error("Set OPENROUTER_API_KEY and a positive --max-calls")
    if args.stage == "dpo" and (args.replay or args.live):
        parser.error("DPO is offline")
    torch.manual_seed(20261008)
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "run.json").write_text(json.dumps(vars(args), default=str, indent=2))
    if args.smoke:
        print("TEST ONLY. GRPO uses a synthetic reward. Do not report as experimental results.")
    ckpt = args.repo / "checkpoints"
    tok = spm.SentencePieceProcessor(model_file=str(ckpt / "smiles_bpe_tokenizer_543.model"))
    base = ckpt / "model_poge_released.safetensors"
    prior = model_from(base, args.device).eval().requires_grad_(False)
    init = (args.init or ckpt / "model_poge_qwen_step48.safetensors") if args.stage == "grok" else base
    agent = model_from(init, args.device)
    opt = torch.optim.AdamW(agent.parameters(), lr=5e-7 if args.stage == "dpo" else 2e-6,
                            betas=(.9, .95), weight_decay=.01)
    (dpo if args.stage == "dpo" else grpo)(args, prior, agent, tok, opt)


if __name__ == "__main__":
    main()
