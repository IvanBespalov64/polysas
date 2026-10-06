"""Fresh generation and shared five-question judging of archived GPT-2 models."""
import concurrent.futures as cf
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.polymer_rl_judge.run_grid import audit
from src.scoring import is_polymer_smiles, parse_mol

MODELS = {
    'original_gpt2': 'poge/data/sft',
    'old_grpo_good325': 'results_v3/poge_grpo_good325/best_agent',
    'old_grpo_kl28_v2': 'results_v3/poge_grpo_extract_klt28_v2/best_agent',
    'old_sft_good325': 'results_v3/poge_sft_dpo_good325/sft',
    'old_dpo_good325': 'results_v3/poge_sft_dpo_good325/dpo',
    'new_grpo_weighted': 'results_v3/llm_judge_rl/pilot_seed42/grpo_weighted/best_agent',
}
BASE = ROOT / 'results_v3/llm_judge_rl/model_comparison_seed424242'


def generate(checkpoint, out):
    import torch
    from transformers import GPT2LMHeadModel
    from run_poge_ppo import TokenizerWrapper, set_seed, generate_batch, decode_smiles, save_jsonl
    set_seed(424242)
    model = GPT2LMHeadModel.from_pretrained(str(ROOT / checkpoint)).to('cuda').eval()
    tokenizer = TokenizerWrapper(str(ROOT / 'poge/data/smiles_bpe_tokenizer_543.model'))
    seq, _, spec = generate_batch(model, tokenizer, 64, torch.device('cuda'), 1.2)
    smiles = decode_smiles(tokenizer, seq, spec['pad'], spec['eos'], spec['bos'])
    save_jsonl(out / 'final_sample.jsonl', [{'smiles': s, 'valid': is_polymer_smiles(s)} for s in smiles])
    del model, seq
    torch.cuda.empty_cache()


def diversity(path):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    mols = [parse_mol(r['smiles']) for r in rows if is_polymer_smiles(r['smiles'])]
    canonical = [Chem.MolToSmiles(m) for m in mols]
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fingerprints = [generator.GetFingerprint(m) for m in mols]
    distances = [1 - similarity for i, fp in enumerate(fingerprints)
                 for similarity in DataStructs.BulkTanimotoSimilarity(fp, fingerprints[:i])]
    return {'canonical_unique_valid': len(set(canonical)),
            'canonical_unique_fraction_valid': len(set(canonical)) / len(mols) if mols else 0,
            'internal_diversity_valid': sum(distances) / len(distances) if distances else None}


def write_report(results):
    import csv
    records = []
    lines = ['# GPT-2 comparison', '',
             'Fresh 64 samples per checkpoint; seed 424242; temperature 1.2; identical top-p/top-k and length limits.',
             'Scores include invalid generations as zero. DeepSeek is the training judge; Qwen is the independent model audit.',
             'Original GPT-2 means the PoGE pretrained polymer prior (directory poge/data/sft), not a randomly initialized network.',
             'One generation seed; this pilot does not establish statistical significance or laboratory synthesizability.', '',
             '| Model | Valid % | Unique among valid % | IntDiv | DeepSeek weighted | Qwen weighted | Qwen strict % |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name in MODELS:
        if name not in results or results[name]['status'] != 'complete':
            continue
        m = results[name]['metrics']
        record = {'model': name, 'checkpoint': MODELS[name], 'n': m['n'],
                  'valid_fraction': m['valid_fraction'], **m['diversity'],
                  'deepseek_weighted': m['train']['weighted_reward'],
                  'qwen_weighted': m['audit']['weighted_reward'],
                  'qwen_strict': m['audit']['strict_feasibility_rate']}
        records.append(record)
        div = record['internal_diversity_valid']
        lines.append(f"| {name} | {100*m['valid_fraction']:.1f} | {100*record['canonical_unique_fraction_valid']:.1f} | {div if div is None else round(div,3)} | {record['deepseek_weighted']:.3f} | {record['qwen_weighted']:.3f} | {100*record['qwen_strict']:.1f} |")
    (BASE / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    (BASE / 'status.json').write_text(json.dumps(results, indent=2))
    if records:
        with (BASE / 'comparison.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    (BASE / 'config.json').write_text(json.dumps({'models': MODELS, 'seed': 424242, 'samples_per_model': 64,
        'weights': [.2, .35, .2, .25], 'checkpoint_selection': 'Archived best_agent/SFT/DPO; no selection on new judges.'}, indent=2))
    # Generate sequentially: shared CUDA and RNG must not race across models.
    for name, checkpoint in MODELS.items():
        out = BASE / name; out.mkdir(exist_ok=True)
        if not (out / 'final_sample.jsonl').exists():
            generate(checkpoint, out)
        print('GENERATED', name, flush=True)
    def evaluate(name):
        out = BASE / name
        metrics_file = out / 'audit_metrics.json'
        metrics = json.loads(metrics_file.read_text()) if metrics_file.exists() else audit(out / 'final_sample.jsonl')
        metrics['diversity'] = diversity(out / 'final_sample.jsonl')
        metrics_file.write_text(json.dumps(metrics, indent=2))
        return name, {'status': 'complete', 'metrics': metrics}
    results = {}
    write_report(results)
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(evaluate, name): name for name in MODELS}
        for future in cf.as_completed(futures):
            try:
                name, result = future.result()
            except Exception as exc:
                name, result = futures[future], {'status': 'failed', 'error': str(exc)}
            results[name] = result; write_report(results)
            print('EVALUATED', name, result['status'], flush=True)
    if any(r['status'] != 'complete' for r in results.values()):
        raise SystemExit(1)
    print('COMPARISON_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
