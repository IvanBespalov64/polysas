"""Common-seed selection, Qwen-only RL continuation and fresh-seed molecule audit."""
import concurrent.futures as cf
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Draw, rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.polymer_rl_judge.run_grid import audit
from experiments.polymer_rl_judge.compare_models import diversity
from experiments.polymer_rl_judge.bridge import QUEUE
from experiments.polymer_rl_judge.reward import aggregate
from src.scoring import is_polymer_smiles, parse_mol

BASE = ROOT / 'results_v3/llm_judge_rl/selection_continue_20261007'
SEEDS = [17001, 42001, 123001]
HOLDOUT_SEEDS = [17002, 42002, 123002]
N = 128
MODELS = {
    'original_gpt2': 'poge/data/sft',
    'old_sft': 'results_v3/poge_sft_dpo_good325/sft',
    'old_grpo': 'results_v3/poge_grpo_good325/best_agent',
    'old_grpo_kl': 'results_v3/poge_grpo_extract_klt28_v2/best_agent',
    **{'deep_' + arm: 'results_v3/llm_judge_rl/pilot_seed42/' + arm + '/best_agent'
       for arm in ['grpo_weighted', 'grpo_q1', 'ppo_mean']},
    **{'qwen_' + arm: 'results_v3/llm_judge_rl/qwen_train_seed42/' + arm + '/best_agent'
       for arm in ['grpo_weighted', 'grpo_q1', 'ppo_mean']},
}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def status(phase, **kwargs):
    dump(BASE / 'workflow_status.json', {'phase': phase, 'updated_at': time.time(), **kwargs})
    print('WORKFLOW', phase, json.dumps(kwargs), flush=True)


def generate(checkpoint, out, seed):
    if (out / 'final_sample.jsonl').exists():
        return
    import torch
    from transformers import GPT2LMHeadModel
    from run_poge_ppo import TokenizerWrapper, set_seed, generate_batch, decode_smiles, save_jsonl
    set_seed(seed)
    model = GPT2LMHeadModel.from_pretrained(str(checkpoint)).to('cuda').eval()
    tokenizer = TokenizerWrapper(str(ROOT / 'poge/data/smiles_bpe_tokenizer_543.model'))
    rows = []
    for offset in range(0, N, 64):
        seq, _, spec = generate_batch(model, tokenizer, min(64, N-offset), torch.device('cuda'), 1.2)
        rows += [{'smiles': s, 'valid': is_polymer_smiles(s)} for s in
                 decode_smiles(tokenizer, seq, spec['pad'], spec['eos'], spec['bos'])]
    out.mkdir(parents=True, exist_ok=True)
    save_jsonl(out / 'final_sample.jsonl', rows)
    dump(out / 'generation_config.json', {'seed': seed, 'n': N, 'checkpoint': str(checkpoint),
         'temperature': 1.2, 'top_p': .984812443971915, 'top_k': 398, 'max_new_tokens': 255})
    del model, seq
    torch.cuda.empty_cache()


def evaluate(out):
    p = out / 'audit_metrics.json'
    metrics = json.loads(p.read_text()) if p.exists() else audit(out / 'final_sample.jsonl')
    metrics['diversity'] = diversity(out / 'final_sample.jsonl')
    dump(p, metrics)
    return metrics


def evaluate_group(folder, models, seeds):
    jobs = []
    for name, checkpoint in models.items():
        for seed in seeds:
            out = folder / name / str(seed)
            generate(checkpoint, out, seed)
            jobs.append((name, seed, out))
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(evaluate, out): (name, seed) for name, seed, out in jobs}
        for done, future in enumerate(cf.as_completed(futures), 1):
            name, seed = futures[future]
            future.result()
            status('evaluating_' + folder.name, completed=done, total=len(jobs), model=name, seed=seed)
            if folder.name == 'selection':
                completed_models = {}
                for candidate in models:
                    files = [folder/candidate/str(s)/'audit_metrics.json' for s in seeds]
                    if all(p.exists() for p in files):
                        completed_models[candidate] = summarize_metrics([json.loads(p.read_text()) for p in files])
                if completed_models:
                    dump(BASE/'selection_partial.json', completed_models)
                    (BASE/'selection_progress.md').write_text('# Предварительное сравнение\n\n' + table(completed_models) + '\n')
    return {name: summarize_metrics([json.loads((folder / name / str(seed) / 'audit_metrics.json').read_text())
                                    for seed in seeds]) for name in models}


def summarize_metrics(metrics):
    qw = [m['train']['weighted_reward'] for m in metrics]
    ds = [m['audit']['weighted_reward'] for m in metrics]
    committee = [(a+b)/2 for a, b in zip(qw, ds)]
    result = {'qwen_mean': float(np.mean(qw)), 'deepseek_mean': float(np.mean(ds)),
              'committee_mean': float(np.mean(committee)),
              'committee_seed_sd': float(np.std(committee, ddof=1)),
              'qwen_seed_sd': float(np.std(qw, ddof=1)), 'deepseek_seed_sd': float(np.std(ds, ddof=1)),
              'valid': float(np.mean([m['valid_fraction'] for m in metrics])),
              'unique_valid': float(np.mean([m['diversity']['canonical_unique_fraction_valid'] for m in metrics])),
              'intdiv': float(np.mean([m['diversity']['internal_diversity_valid'] or 0 for m in metrics])),
              'n': sum(m['n'] for m in metrics)}
    result['eligible'] = result['valid'] >= .8 and result['unique_valid'] >= .9 and result['intdiv'] >= .7
    return result


def choose(results):
    eligible = {k: v for k, v in results.items() if v['eligible']}
    if not eligible:
        raise RuntimeError('No candidate meets predeclared validity/diversity floors')
    return max(eligible, key=lambda name: (eligible[name]['committee_mean'], eligible[name]['intdiv'], name))


def table(results):
    lines = ['| Модель | Qwen | DeepSeek | Среднее двух ± SD seed | Валидные | Уникальные среди валидных | IntDiv | Допущена |',
             '|---|---:|---:|---:|---:|---:|---:|---|']
    for name, r in sorted(results.items(), key=lambda item: -item[1]['committee_mean']):
        lines.append(f"| {name} | {r['qwen_mean']:.3f} | {r['deepseek_mean']:.3f} | "
                     f"{r['committee_mean']:.3f} ± {r['committee_seed_sd']:.3f} | {r['valid']:.1%} | "
                     f"{r['unique_valid']:.1%} | {r['intdiv']:.3f} | {'да' if r['eligible'] else 'нет'} |")
    return '\n'.join(lines)


def collect(folder, name):
    rows = []
    for seed in HOLDOUT_SEEDS:
        for line in (folder / name / str(seed) / 'audited_sample.jsonl').read_text().splitlines():
            row = json.loads(line)
            row['seed'] = seed
            row['committee'] = sum(aggregate(row[role + '_prediction'], 'weighted')
                                   for role in ['train', 'audit'])/2 if row.get('valid') else 0
            rows.append(row)
    return rows


def molecules(before, after):
    """All nearest distinct neighbours in CSV; gallery chosen by similarity, not reward gain."""
    fpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    def unique(rows):
        out = {}
        for row in rows:
            if not is_polymer_smiles(row['smiles']):
                continue
            mol = parse_mol(row['smiles']); smi = Chem.MolToSmiles(mol)
            out.setdefault(smi, {'row': row, 'mol': mol, 'fp': fpgen.GetFingerprint(mol)})
        return out
    b, a = unique(before), unique(after)
    keys = list(a); fps = [a[k]['fp'] for k in keys]
    pairs = []
    if not b or not a:
        dump(BASE / 'molecule_summary.json', {'error': 'No valid molecules for a paired gallery'})
        return
    for smi, item in b.items():
        similarities = DataStructs.BulkTanimotoSimilarity(item['fp'], fps)
        options = [(tc, k) for tc, k in zip(similarities, keys) if k != smi]
        if not options:
            continue
        tc, target = max(options)
        pairs.append({'before_smiles': smi, 'after_smiles': target, 'tanimoto': tc,
                      'before_score': item['row']['committee'], 'after_score': a[target]['row']['committee'],
                      'score_delta': a[target]['row']['committee']-item['row']['committee']})
    pairs.sort(key=lambda p: (-p['tanimoto'], p['before_smiles']))
    if pairs:
        with (BASE / 'molecule_pairs.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(pairs[0])); writer.writeheader(); writer.writerows(pairs)
    selected = []; used_after = set()
    for pair in pairs:
        if pair['after_smiles'] in used_after:
            continue
        fp = b[pair['before_smiles']]['fp']
        if any(DataStructs.TanimotoSimilarity(fp, b[p['before_smiles']]['fp']) >= .7 for p in selected):
            continue
        selected.append(pair); used_after.add(pair['after_smiles'])
        if len(selected) == 8:
            break
    mols, legends = [], []
    for pair in selected:
        mols += [b[pair['before_smiles']]['mol'], a[pair['after_smiles']]['mol']]
        legends += [f"BEFORE score={pair['before_score']:.3f}",
                    f"AFTER score={pair['after_score']:.3f}; TC={pair['tanimoto']:.2f}"]
    if mols:
        svg = Draw.MolsToGridImage(mols, molsPerRow=2, subImgSize=(550, 280), legends=legends, useSVG=True)
        (BASE / 'molecules_before_after.svg').write_text(svg)
        Draw.MolsToGridImage(mols, molsPerRow=2, subImgSize=(550, 280), legends=legends).save(BASE / 'molecules_before_after.png')
    distribution = {}
    for name, rows in [('before', before), ('after', after)]:
        mols = [parse_mol(r['smiles']) for r in rows if is_polymer_smiles(r['smiles'])]
        distribution[name] = {key: {'mean': float(np.mean([fn(m) for m in mols])),
                                   'sd': float(np.std([fn(m) for m in mols]))}
                              for key, fn in [('molecular_weight', Descriptors.MolWt), ('logp', Descriptors.MolLogP),
                                              ('tpsa', Descriptors.TPSA), ('rings', Descriptors.RingCount),
                                              ('rotatable_bonds', Descriptors.NumRotatableBonds),
                                              ('heavy_atoms', Descriptors.HeavyAtomCount)]}
    dump(BASE / 'molecule_summary.json', {'descriptors_valid_only': distribution,
         'before_unique': len(b), 'after_unique': len(a), 'shared_unique': len(set(b) & set(a)),
         'gallery_selection': 'Highest nearest-neighbour similarity with diversity thinning; independent of reward delta.',
         'pairs': selected, 'interpretation': 'Independent generated structures, not a chemical transformation or a matched causal edit.'})


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    config = {'models': MODELS, 'selection_seeds': SEEDS, 'holdout_seeds': HOLDOUT_SEEDS, 'n_per_seed': N,
              'selection': 'Mean of Qwen and DeepSeek weighted utilities, with invalid=0; maximal among eligible.',
              'eligibility': {'valid_min': .8, 'canonical_unique_valid_min': .9, 'intdiv_min': .7},
              'continuation': {'algorithm': 'GRPO', 'teacher': 'qwen/qwen3.8-flash', 'reward': 'weighted',
                               'steps': 48, 'batch_size': 16, 'lr': 2e-6, 'kl_coef': .05,
                               'reference': 'original PoGE prior', 'evaluation_checkpoint': 'ckpt_step_0048'},
              'warning': 'Generation seeds only; one training seed. Judges are not human ground truth. Candidate selection is exploratory.'}
    config['checkpoint_sha256'] = {k: hashlib.sha256((ROOT/v/'model.safetensors').read_bytes()).hexdigest()
                                   for k, v in MODELS.items()}
    dump(BASE / 'config.json', config)
    status('selection_started', candidates=len(MODELS), n_per_model=N*len(SEEDS))
    selection = evaluate_group(BASE / 'selection', {k: ROOT/v for k, v in MODELS.items()}, SEEDS)
    dump(BASE / 'selection_summary.json', selection)
    winner = choose(selection)
    dump(BASE / 'winner.json', {'model': winner, 'checkpoint': MODELS[winner], 'metrics': selection[winner]})
    report = ['# Выбор модели и продолжение RL', '',
              'Три общих seed × 128 генераций на кандидата. Среднее судей: Qwen + DeepSeek, веса Q1/Q2/Q3/Q4 = 20/35/20/25%.',
              'SD описывает различия seed генерации, не повторное обучение. Оба судьи участвовали в прежних экспериментах.',
              'Порог допуска: валидность ≥80%, уникальность среди валидных ≥90%, IntDiv ≥0,7.', '', table(selection), '',
              f'Выбран **{winner}**. Это лучший среди этих кандидатов по заданному правилу, без доказанной статистической значимости.']
    (BASE / 'REPORT.md').write_text('\n'.join(report)+'\n')
    out = BASE / 'continued'; out.mkdir(exist_ok=True)
    checkpoint = out / 'ckpt_step_0048'
    if not (checkpoint / 'model.safetensors').exists():
        status('continuing_rl', winner=winner)
        env = os.environ.copy(); env['POLYSAS_JUDGE_PROFILE'] = 'weighted'
        env['POLYSAS_JUDGE_RUN'] = 'selection_continue_20261007/' + winner
        cmd = [sys.executable, str(ROOT/'run_poge_grpo.py'), '--scorer', 'llm', '--init-from', str(ROOT/MODELS[winner]),
               '--steps', '48', '--batch-size', '16', '--group-size', '16', '--lr', '2e-6', '--kl-coef', '.05',
               '--seed', '20261007', '--save-every', '16', '--eval-every', '8', '--final-samples', '64', '--output-dir', str(out)]
        with (out/'run.log').open('a') as log:
            process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            (out/'pid').write_text(str(process.pid)); code = process.wait()
        if code:
            raise RuntimeError(f'Continuation failed with exit {code}; see continued/run.log')
    status('holdout_started', winner=winner)
    holdout = evaluate_group(BASE/'holdout', {'before': ROOT/MODELS[winner], 'after': checkpoint}, HOLDOUT_SEEDS)
    dump(BASE/'holdout_summary.json', holdout)
    molecules(collect(BASE/'holdout', 'before'), collect(BASE/'holdout', 'after'))
    delta = holdout['after']['committee_mean']-holdout['before']['committee_mean']
    report += ['', '## Свежая проверка до/после', '',
               'Три других seed × 128 генераций. После RL оценивается фиксированный шаг 48, без выбора по этому тесту.',
               table(holdout), '', f'Изменение среднего двух судей: **{delta:+.4f}**.',
               'Повышение не гарантировано; при ухудшении сохраняйте исходного победителя.', '',
               '## Изменение структур', '', '![До и после](molecules_before_after.png)', '',
               'Ближайшие разные структуры выбраны по Morgan Tanimoto, без отбора по росту балла; это отдельные генерации, не химическая реакция.',
               'Все пары: molecule_pairs.csv. Распределения признаков и пересечение структур: molecule_summary.json.']
    (BASE/'REPORT.md').write_text('\n'.join(report)+'\n')
    status('complete', winner=winner, committee_delta=delta)
    dump(QUEUE/'experiment_complete.json', {'results': str(BASE), 'failed': []})


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        status('failed', error=str(exc))
        raise
