"""Nested group subsamples of outer CV training sets; held-out folds stay fixed."""
import collections
import json
import time
import numpy as np
from rdkit import Chem
from threadpoolctl import threadpool_limits
from train import HERE, KEYS, latest, fit, score, dump
from features import MORGAN, predict
from cross_validate import similarity_groups, summarize, METRICS


def main():
    out = HERE / 'results/learning_curve';out.mkdir(parents=True, exist_ok=True)
    original = HERE / 'results/cross_validation'
    manifest = json.loads((HERE / 'data/manifest.json').read_text())
    annotations = latest(HERE / 'labels/qwen_train.jsonl') | latest(HERE / 'labels/grok_test.jsonl')
    rows = [r | {'teacher': annotations[r['id']]['teacher'], 'prediction': annotations[r['id']]['prediction']} for r in manifest['structures']]
    cache = np.load(HERE / 'data/features.npz');lookup = {s: i for i,s in enumerate(cache['smiles'].tolist())}
    X = cache['X'][[lookup[r['smiles']] for r in rows]]
    y = np.array([[r['prediction'][k] for k in KEYS] for r in rows], dtype=int)
    audit = json.loads((original / 'all_2000_split.json').read_text())
    folds = np.array([audit['assignments'][r['id']] for r in rows])
    groups, _ = similarity_groups([MORGAN.GetFingerprint(Chem.MolFromSmiles(r['smiles'])) for r in rows])
    results = {size: [] for size in [250, 500, 1000]}
    for fold in range(5):
        train, test = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        rng = np.random.default_rng(42 + fold)
        order = rng.permutation(np.unique(groups[train]))
        # Whole similarity groups; prefix samples are nested and label-blind.
        ordered = np.concatenate([train[groups[train] == group] for group in order])
        boundaries = np.cumsum([np.sum(groups[train] == group) for group in order])
        previous = set()
        for target in [250, 500, 1000]:
            count = int(boundaries[np.searchsorted(boundaries, target)])
            tr = ordered[:count]
            assert previous.issubset(set(tr)); previous = set(tr)
            assert not (set(groups[tr]) & set(groups[test]))
            checkpoint = out / f'n_{target}_fold_{fold}.json'
            if checkpoint.exists():
                result = json.loads(checkpoint.read_text())
                assert result['train_ids'] == [rows[i]['id'] for i in tr]
            else:
                start = time.monotonic();bundle = fit('xgboost', X[tr], y[tr])
                prediction = predict(bundle, X[test])
                result = {'fold': fold, 'target_n': target, 'actual_train_n': count,
                          'train_ids': [rows[i]['id'] for i in tr], 'test_ids': [rows[i]['id'] for i in test],
                          'prediction': prediction.tolist(), 'metrics': score(y[test], prediction),
                          'train_metrics': score(y[tr], predict(bundle, X[tr])),
                          'teacher_counts': dict(collections.Counter(rows[i]['teacher'] for i in tr)),
                          'seconds': time.monotonic() - start}
                dump(checkpoint, result)
            results[target].append(result)
            print('LEARNING_CURVE', target, 'fold', fold + 1, 'n', count, 'train exact',
                  round(result['train_metrics']['mean_exact_5q'], 4), 'test exact',
                  round(result['metrics']['mean_exact_5q'], 4), flush=True)
    summary = [{'target_n': size, 'actual_train_n': [r['actual_train_n'] for r in entries],
                'test_fold_summary': summarize([r['metrics'] for r in entries]),
                'train_fold_summary': summarize([r['train_metrics'] for r in entries])}
               for size, entries in results.items()]
    full = json.loads((original / 'all_2000/xgboost_summary.json').read_text())
    summary.append({'target_n': 'all_outer_training', 'actual_train_n': [f['n_train'] for f in audit['folds']],
                    'test_fold_summary': full['fold_summary']})
    dump(out / 'summary.json', {'model': 'xgboost', 'configuration': json.loads((original / 'config.json').read_text()),
                              'policy': 'Same saved outer group folds and full features. Random label-blind nested whole-group training subsets, seed=42+fold. Test membership unchanged at every size; no test labels used for subsampling.', 'results': summary})
    lines = ['# Зависимость качества от объёма разметки', '',
             'Фиксированный XGBoost и все 2480 признаков. Те же пять групповых фолдов, что в основной CV. Для каждого фолда случайно выбираются вложенные подвыборки целых групп из обучения; проверочный фолд не меняется. Отбор не использует метки.', '',
             '| Обучающих структур | Exact 5Q, среднее ± SD | ±1 4Q | ±2 4Q | Macro-F1 5Q |',
             '|---|---:|---:|---:|---:|']
    for r in summary:
        sizes = r['actual_train_n']; title = f'{min(sizes)}–{max(sizes)}'
        metrics = r['test_fold_summary'];values = [f'{metrics[m]["mean"]:.1%} ± {metrics[m]["std"]:.1%}' for m in METRICS]
        lines.append('| ' + ' | '.join([title] + values) + ' |')
    lines += ['', 'Полный размер обучения использует исходные OOF-прогнозы XGBoost. Кривая измеряет эффект добавления случайных LLM-меток из этой выборки при фиксированной модели; она не устанавливает потолок качества экспертной разметки или других представлений.',
              'Размеры могут слегка превышать 250/500/1000, чтобы не разрывать группы похожих структур. Все train/test IDs и прогнозы сохранены по фолдам.']
    (out / 'REPORT.md').write_text('\n'.join(lines) + '\n')
    print('LEARNING_CURVE_COMPLETE', json.dumps(summary), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):main()
