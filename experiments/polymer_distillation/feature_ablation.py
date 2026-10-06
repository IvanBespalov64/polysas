"""Fingerprint/scalar ablation on exactly the existing five grouped CV folds."""
import collections
import hashlib
import json
import numpy as np
from threadpoolctl import threadpool_limits
import cross_validate as cv
from train import HERE, KEYS, latest, dump


def main():
    original = HERE / 'results/cross_validation'
    out = HERE / 'results/feature_ablation'
    out.mkdir(parents=True, exist_ok=True)
    cv.OUT = out
    manifest = json.loads((HERE / 'data/manifest.json').read_text())
    annotations = latest(HERE / 'labels/qwen_train.jsonl') | latest(HERE / 'labels/grok_test.jsonl')
    rows = [r | {'teacher': annotations[r['id']]['teacher'], 'prediction': annotations[r['id']]['prediction']} for r in manifest['structures']]
    cache = np.load(HERE / 'data/features.npz')
    names = cache['names'].tolist()
    lookup = {s: i for i, s in enumerate(cache['smiles'].tolist())}
    X = cache['X'][[lookup[r['smiles']] for r in rows]]
    y = np.array([[r['prediction'][k] for k in KEYS] for r in rows], dtype=int)
    audit = json.loads((original / 'all_2000_split.json').read_text())
    folds = np.array([audit['assignments'][r['id']] for r in rows])
    assert len(rows) == 2000 and all(f['max_train_test_tanimoto'] < .8 for f in audit['folds'])
    subsets = {
        'morgan_only': [i for i, name in enumerate(names) if name.startswith('morgan_')],
        'morgan_maccs': [i for i, name in enumerate(names) if name.startswith(('morgan_', 'maccs_'))],
        'scalar_only': [i for i, name in enumerate(names) if not name.startswith(('morgan_', 'maccs_'))],
    }
    configuration = {'model': 'xgboost', 'n_splits': 5, 'n': 2000,
                     'cv_config': json.loads((original / 'config.json').read_text()),
                     'feature_names': names,
                     'code_sha256': hashlib.sha256(__file__.encode() + open(__file__, 'rb').read()).hexdigest(),
                     'feature_counts': {key: len(ix) for key, ix in subsets.items()},
                     'policy': 'Same saved group folds, same fixed XGBoost hyperparameters, same labels; only feature columns change. No supervised feature selection.'}
    config = out / 'config.json'
    if config.exists() and json.loads(config.read_text()) != configuration:
        raise ValueError('Ablation configuration changed')
    dump(config, configuration)
    results = []
    baseline = json.loads((original / 'all_2000/xgboost_summary.json').read_text())
    baseline.update(feature_set='all_features', feature_count=len(names))
    results.append(baseline)
    for name, ix in subsets.items():
        print('FEATURE_ABLATION', name, 'columns', len(ix), flush=True)
        result = cv.evaluate('xgboost', rows, X[:, ix], y, folds, name)
        result.update(feature_set=name, feature_count=len(ix))
        results.append(result)
        dump(out / 'summary.json', {'configuration': configuration, 'results': results})
    text = ['# Фингерпринты против числовых дескрипторов', '',
            'Все 2000 размеченных структур. Точные копии пяти групповых фолдов исходной CV; пары с Morgan Tanimoto ≥0,8 не пересекают train/test. Для всех наборов — один XGBoost с одинаковыми фиксированными параметрами. Меняются только столбцы признаков.', '',
            '| Признаки | Число | Exact 5Q, среднее ± SD | ±1 4Q | ±2 4Q | Macro-F1 5Q |',
            '|---|---:|---:|---:|---:|---:|']
    for result in results:
        metrics = result['fold_summary']
        cells = [f'{metrics[m]["mean"]:.1%} ± {metrics[m]["std"]:.1%}' for m in cv.METRICS]
        text.append('| ' + ' | '.join([result['feature_set'], str(result['feature_count'])] + cells) + ' |')
    text += ['', 'Morgan — radius=2, 2048 бинарных бит; MACCS — 167 бинарных бит. Числовые дескрипторы — полимерные признаки и RDKit descriptors. SD — выборочное по пяти фолдам, не доверительный интервал.',
             'Результат оценивает воспроизведение разметки LLM. Эта абляция проверяет текущие наборы признаков при фиксированной модели; она не доказывает потолок всех фингерпринтов или отсутствие эффекта дополнительной разметки.',
             'Все индивидуальные OOF-прогнозы, метрики по вопросам/учителям и дисперсии сохранены рядом в JSON и CSV.']
    (out / 'REPORT.md').write_text('\n'.join(text) + '\n')
    print('FEATURE_ABLATION_COMPLETE', json.dumps([{k: r[k] for k in ['feature_set', 'feature_count', 'fold_summary']} for r in results]), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
