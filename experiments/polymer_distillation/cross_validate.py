"""Five-fold grouped out-of-fold evaluation of the annotated polymer sample.

Fixed model settings, no holdout feedback, no supervised feature selection.
Connected components guarantee TC>=0.8 pairs cannot cross fold boundaries.
"""
import collections
import csv
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from rdkit import Chem, DataStructs
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from features import MORGAN, predict
from train import HERE, KEYS, latest, score, fit, dump

OUT = HERE / 'results/cross_validation'
MODELS = ['catboost', 'catboost_balanced', 'xgboost', 'xgboost_balanced',
          'lightgbm', 'lightgbm_balanced', 'extratrees']
METRICS = ['mean_exact_5q', 'mean_within1_ordinal_4q',
           'mean_within2_ordinal_4q', 'mean_macro_f1_5q']


def similarity_groups(fps, threshold=.8):
    parent = list(range(len(fps)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    edges = []
    for i in range(1, len(fps)):
        for j, similarity in enumerate(DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])):
            if similarity >= threshold:
                a, b = root(i), root(j)
                parent[a] = b
                edges.append((i, j))
    groups = np.array([root(i) for i in range(len(fps))])
    return groups, edges


def make_folds(rows, y, fps):
    groups, edges = similarity_groups(fps)
    strata = [r['teacher'] + '/' + r['source'] for r in rows]
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = np.full(len(rows), -1, dtype=int)
    audits = []
    for fold, (tr, va) in enumerate(cv.split(y, strata, groups)):
        assert not (set(groups[tr]) & set(groups[va]))
        folds[va] = fold
        train_fps = [fps[i] for i in tr]
        similarities = [max(DataStructs.BulkTanimotoSimilarity(fps[i], train_fps)) for i in va]
        assert max(similarities) < .8
        audits.append({'fold': fold, 'n_train': len(tr), 'n_test': len(va),
                       'max_train_test_tanimoto': max(similarities),
                       'teachers': dict(collections.Counter(rows[i]['teacher'] for i in va)),
                       'sources': dict(collections.Counter(rows[i]['source'] for i in va)),
                       'label_counts': {key: dict(collections.Counter(map(int, y[va, j])))
                                        for j, key in enumerate(KEYS)}})
    assert np.all(folds >= 0)
    assert all(folds[i] == folds[j] for i, j in edges)
    return folds, {'threshold': .8, 'n_groups': len(set(groups)), 'n_similar_pairs': len(edges),
                   'folds': audits, 'group_sizes': dict(collections.Counter(map(int, groups)))}


def summarize(scores):
    return {metric: {'mean': float(np.mean([s[metric] for s in scores])),
                     'std': float(np.std([s[metric] for s in scores], ddof=1)),
                     'variance': float(np.var([s[metric] for s in scores], ddof=1))}
            for metric in METRICS}


def evaluate(name, rows, X, y, folds, subset):
    folder = OUT / subset
    folder.mkdir(parents=True, exist_ok=True)
    preds = np.full_like(y, -1)
    scores = []
    for fold in range(5):
        tr, va = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        path = folder / f'{name}_fold_{fold}.json'
        ids = [rows[i]['id'] for i in va]
        if path.exists():
            saved = json.loads(path.read_text())
            if saved['ids'] != ids:
                raise ValueError('Stale fold checkpoint')
            prediction = np.array(saved['prediction'], dtype=int)
            result = saved['metrics']
        else:
            start = time.monotonic()
            if name == 'majority':
                majority = [collections.Counter(y[tr, j]).most_common(1)[0][0] for j in range(5)]
                prediction = np.tile(majority, (len(va), 1))
            else:
                bundle = fit(name, X[tr], y[tr])
                prediction = predict(bundle, X[va])
            result = score(y[va], prediction)
            dump(path, {'ids': ids, 'prediction': prediction.tolist(), 'metrics': result,
                        'fit_and_predict_seconds': time.monotonic() - start})
        preds[va] = prediction
        scores.append(result)
        print('CV', subset, name, 'fold', fold + 1, 'exact', round(result['mean_exact_5q'], 4), flush=True)
    assert np.all(preds >= 1)
    pooled = score(y, preds)
    by_teacher = {}
    for teacher in sorted(set(r['teacher'] for r in rows)):
        ix = [i for i, r in enumerate(rows) if r['teacher'] == teacher]
        by_teacher[teacher] = {'n': len(ix), **score(y[ix], preds[ix])}
    result = {'model': name, 'subset': subset, 'n': len(rows), 'fold_summary': summarize(scores),
              'pooled_oof': pooled, 'by_teacher': by_teacher,
              'per_question_fold_summary': {key: {metric: {
                  'mean': float(np.mean([s['questions'][key][metric] for s in scores])),
                  'std': float(np.std([s['questions'][key][metric] for s in scores], ddof=1))}
                  for metric in (['accuracy', 'macro_f1', 'within_1', 'within_2'] if key != 'question_5'
                                 else ['accuracy', 'macro_f1'])} for key in KEYS}}
    dump(folder / f'{name}_summary.json', result)
    with (folder / f'{name}_oof.csv').open('w', newline='') as f:
        names = ['id', 'smiles', 'source', 'teacher', 'fold'] + ['gold_' + k for k in KEYS] + ['pred_' + k for k in KEYS]
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        for i, r in enumerate(rows):
            writer.writerow({k: r[k] for k in ['id', 'smiles', 'source', 'teacher']} |
                            {'fold': int(folds[i])} |
                            {'gold_' + k: int(y[i, j]) for j, k in enumerate(KEYS)} |
                            {'pred_' + k: int(preds[i, j]) for j, k in enumerate(KEYS)})
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((HERE / 'data/manifest.json').read_text())
    annotations = latest(HERE / 'labels/qwen_train.jsonl') | latest(HERE / 'labels/grok_test.jsonl')
    rows = [r | {'teacher': annotations[r['id']]['teacher'], 'prediction': annotations[r['id']]['prediction']}
            for r in manifest['structures']]
    # Cache was written in train/test/human order, resolve every row explicitly.
    cache = np.load(HERE / 'data/features.npz')
    lookup = {smiles: i for i, smiles in enumerate(cache['smiles'].tolist())}
    X = cache['X'][[lookup[r['smiles']] for r in rows]]
    y = np.array([[r['prediction'][k] for k in KEYS] for r in rows], dtype=int)
    assert len(rows) == len(set(r['id'] for r in rows)) == 2000
    fps = [MORGAN.GetFingerprint(Chem.MolFromSmiles(r['smiles'])) for r in rows]
    configuration = {'n_splits': 5, 'seed': 42, 'similarity_threshold': .8, 'models': MODELS,
                     'teacher_counts': dict(collections.Counter(r['teacher'] for r in rows)),
                     'rows_sha256': hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
                     'code_sha256': hashlib.sha256(Path(__file__).read_bytes() + (HERE / 'train.py').read_bytes() + (HERE / 'features.py').read_bytes()).hexdigest(),
                     'policy': 'Fixed hyperparameters; no label-based feature selection. All 2000 labels rotate through held-out folds. The former 200 Grok holdout is now part of this CV sample; its old holdout result remains a separate historical experiment.'}
    config_path = OUT / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != configuration:
        raise ValueError('CV configuration differs from checkpoint; use a new output folder')
    dump(config_path, configuration)
    results = []
    for subset, indices, models in [('all_2000', np.arange(2000), ['majority'] + MODELS),
                                    ('without_grok_1800', np.array([i for i, r in enumerate(rows) if r['partition'] == 'qwen_train']), ['majority', 'catboost'])]:
        subset_rows = [rows[i] for i in indices]
        folds, audit = make_folds(subset_rows, y[indices], [fps[i] for i in indices])
        audit['assignments'] = {r['id']: int(folds[i]) for i, r in enumerate(subset_rows)}
        dump(OUT / f'{subset}_split.json', audit)
        print('SPLIT', subset, [a['n_test'] for a in audit['folds']], 'groups', audit['n_groups'], flush=True)
        for name in models:
            results.append(evaluate(name, subset_rows, X[indices], y[indices], folds, subset))
            dump(OUT / 'summary.json', {'configuration': configuration, 'results': results})
    table = []
    for result in results:
        row = {k: result[k] for k in ['subset', 'model', 'n']}
        for metric, summary in result['fold_summary'].items():
            row.update({metric + '_' + stat: value for stat, value in summary.items()})
        table.append(row)
    with (OUT / 'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0])); w.writeheader(); w.writerows(table)
    text = ['# Кросс-валидация размеченной выборки', '',
            '5 фолдов, seed=42. Группы — связные компоненты пар Morgan radius=2/2048 с Tanimoto ≥0,8. Максимальное сходство между обучением и тестом каждого фолда ниже 0,8; проверка выполнена явно.',
            'Разбиение стратифицировано по источнику структур и учителю. Каждый полимер имеет ровно один out-of-fold прогноз на модель. Признаки рассчитываются без меток, параметры моделей фиксированы.', '',
            'Основная выборка — все 2000 меток (102 Qwen, 1698 DeepSeek, 200 Grok). Дополнительная проверка — 1800 без Grok.', '',
            '| Выборка | Модель | Exact 5Q, среднее ± SD | ±1 4Q | ±2 4Q | Macro-F1 5Q |',
            '|---|---|---:|---:|---:|---:|']
    for result in results:
        values = result['fold_summary']
        cells = [f'{values[m]["mean"]:.1%} ± {values[m]["std"]:.1%}' for m in METRICS]
        text.append('| ' + ' | '.join([result['subset'], result['model']] + cells) + ' |')
    text += ['', 'SD — выборочное стандартное отклонение пяти фолдов (ddof=1), не доверительный интервал. Дисперсии сохранены в JSON и CSV. Exact — среднее по пяти вопросам; допуски ±1/±2 — только для порядковых вопросов 1–4. Неуверенные gold исключены из порядковых метрик, неуверенный прогноз считается ошибкой.',
             'Это воспроизведение разметки LLM, не точность относительно экспертов. 200 Grok здесь участвуют в обучающих фолдах, поэтому сравнивать этот CV с прежним независимым Grok-тестом напрямую нельзя.',
             'Таблица сравнивает фиксированные модели. Выбор победителя по этой таблице сам по себе не является независимой оценкой процедуры выбора модели; для такой оценки нужна вложенная CV или новый тест.',
             'Экспертные ответы не используются в этой CV. Ранее выпущенная модель и её отчёт сохранены отдельно.']
    (OUT / 'REPORT.md').write_text('\n'.join(text) + '\n')
    print('CROSS_VALIDATION_COMPLETE', json.dumps(table, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=4):
        main()
