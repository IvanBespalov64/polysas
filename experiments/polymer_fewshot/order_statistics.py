#!/usr/bin/env python3
"""Means and sample variance across completed orders; refusals are misses."""
import csv
import json
import statistics
from pathlib import Path
from experiment import dump
from ordinal_report import build


def summarize(values):
    # Values in percentage points: variance therefore has units pp squared.
    return {'mean_pct': statistics.mean(values),
            'sample_variance_pp2': statistics.variance(values) if len(values) > 1 else None,
            'sample_sd_pp': statistics.stdev(values) if len(values) > 1 else None}


def main():
    root = Path('runs/openrouter-20261005-v2')
    manifest = json.loads(Path('prepared/manifest.json').read_text())
    coverage, summary = build(root, manifest)
    rows, measurements = [], []
    for result in summary:
        model, shots = result['model'], result['shots']
        orders = json.loads((root/model.replace('/', '__')/f'ordinal_details_{shots}.json').read_text())
        expected = 1 if shots == 0 else len(manifest['orders'])
        row = {'model': model, 'shots': shots, 'complete_orders': len(orders),
               'expected_orders': expected, 'complete': len(orders) == expected,
               'seeds': ','.join(str(o['seed']) for o in orders)}
        values = {'exact_5q': [], 'exact_ordinal_4q': [], 'within_1_ordinal_4q': []}
        for order in orders:
            sample = {'model': model, 'shots': shots, 'seed': order['seed'],
                      'exact_5q_pct': 100*order['exact_5q'],
                      'exact_ordinal_4q_pct': 100*statistics.mean(q['exact'] for q in order['questions'].values()),
                      'within_1_ordinal_4q_pct': 100*statistics.mean(q['within_1'] for q in order['questions'].values())}
            measurements.append(sample)
            for metric in values:
                values[metric].append(sample[metric+'_pct'])
        for metric, numbers in values.items():
            row.update({metric+'_'+k: v for k, v in summarize(numbers).items()})
        rows.append(row)
    for name, content in [('order_statistics.csv', rows), ('order_measurements.csv', measurements)]:
        with (root/name).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(content[0]))
            writer.writeheader(); writer.writerows(content)
    dump(root/'order_statistics.json', {'coverage': coverage, 'results': rows,
         'notes': ['Mean over complete orders only; terminal refusals count as incorrect. Incomplete coverage is marked.',
                   'Sample variance divides by n-1, in percentage-points squared.',
                   'Sample SD in percentage points; n=1 has no estimable variance.',
                   'Exact 5Q includes question 5; ordinal exact/within1 only questions 1-4.',
                   'Gold ties and uncertain gold excluded from ordinal metrics; uncertain prediction is a miss.',
                   'Order variation measures demonstration-order sensitivity, not test-set uncertainty.']})
    lines = ['# Средние и дисперсии по порядкам few-shot', '',
             'Снимок текущих результатов. Только полностью завершённые порядки (21 тестовая структура).',
             'Терминальные отказы Opus (6 запросов content_filter) включены как ошибки при любом допуске.',
             'Среднее — равновесное по порядкам; выборочная дисперсия делит на n−1.',
             'Среднее в %, SD в процентных пунктах, дисперсия в квадрате процентных пунктов.',
             'При n=1 дисперсия и SD не оцениваются (—). Zero-shot вычислен один раз.',
             'Exact: пять вопросов. ±1: вопросы 1–4; Q5 — номинальная причина отказа.',
             'Ничьи исключены; экспертное «не уверен» исключено из ±1, предсказанное считается ошибкой.',
             'Это разброс по примерам/их порядку, а не доверительный интервал по тестовым структурам.', '']
    for model in dict.fromkeys(r['model'] for r in rows):
        lines += ['## '+model, '',
                  '| Примеров | Порядков | Exact: среднее ± SD | Дисперсия exact | ±1: среднее ± SD | Дисперсия ±1 |',
                  '|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            if r['model'] != model: continue
            cells = []
            for metric in ['exact_5q', 'within_1_ordinal_4q']:
                sd, var = r[metric+'_sample_sd_pp'], r[metric+'_sample_variance_pp2']
                cells += [f"{r[metric+'_mean_pct']:.1f}% ± {sd:.1f}" if sd is not None else f"{r[metric+'_mean_pct']:.1f}% ± —",
                          f'{var:.2f}' if var is not None else '—']
            lines.append(f"| {r['shots']} | {r['complete_orders']}/{r['expected_orders']} | " + ' | '.join(cells)+' |')
        lines.append('')
    (root/'order_statistics.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'coverage': coverage, 'shots_21': [r for r in rows if r['shots'] == 21]}, ensure_ascii=False))


if __name__ == '__main__':
    main()
