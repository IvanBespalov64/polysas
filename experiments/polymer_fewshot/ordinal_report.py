#!/usr/bin/env python3
"""Exact and ordinal metrics; terminal refusals count as incorrect."""
import argparse
import csv
import json
from pathlib import Path
from experiment import KEYS, dump

ORDINAL = {'question_1': 4, 'question_2': 4, 'question_3': 5, 'question_4': 4}


def ordinal_scores(pairs, max_category):
    # Uncertain gold is not an ordinal point. Uncertain/missing prediction is a miss.
    pairs = [(y, p) for y, p in pairs if y is not None and 1 <= y <= max_category]
    if not pairs:
        return {'n': 0, 'exact': None, 'within_1': None, 'within_2': None}
    return {'n': len(pairs), **{
        name: sum(p is not None and 1 <= p <= max_category and abs(y-p) <= tolerance
                  for y, p in pairs) / len(pairs)
        for name, tolerance in [('exact', 0), ('within_1', 1), ('within_2', 2)]}}


def build(root, manifest):
    gold = {r['id']: r['labels'] for r in manifest['test']}
    rows = []
    coverage = []
    for directory in sorted(root.iterdir()):
        path = directory / 'predictions.jsonl'
        if not path.exists():
            continue
        latest = {}
        observed = 0
        include_terminal = (directory / 'terminal_status.json').exists()
        for line in path.read_text().splitlines():
            r = json.loads(line)
            observed += 1
            if r.get('prediction'):
                latest[(r['seed'], r['shots'], r['id'])] = r
            elif include_terminal and (r['seed'], r['shots'], r['id']) not in latest:
                latest[(r['seed'], r['shots'], r['id'])] = r
        coverage.append({'model': directory.name.replace('__', '/'),
                         'valid': sum(bool(r.get('prediction')) for r in latest.values()),
                         'terminal_failures': sum(not bool(r.get('prediction')) for r in latest.values()),
                         'expected': 399, 'logged_attempts': observed})
        for shots in manifest['sizes']:
            orders = []
            for seed in map(int, manifest['orders']):
                preds = {r['id']: r['prediction'] for r in latest.values()
                         if r['shots'] == shots and r['seed'] == seed}
                if set(preds) != set(gold):
                    continue
                exact = []
                ordinal = {}
                for q in KEYS:
                    pairs = [(g[q], (preds[i] or {}).get(q)) for i, g in gold.items() if g[q] is not None]
                    exact.append(sum(y == p for y, p in pairs) / len(pairs))
                    if q in ORDINAL:
                        ordinal[q] = ordinal_scores(pairs, ORDINAL[q])
                orders.append({'seed': seed, 'exact_5q': sum(exact)/5, 'questions': ordinal})
            if not orders:
                continue
            row = {'model': directory.name.replace('__', '/'), 'shots': shots,
                   'complete_orders': len(orders),
                   'exact_5q': sum(o['exact_5q'] for o in orders)/len(orders)}
            for metric in ['exact', 'within_1', 'within_2']:
                row['ordinal_4q_' + metric] = sum(
                    sum(q[metric] for q in o['questions'].values())/4 for o in orders)/len(orders)
            rows.append(row)
            dump(directory / f'ordinal_details_{shots}.json', orders)
    dump(root / 'ordinal_summary.json', {'coverage': coverage, 'results': rows,
        'policy': {'ordinal_questions': ORDINAL, 'excluded': 'Expert ties and uncertain gold',
                   'uncertain_prediction': 'Incorrect for every tolerance',
                   'terminal_refusals': 'Included as incorrect when terminal_status.json exists',
                   'aggregation': 'Macro average over four questions, then complete demo orders',
                   'question_5': 'Nominal; exact only'}})
    if rows:
        with (root / 'ordinal_summary.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader(); writer.writerows(rows)
    return coverage, rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='runs/openrouter-20261005-v2')
    parser.add_argument('--manifest', default='prepared/manifest.json')
    args = parser.parse_args()
    coverage, rows = build(Path(args.root), json.loads(Path(args.manifest).read_text()))
    print(json.dumps({'coverage': coverage, 'results': rows}, ensure_ascii=False, indent=2))
