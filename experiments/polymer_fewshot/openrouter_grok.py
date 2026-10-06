#!/usr/bin/env python3
"""Add Grok without changing the configuration of three running models."""
import csv
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

from experiment import dump
from openrouter_runner import MODELS, run_model


def valid_ids(path):
    if not path.exists():
        return set()
    return {(r['seed'], r['shots'], r['id'])
            for r in map(json.loads, path.read_text().splitlines()) if r.get('prediction')}


def comparison(root, manifest):
    rows = []
    for model in MODELS + ['x-ai/grok-4.7']:
        metrics = json.loads((root / model.replace('/', '__') / 'metrics.json').read_text())
        for shots in manifest['sizes']:
            items = [r for r in metrics['results'] if r['shots'] == shots
                     and r['completed_requests'] == r['expected_requests']]
            if not items:
                continue
            delta = metrics.get('paired_deltas', {}).get(str(shots), {})
            ci = delta.get('paired_structure_bootstrap_95_ci', [None, None])
            rows.append(dict(model=model, shots=shots, orders=len(items),
                mean_accuracy=sum(r['mean_accuracy'] for r in items) / len(items),
                mean_macro_f1=sum(sum(q['macro_f1'] for q in r['questions'].values()) / 5
                                  for r in items) / len(items),
                delta_vs_zero=delta.get('accuracy_delta_vs_zero'),
                delta_ci_low=ci[0], delta_ci_high=ci[1]))
    with (root / 'comparison_four_models.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    lines = ['# Четыре модели: оценивание полимеров', '',
             'Одинаковый тест: 21 структура, пять вопросов. Ничьи экспертов исключены из hard metrics.',
             'Few-shot: три вложенных порядка; zero-shot вычислен один раз.', '',
             '| Модель | Примеров | Порядков | Accuracy | Macro-F1 |',
             '|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['model']} | {r['shots']} | {r['orders']} | {r['mean_accuracy']:.1%} | {r['mean_macro_f1']:.3f} |")
    lines += ['', 'Reasoning: low для DeepSeek, Qwen Max и Grok; 1024 токена для Qwen Flash. Бюджеты не гарантированно эквивалентны.',
              'Стоимость и токены: usage.json в каталоге каждой модели.']
    (root / 'comparison_four_models.md').write_text('\n'.join(lines) + '\n')


def main():
    key = os.environ.pop('OPENROUTER_API_KEY', '')
    if not key:
        raise RuntimeError('Missing process credential')
    root = Path('runs/openrouter-20261005-v2')
    model = 'x-ai/grok-4.7'
    out = root / model.replace('/', '__')
    args = SimpleNamespace(manifest='prepared/manifest.json', output=str(root),
                           workers=3, max_tokens=16384, reasoning_tokens=1024, retries=2)
    manifest = json.loads(Path(args.manifest).read_text())
    metadata = json.loads(Path('grok_model_metadata.json').read_text())
    state = {'model': model, 'status': 'incomplete', 'valid': 0}
    for attempt in range(60):
        try:
            result = run_model(model, manifest, key, args, metadata)
            count = len(valid_ids(out / 'predictions.jsonl'))
            state = {'model': model, 'status': 'complete' if count == 399 else 'incomplete', 'valid': count}
            error = result.get('error', '')
            if any(x in error for x in ['HTTP 401', 'HTTP 402', 'HTTP 403', 'HTTP 404']):
                state.update(status='blocked', error=error)
                break
            if count == 399:
                break
        except Exception as e:
            print('Grok resume error:', str(e).replace(key, '[REDACTED]'), flush=True)
        time.sleep(60)
    dump(root / 'grok_status.json', state)
    print('Grok status:', state, flush=True)
    if state['status'] != 'complete':
        return
    # The existing supervisor continues its three-model experiment independently.
    for _ in range(2880):
        status_path = root / 'final_status.json'
        if status_path.exists():
            states = json.loads(status_path.read_text())
            if all(s['status'] == 'complete' for s in states):
                comparison(root, manifest)
                dump(root / 'final_status_four_models.json', states + [state])
                print('Four-model comparison ready', flush=True)
            else:
                print('Three-model supervisor ended with incomplete coverage', flush=True)
            return
        time.sleep(30)


if __name__ == '__main__':
    main()
