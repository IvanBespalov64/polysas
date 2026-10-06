#!/usr/bin/env python3
"""Fixed polymer experiment through the Jev Decisions API."""
import concurrent.futures
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from experiment import KEYS, OPTIONS, QUESTIONS, SYSTEM, dump, examples, report
from openrouter_runner import jobs, request_json
from ordinal_report import build

MODEL = 'typesafe/jev-1.13'
ENDPOINT = 'https://openrouter.ai/api/alpha/decisions'


def body_for(demos, target):
    return {'model': MODEL, 'state': {
        'task_context': SYSTEM.split('Ответьте только JSON')[0],
        'expert_examples': [{'smiles': r['smiles'], 'assessments': {
            k: OPTIONS[KEYS.index(k)][v-1] for k, v in r['labels'].items() if v is not None}}
                            for r in demos],
        'target': {'smiles': target['smiles']}},
        'questions': {k: {'type': 'choice', 'instructions': (
            'Оцените только повторяющееся звено в `target.smiles`. Учитывайте `task_context`. '
            'В `expert_examples` приведены экспертные оценки других структур для калибровки. '
            + question),
            'criteria': {f'option_{i}': text for i, text in enumerate(options, 1)}}
            for k, question, options in zip(KEYS, QUESTIONS, OPTIONS)}}


def parse_decisions(raw):
    if raw.get('error'):
        raise ValueError(json.dumps(raw['error']))
    prediction = {}
    for k, opts in zip(KEYS, OPTIONS):
        answer = raw['answers'][k]
        if answer.get('type') != 'choice':
            raise ValueError('Unexpected answer type for ' + k)
        allowed = {f'option_{i}': i for i in range(1, len(opts)+1)}
        if answer.get('choice') not in allowed:
            raise ValueError('Unknown choice for ' + k)
        prediction[k] = allowed[answer['choice']]
    return prediction


def evaluate(job, manifest, key):
    seed, shots, target = job
    row = {'seed': seed, 'shots': shots, 'id': target['id'], 'requested_model': MODEL}
    start = time.monotonic()
    attempts = []
    for retry in range(3):
        raw = None
        try:
            raw = request_json(ENDPOINT, key, body_for(examples(manifest, seed, shots), target))
            raw = json.loads(json.dumps(raw).replace(key, '[REDACTED]'))
            row.update(prediction=parse_decisions(raw), raw=raw, attempts=attempts)
            break
        except Exception as e:
            failure = {'error': str(e).replace(key, '[REDACTED]')}
            if raw is not None:
                failure['raw'] = raw
            attempts.append(failure)
            if any(x in failure['error'] for x in ['HTTP 400', 'HTTP 401', 'HTTP 402', 'HTTP 403', 'HTTP 404']):
                break
            if retry < 2:
                time.sleep(3 * 2**retry)
    if 'prediction' not in row:
        row.update(prediction=None, error=attempts[-1]['error'], attempts=attempts)
    row['seconds'] = time.monotonic()-start
    return row


def main():
    key = os.environ.pop('OPENROUTER_API_KEY', '')
    if not key:
        raise RuntimeError('Missing process credential')
    root = Path('runs/openrouter-20261005-v2')
    out = root / MODEL.replace('/', '__')
    manifest_path = Path('prepared/manifest.json')
    manifest = json.loads(manifest_path.read_text())
    out.mkdir(parents=True, exist_ok=True)
    config = {'model': MODEL, 'endpoint': ENDPOINT, 'workers': 3, 'retries': 2,
              'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
              'adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'question_types': 'five choice questions', 'demonstrations': 'state.expert_examples',
              'temperature': None, 'seed': None, 'reasoning': None}
    cfg = out / 'run_config.json'
    if cfg.exists() and json.loads(cfg.read_text()) != config:
        raise ValueError('Different run configuration')
    dump(cfg, config)
    dump(out / 'model_metadata.json', {'id': MODEL, 'context_length': 32000,
        'documentation': 'https://openrouter.ai/typesafe/jev-1.13/',
        'interface': 'Decisions API; five choice answers with probability distributions'})
    path = out / 'predictions.jsonl'
    expected = len(list(jobs(manifest)))
    state = {'model': MODEL, 'status': 'incomplete', 'valid': 0}
    for attempt in range(60):
        done = set()
        if path.exists():
            done = {(r['seed'], r['shots'], r['id']) for r in map(json.loads, path.read_text().splitlines())
                    if r.get('prediction')}
        pending = [j for j in jobs(manifest) if (j[0], j[1], j[2]['id']) not in done]
        print(MODEL, 'pending', len(pending), flush=True)
        if not pending:
            state.update(status='complete', valid=len(done))
            break
        with path.open('a', buffering=1) as handle:
            first = evaluate(pending[0], manifest, key)
            handle.write(json.dumps(first, ensure_ascii=False)+'\n')
            if not first['prediction']:
                print('PREFLIGHT FAILED', first['error'], flush=True)
                state.update(valid=len(done), error=first['error'])
                if any(x in first['error'] for x in ['HTTP 400', 'HTTP 401', 'HTTP 402', 'HTTP 403', 'HTTP 404']):
                    state['status'] = 'blocked'
                    break
            else:
                print('preflight ok', first['prediction'], flush=True)
                with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                    futures = [pool.submit(evaluate, j, manifest, key) for j in pending[1:]]
                    for count, future in enumerate(concurrent.futures.as_completed(futures), len(done)+2):
                        row = future.result()
                        handle.write(json.dumps(row, ensure_ascii=False)+'\n')
                        print(MODEL, count, '/', expected, row['shots'],
                              'ok' if row['prediction'] else row['error'], flush=True)
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        done = {(r['seed'], r['shots'], r['id']) for r in rows if r.get('prediction')}
        if len(done) == expected:
            state.update(status='complete', valid=len(done))
            break
        time.sleep(60)
    dump(root / 'jev_status.json', state)
    if path.exists():
        report(SimpleNamespace(manifest=str(manifest_path), predictions=path, output=out/'metrics.json'))
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        usage = [r['raw'].get('usage', {}) for r in rows if r.get('raw')]
        usage += [a['raw'].get('usage', {}) for r in rows for a in r.get('attempts', []) if a.get('raw')]
        dump(out/'usage.json', {**state, 'requests_logged': len(rows),
            'input_tokens': sum(u.get('input_tokens', 0) for u in usage),
            'output_tokens': sum(u.get('output_tokens', 0) for u in usage),
            'reported_cost_usd': sum(float(u.get('cost') or 0) for u in usage)})
        build(root, manifest)
    print('Jev finished', state, flush=True)


if __name__ == '__main__':
    main()
