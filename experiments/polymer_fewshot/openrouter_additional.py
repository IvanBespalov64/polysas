#!/usr/bin/env python3
"""Run three additional models concurrently with identical frozen experiment settings."""
import concurrent.futures
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from experiment import dump
from openrouter_additional_runner import request_json, run_model
from ordinal_report import build

MODELS = ['anthropic/claude-sonnet-5.5', 'anthropic/claude-opus-5.5', 'openai/gpt-6.1-sol']


def main():
    key = os.environ.pop('OPENROUTER_API_KEY', '')
    if not key:
        raise RuntimeError('Missing process credential')
    root = Path('runs/openrouter-20261005-v2')
    args = SimpleNamespace(manifest='prepared/manifest.json', output=str(root),
                           workers=3, max_tokens=16384, reasoning_tokens=1024, retries=2)
    manifest = json.loads(Path(args.manifest).read_text())
    metadata = {m['id']: m for m in request_json('https://openrouter.ai/api/v1/models', key)['data']}
    if any(m not in metadata for m in MODELS):
        raise RuntimeError('Requested model missing from catalog')

    def finish(model):
        path = root / model.replace('/', '__') / 'predictions.jsonl'
        for _ in range(60):
            try:
                result = run_model(model, manifest, key, args, metadata[model])
                rows = [json.loads(s) for s in path.read_text().splitlines()]
                valid = {(r['seed'], r['shots'], r['id']) for r in rows if r.get('prediction')}
                if len(valid) == 399:
                    return {'model': model, 'status': 'complete', 'valid': 399}
                error = result.get('error', '')
                if any(x in error for x in ['HTTP 401', 'HTTP 402', 'HTTP 403', 'HTTP 404']):
                    return {'model': model, 'status': 'blocked', 'valid': len(valid), 'error': error}
            except Exception as e:
                print(model, 'resume error', str(e).replace(key, '[REDACTED]'), flush=True)
            time.sleep(60)
        return {'model': model, 'status': 'incomplete'}

    states = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for future in concurrent.futures.as_completed([pool.submit(finish, m) for m in MODELS]):
            states.append(future.result())
            dump(root / 'additional_status.json', states)
    build(root, manifest)
    print('Additional models finished', states, flush=True)


if __name__ == '__main__':
    main()
