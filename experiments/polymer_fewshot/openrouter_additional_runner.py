#!/usr/bin/env python3
"""Parallel fixed-test experiment; credential stays in memory, never in artifacts."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from experiment import KEYS, OPTIONS, dump, examples, messages, parse_response, report

MODELS = ['deepseek/deepseek-v4.1-flash', 'qwen/qwen3.8-max-0902', 'qwen/qwen3.8-flash']
SCHEMA = {'type': 'object', 'properties': {
    k: {'type': 'integer', 'enum': list(range(1, len(o)+1))} for k,o in zip(KEYS, OPTIONS)},
    'required': KEYS, 'additionalProperties': False}


def request_json(url, key, body=None, timeout=600):
    headers={'Authorization':'Bearer '+key, 'Content-Type':'application/json',
             'X-OpenRouter-Title':'PolySAS few-shot evaluation', 'User-Agent':'PolySAS/1.0'}
    req=urllib.request.Request(url, headers=headers, data=json.dumps(body).encode() if body else None)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        # No headers or credential enter logs, including exception bodies.
        msg=e.read(4000).decode(errors='replace').replace(key,'[REDACTED]')
        raise RuntimeError(f'HTTP {e.code}: {msg}') from None


def jobs(manifest):
    for seed in map(int,manifest['orders']):
        for shots in manifest['sizes']:
            if shots==0 and seed!=int(next(iter(manifest['orders']))):continue
            for target in manifest['test']:
                yield seed,shots,target


def body_for(model, demo, target, args):
    return {'model':model, 'messages':messages(demo,target),
            **({'temperature':0.6} if model.startswith('anthropic/') else {}),
            'max_tokens':args.max_tokens,
            'reasoning': ({'max_tokens': args.reasoning_tokens} if model == 'qwen/qwen3.8-flash'
                          else {'effort': 'low'}),
            'response_format':{'type':'json_schema','json_schema':{
                'name':'polymer_assessment','strict':True,'schema':SCHEMA}},
            'provider':{'require_parameters':True}}


def evaluate(model, job, manifest, key, args):
    seed,shots,target=job
    row={'seed':seed,'shots':shots,'id':target['id'],'requested_model':model}
    body=body_for(model,examples(manifest,seed,shots),target,args)
    attempts=[]
    start=time.monotonic()
    for retry in range(args.retries+1):
        raw=None
        try:
            raw=request_json('https://openrouter.ai/api/v1/chat/completions',key,body)
            # Redact defensively before any persistence.
            raw=json.loads(json.dumps(raw).replace(key,'[REDACTED]'))
            if raw.get('error'):raise ValueError(json.dumps(raw['error']))
            c=raw['choices'][0]
            if c.get('finish_reason')=='length':raise ValueError('Generation truncated at max_tokens')
            pred=parse_response(c['message'].get('content'))
            row.update(prediction=pred,raw=raw,attempts=attempts)
            break
        except Exception as e:
            failure={'error':str(e).replace(key,'[REDACTED]')}
            if raw is not None:failure['raw']=raw
            attempts.append(failure)
            # Account errors / missing endpoint must not create a retry storm.
            if any(x in failure['error'] for x in ['HTTP 401','HTTP 402','HTTP 403','HTTP 404']):break
            if retry<args.retries:time.sleep(min(30,2**retry*3))
    else:row.update(prediction=None,error=attempts[-1]['error'],attempts=attempts)
    if 'prediction' not in row:row.update(prediction=None,error=attempts[-1]['error'],attempts=attempts)
    row['seconds']=time.monotonic()-start
    return row


def run_model(model,manifest,key,args,metadata):
    out=Path(args.output)/model.replace('/','__')
    out.mkdir(parents=True,exist_ok=True)
    config={'model':model,'manifest_sha256':hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
            'temperature':0.6 if model.startswith('anthropic/') else None,'top_p':None,'seed':None,'max_tokens':args.max_tokens,
            'reasoning': ({'max_tokens': args.reasoning_tokens} if model == 'qwen/qwen3.8-flash'
                          else {'effort': 'low'}),'schema':SCHEMA,
            'workers':args.workers,'retries':args.retries,'provider_require_parameters':True,
            'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    cfg=out/'run_config.json'
    if cfg.exists() and json.loads(cfg.read_text())!=config:
        raise ValueError('Different run configuration in '+str(out))
    dump(cfg,config);dump(out/'model_metadata.json',metadata)
    path=out/'predictions.jsonl'
    done=set()
    if path.exists():
        for line in path.read_text().splitlines():
            r=json.loads(line)
            if r.get('prediction'):done.add((r['seed'],r['shots'],r['id']))
    pending=[j for j in jobs(manifest) if (j[0],j[1],j[2]['id']) not in done]
    print(model,'pending',len(pending),flush=True)
    with path.open('a',buffering=1) as handle:
        # Gate the batch on a valid response; first prediction is part of the test.
        if pending:
            first=evaluate(model,pending[0],manifest,key,args)
            handle.write(json.dumps(first,ensure_ascii=False)+'\n')
            if not first['prediction']:
                print(model,'PREFLIGHT FAILED',first['error'],flush=True)
                return {'model':model,'status':'preflight_failed','error':first['error']}
            print(model,'preflight ok',first['prediction'],flush=True)
            pending=pending[1:]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            active={pool.submit(evaluate,model,j,manifest,key,args):j for j in pending}
            count=len(done)+(1 if pending or not done else 0)
            for future in concurrent.futures.as_completed(active):
                row=future.result()
                handle.write(json.dumps(row,ensure_ascii=False)+'\n')
                count+=1
                print(model,count,'/',399,row['shots'],row['id'],
                      'ok' if row['prediction'] else row['error'],flush=True)
    report(SimpleNamespace(manifest=args.manifest,predictions=path,output=out/'metrics.json'))
    rows=[json.loads(s) for s in path.read_text().splitlines()]
    all_usage=[r['raw'].get('usage',{}) for r in rows if r.get('raw')]
    all_usage += [a['raw'].get('usage',{}) for r in rows for a in r.get('attempts',[]) if a.get('raw')]
    costs=[float(u['cost']) for u in all_usage if u.get('cost') is not None]
    usage={'model':model,'status':'complete','requests_logged':len(rows),
           'valid':sum(bool(r.get('prediction')) for r in rows),
           'prompt_tokens':sum(u.get('prompt_tokens',0) for u in all_usage),
           'completion_tokens':sum(u.get('completion_tokens',0) for u in all_usage),
           'reported_cost_usd':sum(costs),'usage_with_cost':len(costs)}
    dump(out/'usage.json',usage)
    return usage


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',default='prepared/manifest.json')
    p.add_argument('--output',default='runs/openrouter-20261005-v2')
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--max-tokens',type=int,default=16384)
    p.add_argument('--reasoning-tokens',type=int,default=1024)
    p.add_argument('--retries',type=int,default=2)
    args=p.parse_args()
    key=os.environ.pop('OPENROUTER_API_KEY','')
    if not key:raise RuntimeError('OPENROUTER_API_KEY must be supplied in process environment')
    # Remove it from the environment inherited by any future child process.
    manifest=json.loads(Path(args.manifest).read_text())
    catalog=request_json('https://openrouter.ai/api/v1/models',key)
    metadata={m['id']:m for m in catalog['data'] if m['id'] in MODELS}
    missing=set(MODELS)-set(metadata)
    if missing:raise RuntimeError('Unavailable requested models: '+str(sorted(missing)))
    try:
        status=request_json('https://openrouter.ai/api/v1/key',key)['data']
        dump(Path(args.output)/'account_at_start.json',{
            k:status.get(k) for k in ['limit_remaining','is_free_tier','rate_limit']})
    except Exception as e:print('Key status unavailable:',str(e).replace(key,'[REDACTED]'),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        fs={pool.submit(run_model,m,manifest,key,args,metadata[m]):m for m in MODELS}
        result=[]
        for f in concurrent.futures.as_completed(fs):
            try:result.append(f.result())
            except Exception as e:result.append({'model':fs[f],'status':'failed',
                                                'error':str(e).replace(key,'[REDACTED]')})
            dump(Path(args.output)/'summary.json',result)
    print('DONE',json.dumps(result),flush=True)

if __name__=='__main__':main()
