#!/usr/bin/env python3
"""Resume one requested model with cooldown; no credential files."""
import argparse,json,os,time
from pathlib import Path
from types import SimpleNamespace
from openrouter_runner import MODELS,request_json,run_model

p=argparse.ArgumentParser()
p.add_argument('--model',required=True,choices=MODELS)
p.add_argument('--rounds',type=int,default=60)
a=p.parse_args()
key=os.environ.pop('OPENROUTER_API_KEY','')
if not key:raise RuntimeError('Missing process credential')
args=SimpleNamespace(manifest='prepared/manifest.json',output='runs/openrouter-20261005-v2',
                     workers=3,max_tokens=16384,reasoning_tokens=1024,retries=2)
m=json.loads(Path(args.manifest).read_text())
meta=next(x for x in request_json('https://openrouter.ai/api/v1/models',key)['data'] if x['id']==a.model)
for attempt in range(a.rounds):
    print('resume round',attempt+1,a.model,flush=True)
    status=run_model(a.model,m,key,args,meta)
    out=Path(args.output)/a.model.replace('/','__')
    rows=[json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
    successful={(r['seed'],r['shots'],r['id']) for r in rows if r.get('prediction')}
    print('successful distinct requests',len(successful),flush=True)
    if len(successful)==399:break
    error=status.get('error','')
    if any(x in error for x in ['HTTP 401','HTTP 402','HTTP 403','HTTP 404']):break
    time.sleep(60)
print('resume finished',a.model,flush=True)
