"""Label selected structures; credentials stay in process memory."""
import concurrent.futures
import collections
import csv
import hashlib
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'experiments/polymer_fewshot'))
from experiment import KEYS,dump,examples,parse_response
from openrouter_runner import body_for,request_json

COOLDOWN={}
COOLDOWN_LOCK=threading.Lock()


def run_queue(pending,credentials,workers_per_credential,execute):
    """Each credential has a fixed worker count; all workers share one job queue."""
    if len({r['id'] for r in pending})!=len(pending):raise ValueError('Duplicate pending id')
    tasks=queue.Queue();results=queue.Queue()
    for row in pending:tasks.put(row)

    def worker(credential):
        while True:
            try:row=tasks.get_nowait()
            except queue.Empty:return
            try:result=execute(row,credential)
            except Exception as e:
                result={**row,'prediction':None,'error':str(e).replace(credential['key'],'[REDACTED]'),
                        'credential_slot':credential['slot'],'attempts':[],'seconds':0}
            results.put(result)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers_per_credential*len(credentials)) as pool:
        workers=[pool.submit(worker,credential) for credential in credentials
                 for _ in range(workers_per_credential)]
        for _ in pending:yield results.get()
        for future in workers:future.result()


def evaluate(row,model,demos,key,credential_slot=None):
    result={**row,'teacher':model}
    if credential_slot:result['credential_slot']=credential_slot
    attempts=[]; start=time.monotonic()
    args=SimpleNamespace(max_tokens=16384,reasoning_tokens=1024)
    for retry in range(5):
        raw=None
        try:
            while True:
                with COOLDOWN_LOCK:delay=COOLDOWN.get(model,0)-time.monotonic()
                if delay<=0:break
                time.sleep(min(delay,30))
            raw=request_json('https://openrouter.ai/api/v1/chat/completions',key,body_for(model,demos,row,args))
            raw=json.loads(json.dumps(raw).replace(key,'[REDACTED]'))
            if raw.get('error'):raise ValueError(json.dumps(raw['error']))
            choice=raw['choices'][0]
            if choice.get('finish_reason')=='content_filter':
                result.update(prediction=None,error='Terminal provider refusal',terminal=True,raw=raw)
                break
            if choice.get('finish_reason')=='length':raise ValueError('Truncated final answer')
            result.update(prediction=parse_response(choice['message'].get('content')),raw=raw)
            break
        except Exception as e:
            failure={'error':str(e).replace(key,'[REDACTED]')}
            if raw is not None:failure['raw']=raw
            attempts.append(failure)
            if any(x in failure['error'] for x in ['HTTP 400','HTTP 401','HTTP 402','HTTP 403','HTTP 404']):break
            if 'HTTP 429' in failure['error']:
                delay=min(240,60*2**retry)
                with COOLDOWN_LOCK:COOLDOWN[model]=max(COOLDOWN.get(model,0),time.monotonic()+delay)
                print(model,'rate limit; shared cooldown',delay,'seconds',flush=True)
            elif retry<4:time.sleep(3*2**retry)
    if 'prediction' not in result:result.update(prediction=None,error=attempts[-1]['error'])
    result.update(attempts=attempts,seconds=time.monotonic()-start)
    return result


def main():
    multiple=os.environ.pop('OPENROUTER_TRAIN_KEYS','')
    single=os.environ.pop('OPENROUTER_QWEN_KEY','')
    grok=os.environ.pop('OPENROUTER_GROK_KEY','')
    train_keys=json.loads(multiple) if multiple else [{'slot':'train_key','key':single}]
    keys={'qwen_train':train_keys,'grok_test':[{'slot':'grok_key','key':grok}]}
    if not all(item.get('key') for pool in keys.values() for item in pool):raise RuntimeError('Missing teacher credentials')
    path=HERE/'data/manifest.json'
    manifest=json.loads(path.read_text())
    human=json.loads((HERE/'data/human_manifest.json').read_text())
    out=HERE/'labels';out.mkdir(exist_ok=True)
    config={'manifest_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'labeler_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'teachers':manifest['teacher_settings'],'workers':{'qwen_train':12*len(train_keys),'grok_test':4},
            'credential_slots':{part:[item['slot'] for item in pool] for part,pool in keys.items()},
            'workers_per_credential':{'qwen_train':12,'grok_test':4},
            'queue_policy':'One shared unique-job queue; each credential has a fixed worker cap; fast workers take the next pending structure',
            'retries':4,'rate_limit_backoff_seconds':[60,120,240],
            'temperature':.6,'top_p':.95,'seed':42,'max_tokens':16384,
            'reasoning':{'qwen_train':({'max_tokens':1024} if manifest['teacher_settings']['qwen_train']['model']=='qwen/qwen3.8-flash' else {'effort':'low'}),'grok_test':{'effort':'low'}}}
    cfg=out/'config.json'
    if cfg.exists() and json.loads(cfg.read_text())!=config:
        previous=json.loads(cfg.read_text())
        stable=['manifest_sha256','teachers','temperature','top_p','seed','max_tokens','reasoning']
        if any(previous[k]!=config[k] for k in stable):raise ValueError('Annotation semantics changed')
        history=out/'config_history.json'
        revisions=json.loads(history.read_text()) if history.exists() else []
        revisions.append(previous);dump(history,revisions)
    dump(cfg,config)

    def annotate(partition):
        teacher=manifest['teacher_settings'][partition]
        data=[r for r in manifest['structures'] if r['partition']==partition]
        demos=examples(human,teacher['demo_seed'],teacher['shots'])
        file=out/(partition+'.jsonl')
        for iteration in range(30):
            rows=[json.loads(s) for s in file.read_text().splitlines()] if file.exists() else []
            done={r['id'] for r in rows if r.get('prediction') or r.get('terminal')}
            pending=[r for r in data if r['id'] not in done]
            print(partition,'pending',len(pending),flush=True)
            if not pending:break
            with file.open('a',buffering=1) as handle:
                credential=keys[partition][0]
                first=evaluate(pending[0],teacher['model'],demos,credential['key'],credential['slot'])
                handle.write(json.dumps(first,ensure_ascii=False)+'\n')
                if not first.get('prediction'):
                    print(partition,'preflight failed',first.get('error'),flush=True)
                    if any(x in first.get('error','') for x in ['HTTP 400','HTTP 401','HTTP 402','HTTP 403','HTTP 404']):
                        return {'partition':partition,'status':'blocked','error':first['error']}
                    time.sleep(30);continue
                print(partition,'preflight ok',flush=True)
                def execute(row,credential):
                    return evaluate(row,teacher['model'],demos,credential['key'],credential['slot'])
                completed=run_queue(pending[1:],keys[partition],config['workers_per_credential'][partition],execute)
                for count,r in enumerate(completed,len(done)+2):
                    handle.write(json.dumps(r,ensure_ascii=False)+'\n')
                    print(partition,count,'/',len(data),'ok' if r.get('prediction') else r.get('error'),flush=True)
            time.sleep(3)
        rows=[json.loads(s) for s in file.read_text().splitlines()]
        latest={}
        for r in rows:
            if r['id'] not in latest or r.get('prediction') or not latest[r['id']].get('prediction'):latest[r['id']]=r
        raw=[r['raw'] for r in rows if r.get('raw')]+[a['raw'] for r in rows for a in r.get('attempts',[]) if a.get('raw')]
        usage=[r.get('usage') or {} for r in raw]
        state={'partition':partition,'teacher':teacher['model'],'expected':len(data),
               'teacher_distribution':dict(collections.Counter(r['teacher'] for r in latest.values() if r.get('prediction'))),
               'valid':sum(bool(r.get('prediction')) for r in latest.values()),
               'terminal_refusals':sum(bool(r.get('terminal')) for r in latest.values()),
               'reported_cost_usd':sum(float(u.get('cost') or 0) for u in usage)}
        state['status']='complete' if state['valid']==len(data) else 'incomplete'
        dump(out/(partition+'_status.json'),state)
        with (out/(partition+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['id','smiles','source','teacher']+KEYS)
            writer.writeheader()
            for r in latest.values():
                if r.get('prediction'):writer.writerow({k:r[k] for k in ['id','smiles','source','teacher']}|r['prediction'])
        return state

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        states=list(pool.map(annotate,['qwen_train','grok_test']))
    dump(out/'status.json',states)
    if not all(s['status']=='complete' for s in states):
        print('Incomplete annotation; training not started',states,flush=True);return
    print('Annotation complete; starting boosting comparison',states,flush=True)
    subprocess.run(['/opt/anaconda3/bin/python3.12','-u',str(HERE/'train.py')],cwd=ROOT,check=True)


if __name__=='__main__':main()
