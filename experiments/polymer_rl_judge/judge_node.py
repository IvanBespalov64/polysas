"""Local OpenRouter judge worker for the remote GPU file queue.

No API credential is transferred to the GPU server. A single writer persists
all structured labels; equivalent canonical SMILES reuse labels across arms.
"""
import concurrent.futures as cf
import hashlib
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'experiments/polymer_fewshot'))
from experiment import examples, parse_response, dump
from openrouter_runner import request_json, body_for
sys.path.insert(0,str(ROOT))
from experiments.polymer_rl_judge.reward import validate

HOST = 'yagr@100.76.26.71'
SOCKET = os.environ.get('POLYSAS_SSH_SOCKET','/tmp/polysas-4090-rl.sock')
REMOTE_QUEUE = os.environ.get('POLYSAS_JUDGE_QUEUE', '/home/yagr/PolySAS/experiments/polymer_rl_judge/queue')
TRAIN_MODEL = os.environ.get('POLYSAS_TRAIN_JUDGE', 'deepseek/deepseek-v4.1-flash')
AUDIT_MODEL = os.environ.get('POLYSAS_AUDIT_JUDGE', 'qwen/qwen3.8-flash')
# Demonstrations follow the model, not its train/audit role; old labels remain compatible.
DEMO_SHOTS = {'deepseek/deepseek-v4.1-flash': 21, 'qwen/qwen3.8-flash': 16}
STATE = Path(os.environ.get('POLYSAS_JUDGE_STATE_DIR', str(HERE)))
MANIFEST = json.loads((ROOT/'experiments/polymer_fewshot/prepared/manifest.json').read_text())
MODELS = {'train':TRAIN_MODEL,'audit':AUDIT_MODEL}


def remote(code, data=None):
    result = subprocess.run(['ssh','-S',SOCKET,'-o','BatchMode=yes',HOST,
                             'python3 -c '+shlex.quote(code)], input=data,
                            text=True,capture_output=True,timeout=45,check=True)
    return result.stdout


class TransientJudgeError(RuntimeError):pass


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE/'judge_node.pid').write_text(str(os.getpid()))
    keys = json.loads(os.environ.pop('OPENROUTER_JUDGE_KEYS'))
    semaphores = [threading.Semaphore(12) for _ in keys]
    args = SimpleNamespace(max_tokens=16384,reasoning_tokens=1024)
    cache_path = HERE/'judge_cache.jsonl';cache = {}
    cache_tag = hashlib.sha256(json.dumps({'manifest':MANIFEST,'parameters':[.6,.95,42,16384,1024]},sort_keys=True).encode()).hexdigest()
    if cache_path.exists():
        for row in map(json.loads,cache_path.read_text().splitlines()):
            if row.get('cache_tag') == cache_tag:cache[(row['model'],row['smiles'])] = row['prediction']
    # Legacy labels have the same DeepSeek prompt/demo order and decoding settings.
    from rdkit import Chem
    legacy = ROOT/'experiments/polymer_distillation/labels/qwen_train.jsonl'
    if legacy.exists():
        for row in map(json.loads,legacy.read_text().splitlines()):
            if row.get('teacher') == 'deepseek/deepseek-v4.1-flash' and row.get('teacher') in MODELS.values() and row.get('prediction'):
                smiles = row.get('smiles')
                if smiles and Chem.MolFromSmiles(smiles):
                    cache.setdefault((row['teacher'],Chem.MolToSmiles(Chem.MolFromSmiles(smiles))),validate(row['prediction']))
    lock = threading.Lock();cooldowns = {};counter = 0
    completed = 0;cost = 0.;start = time.monotonic()
    if cache_path.exists():
        for row in map(json.loads,cache_path.read_text().splitlines()):
            completed += 1
            cost += float(row.get('raw',{}).get('usage',{}).get('cost') or 0)
            for attempt in row.get('attempts',[]):cost += float((attempt.get('raw') or {}).get('usage',{}).get('cost') or 0)
    def evaluate(model,smiles,slot):
        key = keys[slot];attempts = []
        with semaphores[slot]:
            for retry in range(3):
                with lock:delay = max(0.,cooldowns.get(model,0)-time.monotonic())
                if delay:time.sleep(delay)
                request = body_for(model,examples(MANIFEST,42,DEMO_SHOTS.get(model,21)),{'smiles':smiles},args)
                response = None;t0 = time.monotonic()
                try:
                    response = request_json('https://openrouter.ai/api/v1/chat/completions',key,request,timeout=300)
                    response = json.loads(json.dumps(response).replace(key,'[REDACTED]'))
                    choice = response['choices'][0]
                    if choice.get('finish_reason') == 'length':raise ValueError('Truncated judge response')
                    prediction = validate(parse_response(choice['message'].get('content')))
                    return {'model':model,'smiles':smiles,'prediction':prediction,'raw':response,
                            'seconds':time.monotonic()-t0,'attempts':attempts,'cache_tag':cache_tag}
                except Exception as exc:
                    error = str(exc)
                    for credential in keys:error = error.replace(credential,'[REDACTED]')
                    attempts.append({'error':error[:1500],'raw':response})
                    if any(code in error for code in ['HTTP 400','HTTP 401','HTTP 402','HTTP 403','HTTP 404','content_filter']):break
                    if 'HTTP 429' in error:
                        with lock:cooldowns[model] = time.monotonic()+60*(retry+1)
                    else:time.sleep(min(60,5*2**retry))
        error = attempts[-1]['error']
        failure = RuntimeError if any(code in error for code in ['HTTP 400','HTTP 401','HTTP 402','HTTP 403','HTTP 404','content_filter']) else TransientJudgeError
        raise failure(json.dumps({'model':model,'error':error},ensure_ascii=False))
    pool = cf.ThreadPoolExecutor(max_workers=36)
    pending = {};requests = {};errors = {};retry_after = {};transient_retries = 0
    print('JUDGE_NODE_READY cache',len(cache),'workers',36,'train',TRAIN_MODEL,'audit',AUDIT_MODEL,flush=True)
    last_status = 0
    while True:
        for pair,future in list(pending.items()):
            if future.done():
                del pending[pair]
                try:
                    row = future.result();cache[pair] = row['prediction'];completed += 1
                    cost += float(row['raw'].get('usage',{}).get('cost') or 0)
                    for attempt in row['attempts']:cost += float((attempt.get('raw') or {}).get('usage',{}).get('cost') or 0)
                    with cache_path.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
                except TransientJudgeError as exc:
                    transient_retries += 1;retry_after[pair] = time.monotonic()+60
                    print('JUDGE_TRANSIENT_RETRY',str(exc),flush=True)
                except Exception as exc:
                    errors[pair] = str(exc)
                    print('JUDGE_ERROR',str(exc),flush=True)
        code = "import pathlib,json; p=pathlib.Path("+repr(REMOTE_QUEUE+'/inbox')+"); print(json.dumps({'requests':[json.loads(f.read_text()) for f in sorted(p.glob('*.json'))[:24]],'complete':(p.parent/'experiment_complete.json').exists()}))"
        try:
            payload = json.loads(remote(code)); inbox = payload['requests']
            if payload['complete'] and not inbox and not pending and not requests:
                print('JUDGE_NODE_COMPLETE',flush=True); pool.shutdown(); break
        except Exception as exc:
            print('QUEUE_CONNECTION_RETRY',type(exc).__name__,flush=True);time.sleep(5);continue
        for row in inbox:
            requests[row['id']] = row
            model = MODELS[row['role']]
            for smiles in row['smiles']:
                pair = (model,smiles)
                if pair not in cache and pair not in pending and pair not in errors and time.monotonic() >= retry_after.get(pair,0):
                    pending[pair] = pool.submit(evaluate,model,smiles,counter%len(keys));counter += 1
        for request_id,row in list(requests.items()):
            pairs = [(MODELS[row['role']],s) for s in row['smiles']]
            failures = [errors[p] for p in pairs if p in errors]
            if failures:result = {'id':request_id,'error':failures[0]}
            elif all(p in cache for p in pairs):result = {'id':request_id,'predictions':[cache[p] for p in pairs]}
            else:continue
            code = ("import pathlib,json,sys; p=pathlib.Path("+repr(REMOTE_QUEUE)+"); r=json.load(sys.stdin); "
                    "t=p/'done'/(r['id']+'.tmp'); t.write_text(json.dumps(r)); t.replace(p/'done'/(r['id']+'.json')); "
                    "(p/'inbox'/(r['id']+'.json')).unlink(missing_ok=True)")
            try:
                remote(code,json.dumps(result))
            except (subprocess.SubprocessError, OSError) as exc:
                # Delivery is idempotent; retain the request and cached labels on disconnect.
                print('RESULT_DELIVERY_RETRY', type(exc).__name__, flush=True)
                continue
            with (STATE/'served_requests.jsonl').open('a') as f:
                f.write(json.dumps(row|{'result':result,'served':time.time()})+'\n')
            del requests[request_id]
        if time.monotonic()-last_status > 15:
            status = {'completed_new_labels':completed,'cached_labels':len(cache),'pending_labels':len(pending),
                      'waiting_batches':len(requests),'reported_api_cost':cost,'elapsed_seconds':time.monotonic()-start,
                      'train_model':TRAIN_MODEL,'audit_model':AUDIT_MODEL,'workers':36,'errors':len(errors),'transient_retries':transient_retries,'updated_at':time.time()}
            dump(STATE/'judge_status.json',status);print('JUDGE_STATUS',json.dumps(status),flush=True);last_status = time.monotonic()
        time.sleep(2)


if __name__ == '__main__':main()
