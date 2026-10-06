#!/usr/bin/env python3
"""Wait for the initial batch, resume missing items, write the comparison."""
import argparse,concurrent.futures,csv,json,os,time
from pathlib import Path
from types import SimpleNamespace
from openrouter_runner import MODELS,request_json,run_model
from experiment import dump

p=argparse.ArgumentParser();p.add_argument('--parent-pid',type=int,required=True);a=p.parse_args()
key=os.environ.pop('OPENROUTER_API_KEY','')
if not key:raise RuntimeError('Missing process credential')
root=Path('runs/openrouter-20261005-v2')
args=SimpleNamespace(manifest='prepared/manifest.json',output=str(root),workers=3,
                     max_tokens=16384,reasoning_tokens=1024,retries=2)
manifest=json.loads(Path(args.manifest).read_text())
print('Waiting for initial batch',a.parent_pid,flush=True)
while True:
    try:os.kill(a.parent_pid,0)
    except ProcessLookupError:break
    time.sleep(30)


def valid_ids(model):
    p=root/model.replace('/','__')/'predictions.jsonl'
    if not p.exists():return set()
    return {(r['seed'],r['shots'],r['id']) for r in map(json.loads,p.read_text().splitlines())
            if r.get('prediction')}


def finish(model):
    metadata=json.loads((root/model.replace('/','__')/'model_metadata.json').read_text())
    for attempt in range(60):
        n=len(valid_ids(model))
        print(model,'valid',n,flush=True)
        if n==399:return {'model':model,'status':'complete','valid':n}
        try:
            status=run_model(model,manifest,key,args,metadata)
            error=status.get('error','')
            if any(x in error for x in ['HTTP 401','HTTP 402','HTTP 403','HTTP 404']):
                return {'model':model,'status':'blocked','valid':len(valid_ids(model)),'error':error}
        except Exception as e:
            print(model,'resume error',str(e).replace(key,'[REDACTED]'),flush=True)
        time.sleep(60)
    return {'model':model,'status':'incomplete','valid':len(valid_ids(model))}

with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    states=list(pool.map(finish,MODELS))
dump(root/'final_status.json',states)
rows=[]
for model in MODELS:
    mp=root/model.replace('/','__')/'metrics.json'
    if not mp.exists():continue
    m=json.loads(mp.read_text())
    groups={k:[r for r in m['results'] if r['shots']==k and r['completed_requests']==r['expected_requests']]
            for k in manifest['sizes']}
    for k,items in groups.items():
        if not items:continue
        delta=m.get('paired_deltas',{}).get(str(k),{})
        ci=delta.get('paired_structure_bootstrap_95_ci',[None,None])
        rows.append({'model':model,'shots':k,'orders':len(items),
                     'mean_accuracy':sum(r['mean_accuracy'] for r in items)/len(items),
                     'mean_macro_f1':sum(sum(q['macro_f1'] for q in r['questions'].values())/5 for r in items)/len(items),
                     'delta_vs_zero':delta.get('accuracy_delta_vs_zero'), 'delta_ci_low':ci[0],'delta_ci_high':ci[1]})
if rows:
    with (root/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    lines=['# OpenRouter: оценивание полимеров','',
           'Одинаковый тест, 21 структура; accuracy усреднена по пяти вопросам. Ничьи экспертов исключены из hard metrics.',
           'Размеры few-shot используют три вложенных порядка; zero-shot вычислен один раз.','',
           '| Модель | Примеров | Порядков | Accuracy | Macro-F1 |',
           '|---|---:|---:|---:|---:|']
    for r in rows:lines.append(f"| {r['model']} | {r['shots']} | {r['orders']} | {r['mean_accuracy']:.1%} | {r['mean_macro_f1']:.3f} |")
    lines+=['','Статус покрытия: '+json.dumps(states,ensure_ascii=False),
            '', 'Расход токенов и стоимость сохранены в usage.json по каждой модели. Бюджет reasoning задаётся через low для DeepSeek/Qwen Max и через 1024 токена для Qwen Flash; эти режимы не гарантированно эквивалентны.']
    (root/'comparison.md').write_text('\n'.join(lines)+'\n')
print('Comparison ready',flush=True)
