"""GPU-side scheduler: three simultaneous arms, common prior, Qwen audit."""
import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.polymer_rl_judge.reward import KEYS,WEIGHTS,utilities,aggregate,feasible
from experiments.polymer_rl_judge.bridge import judge,JudgeScorer,QUEUE
from src.scoring import is_polymer_smiles,parse_mol
from rdkit import Chem


def audit(path):
    rows=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    valid=[i for i,r in enumerate(rows) if is_polymer_smiles(r['smiles'])]
    canonical=[Chem.MolToSmiles(parse_mol(rows[i]['smiles'])) for i in valid]
    # Both judges see identical generated structures, with no run/reward hint.
    for role in ['train','audit']:
        preds=judge(canonical,role=role,context={'evaluation':str(path.parent),'role':role}) if canonical else []
        for i,pred in zip(valid,preds):rows[i][role+'_prediction']=pred
    metrics={'n':len(rows),'valid_fraction':len(valid)/len(rows),'unique_fraction':len({r['smiles'] for r in rows})/len(rows)}
    for role in ['train','audit']:
        all_utilities=np.zeros((len(rows),4));strict=np.zeros(len(rows))
        reasons={};uncertain={}
        for i in valid:
            pred=rows[i][role+'_prediction'];all_utilities[i]=utilities(pred);strict[i]=feasible(pred)
            reasons[str(pred['question_5'])]=reasons.get(str(pred['question_5']),0)+1
            for q,last in zip(KEYS[:4],[5,5,6,5]):
                if pred[q]==last:uncertain[q]=uncertain.get(q,0)+1
        metrics[role]={'per_question_utility':all_utilities.mean(0).tolist(),'mean_reward':float(all_utilities.mean()),
                       'sum_reward':float(all_utilities.sum(1).mean()),
                       'weighted_reward':float((all_utilities@np.array(WEIGHTS)).mean()),
                       'strict_feasibility_rate':float(strict.mean()),'refusal_reason_counts':reasons,'uncertain_counts':uncertain}
    (path.parent/'audited_sample.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (path.parent/'audit_metrics.json').write_text(json.dumps(metrics,indent=2))
    return metrics


def prior_sample(out,n):
    import torch
    from transformers import GPT2LMHeadModel
    from run_poge_ppo import TokenizerWrapper,set_seed,generate_batch,decode_smiles,save_jsonl
    set_seed(424242);model=GPT2LMHeadModel.from_pretrained(str(ROOT/'poge/data/sft')).to('cuda').eval()
    tokenizer=TokenizerWrapper(str(ROOT/'poge/data/smiles_bpe_tokenizer_543.model'))
    rows=[]
    for offset in range(0,n,64):
        seq,_,spec=generate_batch(model,tokenizer,min(64,n-offset),torch.device('cuda'),1.2)
        rows.extend({'smiles':s,'valid':is_polymer_smiles(s)} for s in decode_smiles(tokenizer,seq,spec['pad'],spec['eos'],spec['bos']))
    out.mkdir(parents=True,exist_ok=True);save_jsonl(out/'final_sample.jsonl',rows)
    del model;torch.cuda.empty_cache()


def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--steps',type=int,default=24)
    p.add_argument('--final-samples',type=int,default=64);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--tag');p.add_argument('--arms',nargs='+',help='Explicit METHOD_PROFILE conditions')
    args=p.parse_args();tag=args.tag or ('smoke' if args.smoke else 'pilot_seed42')
    if Path(tag).name != tag or tag in ['.', '..']:p.error('tag must be a directory name')
    if args.steps < 1 or args.final_samples < 1:p.error('steps and final-samples must be positive')
    base=ROOT/'results_v3/llm_judge_rl'/tag;base.mkdir(parents=True,exist_ok=True)
    run_list=[(method,profile) for method in ['grpo','ppo','dpo'] for profile in (['weighted'] if args.smoke else ['mean','sum','weighted'])]
    if not args.smoke:run_list.extend(('grpo',q) for q in ['q1','q2','q3','q4'])
    if args.arms:
        allowed=set(run_list)
        try:run_list=[tuple(arm.split('_',1)) for arm in args.arms]
        except ValueError:p.error('invalid arm')
        if any(arm not in allowed for arm in run_list) or len(set(run_list))!=len(run_list):p.error('invalid or duplicate arm')
    config={'phase':tag,'steps':1 if args.smoke else args.steps,'batch_size':8 if args.smoke else 16,
            'final_samples':8 if args.smoke else args.final_samples,'seed':args.seed,'parallel_gpu_jobs':3,
            'weights':list(WEIGHTS),'arms':run_list,'train_judge':os.environ.get('POLYSAS_TRAIN_JUDGE','deepseek/deepseek-v4.1-flash'),
            'audit_judge':os.environ.get('POLYSAS_AUDIT_JUDGE','qwen/qwen3.8-flash'),
            'interpretation':'Pilot, one seed. Utility mapping/weights are hypotheses. Audit is another LLM, not experimental synthesis or expert validation.',
            'mean_sum':'sum=4*mean; same ranking. GRPO standardized advantages and DPO preference pairs are scale invariant; PPO critic is not.'}
    (base/'config.json').write_text(json.dumps(config,indent=2));results={}
    def run_arm(method,profile):
        name=method+'_'+profile;out=base/name;out.mkdir(exist_ok=True)
        if (out/'audit_metrics.json').exists():return name,{'status':'complete','metrics':json.loads((out/'audit_metrics.json').read_text())}
        env=os.environ.copy();env['POLYSAS_JUDGE_PROFILE']=profile;env['POLYSAS_JUDGE_RUN']=tag+'/'+name
        command=[sys.executable,str(ROOT/('experiments/polymer_rl_judge/run_dpo.py' if method=='dpo' else 'run_poge_'+method+'.py')),
                 '--steps',str(config['steps']),'--batch-size',str(config['batch_size']),'--final-samples',str(config['final_samples']),
                 '--seed',str(args.seed),'--output-dir',str(out)]
        if method!='dpo':command+=['--scorer','llm','--eval-every','8','--save-every','8','--kl-coef','0.05']
        if method=='grpo':command+=['--group-size',str(config['batch_size'])]
        with (out/'run.log').open('a') as f:
            process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT)
            (out/'pid').write_text(str(process.pid));exit_code=process.wait()
        if exit_code:return name,{'status':'failed','exit_code':exit_code,'log':str(out/'run.log')}
        return name,{'status':'complete','metrics':audit(out/'final_sample.jsonl')}
    with cf.ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(run_arm,*arm) for arm in run_list]
        for future in cf.as_completed(futures):
            try:name,result=future.result()
            except Exception as exc:name='scheduler_error_'+str(len(results));result={'status':'failed','error':str(exc)}
            results[name]=result;(base/'status.json').write_text(json.dumps(results,indent=2));print('ARM_COMPLETE',name,json.dumps(result),flush=True)
    if not args.smoke:
        prior=base/'prior_baseline'
        if not (prior/'final_sample.jsonl').exists():prior_sample(prior,args.final_samples)
        results['prior_baseline']={'status':'complete','metrics':audit(prior/'final_sample.jsonl')}
    (base/'status.json').write_text(json.dumps(results,indent=2))
    failed=[name for name,r in results.items() if r['status']!='complete']
    from experiments.polymer_rl_judge.summarize import summarize
    summarize(base)
    print('GRID_COMPLETE',tag,'failed',failed,flush=True)
    if not args.smoke:(QUEUE/'experiment_complete.json').write_text(json.dumps({'results':str(base),'failed':failed}))
    if failed:sys.exit(1)


if __name__=='__main__':main()
