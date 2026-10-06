"""Online unconditional DPO with judge-ranked valid polymers and a fixed prior."""
import argparse
import json
import os
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPT2LMHeadModel
ROOT = Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from run_poge_ppo import TokenizerWrapper,set_seed,generate_batch,decode_smiles,token_logprobs,save_jsonl,evaluate_batch
from run_poge_sft import encode_batch
from src.scoring import is_polymer_smiles
from experiments.polymer_rl_judge.bridge import JudgeScorer


def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=24);p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--lr',type=float,default=2e-6)
    p.add_argument('--beta',type=float,default=.1);p.add_argument('--final-samples',type=int,default=64)
    p.add_argument('--output-dir',required=True);a=p.parse_args();set_seed(a.seed)
    device=torch.device('cuda');out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(a)|{'profile':os.environ['POLYSAS_JUDGE_PROFILE'],'algorithm':'online_DPO','reference':'original_PoGE_prior'},indent=2))
    tokenizer=TokenizerWrapper(str(ROOT/'poge/data/smiles_bpe_tokenizer_543.model'))
    model=GPT2LMHeadModel.from_pretrained(str(ROOT/'poge/data/sft')).to(device)
    ref=GPT2LMHeadModel.from_pretrained(str(ROOT/'poge/data/sft')).to(device).eval()
    for parameter in ref.parameters():parameter.requires_grad_(False)
    scorer=JudgeScorer();optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=.01)
    updates=0
    for step in range(1,a.steps+1):
        model.eval();sequences,_,spec=generate_batch(model,tokenizer,a.batch_size,device,1.2)
        smiles=decode_smiles(tokenizer,sequences,spec['pad'],spec['eos'],spec['bos'])
        rewards,_=scorer.reward(smiles,return_raw=True)
        valid=sorted([i for i,s in enumerate(smiles) if is_polymer_smiles(s)],key=lambda i:rewards[i])
        pairs=[];margin=.4 if scorer.profile=='sum' else .1
        for j in range(min(4,len(valid)//2)):
            loser,winner=valid[j],valid[-1-j]
            if rewards[winner]-rewards[loser]>=margin and smiles[winner]!=smiles[loser]:pairs.append((winner,loser))
        loss_value=None
        if pairs:
            winners=[smiles[i] for i,j in pairs];losers=[smiles[j] for i,j in pairs]
            ids_w,mask_w,_=encode_batch(tokenizer,winners,device);ids_l,mask_l,_=encode_batch(tokenizer,losers,device)
            def logp(policy,ids,mask):
                lp,m,_=token_logprobs(policy,ids,mask);return (lp*m).sum(1)
            with torch.no_grad():reference=logp(ref,ids_w,mask_w)-logp(ref,ids_l,mask_l)
            # Dropout stays off; this is sequence-total DPO log likelihood.
            difference=logp(model,ids_w,mask_w)-logp(model,ids_l,mask_l)-reference
            loss=-F.logsigmoid(a.beta*difference).mean()
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
            loss_value=float(loss.detach());updates+=1
        record={'step':step,'reward_mean':float(rewards.mean()),'valid':len(valid)/len(smiles),'pairs':len(pairs),'loss':loss_value,'updates':updates}
        with (out/'train_log.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        print('DPO_STEP',json.dumps(record),flush=True)
        if step%8==0 or step==a.steps:model.save_pretrained(out/f'ckpt_step_{step:04d}')
    model.save_pretrained(out/'best_agent');all_smiles=[];all_rewards=[]
    for offset in range(0,a.final_samples,64):
        sequences,_,spec=generate_batch(model,tokenizer,min(64,a.final_samples-offset),device,1.2)
        smi=decode_smiles(tokenizer,sequences,spec['pad'],spec['eos'],spec['bos']);rewards,_=scorer.reward(smi,return_raw=True)
        all_smiles.extend(smi);all_rewards.extend(rewards.tolist())
    save_jsonl(out/'final_sample.jsonl',[{'smiles':s,'reward':r,'valid':is_polymer_smiles(s)} for s,r in zip(all_smiles,all_rewards)])
    stats=evaluate_batch(all_smiles,np.array(all_rewards),set());stats['updates']=updates
    (out/'final_stats.json').write_text(json.dumps(stats,indent=2));print('DPO_COMPLETE',flush=True)


if __name__=='__main__':main()
