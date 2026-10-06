"""GPU-side file queue client. API credentials stay on the local judge node."""
import json
import os
import time
import uuid
from pathlib import Path
import numpy as np
from experiments.polymer_rl_judge.reward import aggregate
from src.scoring import is_polymer_smiles, parse_mol
from rdkit import Chem

QUEUE = Path(os.environ.get('POLYSAS_JUDGE_QUEUE', '/home/yagr/PolySAS/experiments/polymer_rl_judge/queue'))


def judge(smiles, role='train', context=None, timeout=86400):
    request_id = uuid.uuid4().hex
    inbox, done = QUEUE/'inbox', QUEUE/'done'
    inbox.mkdir(parents=True, exist_ok=True);done.mkdir(parents=True, exist_ok=True)
    row = {'id': request_id, 'smiles': smiles, 'role': role, 'context': context or {}, 'created': time.time()}
    temporary = inbox/(request_id+'.tmp');target = inbox/(request_id+'.json')
    temporary.write_text(json.dumps(row));temporary.replace(target)
    response = done/(request_id+'.json');start = time.monotonic()
    while not response.exists():
        if time.monotonic()-start > timeout:raise TimeoutError('LLM judge response timeout; no synthetic zero rewards substituted')
        time.sleep(1)
    result = json.loads(response.read_text())
    if result.get('error'):raise RuntimeError('Judge failed: '+result['error'])
    if len(result['predictions']) != len(smiles):raise ValueError('Judge result count mismatch')
    return result['predictions']


class JudgeScorer:
    def __init__(self, profile=None):
        self.profile = profile or os.environ.get('POLYSAS_JUDGE_PROFILE','weighted')
        self.name = 'llm_'+self.profile
        self.run = os.environ.get('POLYSAS_JUDGE_RUN','unspecified')
        self.call = 0

    def reward(self, smiles, return_raw=False, **kwargs):
        self.call += 1
        valid = [i for i,s in enumerate(smiles) if is_polymer_smiles(s)]
        scores = np.zeros(len(smiles), dtype=np.float64)
        if valid:
            canonical = [Chem.MolToSmiles(parse_mol(smiles[i])) for i in valid]
            predictions = judge(canonical, context={'run':self.run,'profile':self.profile,'call':self.call})
            for index, prediction in zip(valid,predictions):scores[index] = aggregate(prediction,self.profile)
        return (scores,scores.copy()) if return_raw else scores
