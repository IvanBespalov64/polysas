"""Independent reporter for a running grid whose scheduler predates reporting."""
import json
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.polymer_rl_judge.summarize import summarize
base=ROOT/'results_v3/llm_judge_rl/pilot_seed42'
while True:
    try:
        if (base/'status.json').exists():summarize(base)
        marker=ROOT/'experiments/polymer_rl_judge/queue/experiment_complete.json'
        if marker.exists():break
    except (json.JSONDecodeError,FileNotFoundError):pass
    time.sleep(30)
print('REPORTER_COMPLETE',flush=True)
