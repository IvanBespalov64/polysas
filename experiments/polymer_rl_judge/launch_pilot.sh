#!/usr/bin/env bash
set -euo pipefail
cd /home/yagr/PolySAS
python_bin=/home/yagr/anaconda3/envs/polysas/bin/python
"$python_bin" - <<'PY'
import json,time
from pathlib import Path
root=Path('results_v3/llm_judge_rl/smoke')
start=time.monotonic()
while True:
 path=root/'status.json'
 if path.exists():
  try:status=json.loads(path.read_text())
  except json.JSONDecodeError:time.sleep(2);continue
  if any(r['status']=='failed' for r in status.values()):raise SystemExit('Smoke failed; pilot not started')
  if len(status)==3 and all(r['status']=='complete' for r in status.values()):break
 if time.monotonic()-start>3600:raise SystemExit('Smoke timeout; pilot not started')
 time.sleep(5)
print('All three GPU smoke arms and Qwen audits passed; starting 13-arm pilot',flush=True)
PY
exec "$python_bin" -u experiments/polymer_rl_judge/run_grid.py --steps 24 --final-samples 64 --seed 42
