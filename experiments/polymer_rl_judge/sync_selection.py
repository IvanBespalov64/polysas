"""Fetch selection progress and completed reports/chemical drawings, excluding model weights."""
import io
import json
import os
import shlex
import subprocess
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCAL = HERE / 'selection_continue_20261007'
REMOTE = '/home/yagr/PolySAS/results_v3/llm_judge_rl/selection_continue_20261007'
HOST = 'yagr@100.76.26.71'
SOCKET = os.environ.get('POLYSAS_SSH_SOCKET', '/tmp/polysas-4090-rl-recovery.sock')


def remote(code):
    return subprocess.run(['ssh', '-S', SOCKET, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                           HOST, 'python3 -c ' + shlex.quote(code)],
                          capture_output=True, timeout=90, check=True).stdout


def main():
    LOCAL.mkdir(exist_ok=True)
    (LOCAL/'sync.pid').write_text(str(os.getpid()))
    while True:
        try:
            code = "import pathlib,json; p=pathlib.Path(" + repr(REMOTE) + "); " + \
                   "print(json.dumps({n:(p/n).read_text() for n in ['workflow_status.json','selection_progress.md','REPORT.md'] if (p/n).exists()}))"
            files = json.loads(remote(code))
            for name, content in files.items():
                (LOCAL/name).write_text(content)
            phase = json.loads(files.get('workflow_status.json', '{}')).get('phase')
            print('SYNC_PHASE', phase, flush=True)
            if phase == 'failed':
                return
            if phase == 'complete':
                allowed = ['REPORT.md', 'workflow_status.json', 'selection_progress.md', 'selection_partial.json',
                           'selection_summary.json', 'holdout_summary.json', 'winner.json', 'config.json',
                           'molecule_summary.json', 'molecule_pairs.csv', 'molecules_before_after.png',
                           'molecules_before_after.svg', 'audit_metrics.json', 'audited_sample.jsonl',
                           'final_sample.jsonl', 'generation_config.json', 'train_log.csv', 'train_log.jsonl']
                code = ("import pathlib,tarfile,sys; p=pathlib.Path("+repr(REMOTE)+"); "
                        "t=tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz'); "
                        "[(t.add(f,arcname=str(f.relative_to(p)))) for f in p.rglob('*') "
                        "if f.is_file() and f.name in "+repr(allowed)+"]; t.close()")
                payload = remote(code)
                with tarfile.open(fileobj=io.BytesIO(payload), mode='r:gz') as tar:
                    tar.extractall(LOCAL, filter='data')
                print('SYNC_COMPLETE', LOCAL, flush=True)
                return
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            print('SYNC_RETRY', type(exc).__name__, flush=True)
        time.sleep(30)


if __name__ == '__main__':
    main()
