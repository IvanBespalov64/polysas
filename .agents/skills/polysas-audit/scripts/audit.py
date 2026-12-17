"""Verify the PolySAS public release without loading model objects."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def check(ok, message):
    if not ok:
        raise SystemExit(message)


def digest(path):
    with path.open('rb') as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
        return h.hexdigest()


def audit(folder):
    def read(name):
        with (folder / name).open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    q = read('questionnaire_demo_holdout_labels.csv')
    ratings = read('polymer_feasibility_ratings_501_anonymized.csv')
    sbs = read('sbs_expert_choices_600_anonymized.csv')
    splits = Counter(x['split'] for x in q)
    counts = [len(ratings), len({x['smiles'] for x in ratings})]
    check(splits == {'demo_pool': 21, 'test': 21} and len({x['structure_id'] for x in q}) == 42, str(splits))
    check(counts == [665, 501], f'Ratings and structures: {counts}')
    report = dict(split=splits, ratings=counts[0], structures=counts[1])
    check(len(sbs) == 600, f'Found {len(sbs)} comparisons')
    for stage, expected in [('grok_grpo_vs_poge', [85, 81, 80]), ('naive_dpo_vs_poge', [64, 64, 62])]:
        rows = [r for r in sbs if r['stage'] == stage]
        check(len(rows) == 300, f'{stage}: found {len(rows)} rows')
        candidates = set(r['candidate_smiles'] for r in rows)
        check(len(candidates) == 100, f'{stage}: unexpected candidate count')
        wins = []
        for i in range(1, 4):
            group = [r for r in rows if r['expert_id'] == f'expert_{i}']
            check(len(group) == 100 and {r['candidate_smiles'] for r in group} == candidates,
                  f'{stage}: incomplete or duplicate assignments for expert {i}')
            tally = Counter(r['winner'] for r in group)
            check(set(tally) <= {'aligned_candidate', 'released_poge'}, f'Unknown choice in {stage}')
            wins.append(tally['aligned_candidate'])
        check(wins == expected, f'{stage}: observed {wins}, expected {expected}')
        report[stage] = dict(expert_wins=wins, wins=sum(wins), judgments=len(rows),
                             percent=round(100 * sum(wins) / len(rows), 2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--checkpoints', type=Path)
    args = parser.parse_args()
    if not (args.data or args.checkpoints):
        parser.error('Supply --data or --checkpoints')
    result = audit(args.data) if args.data else {}
    if args.checkpoints:
        hashes = json.loads(Path(__file__).with_name('sha256.json').read_text())
        for name, value in hashes.items():
            check(digest(args.checkpoints / name) == value, f'Checksum mismatch: {name}')
        result['verified_files'] = len(hashes)
        result['dpo_alias_matches'] = [n for n in hashes if n.startswith('dpo_epoch')
                                       and hashes[n] == hashes['model_poge_sbs_dpo.pt']]
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
