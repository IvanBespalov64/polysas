"""Reproducible mixed-source selection; human benchmark and Grok test stay separate."""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'experiments/polymer_fewshot'))
from experiment import dump


def strings(path):
    decoder = json.JSONDecoder()
    with path.open() as f:
        buffer, pos, eof = '', 0, False
        while True:
            while pos < len(buffer) and buffer[pos] in ' \n\r\t[,': pos += 1
            if pos < len(buffer) and buffer[pos] == ']': return
            try:
                value, end = decoder.raw_decode(buffer, pos)
            except json.JSONDecodeError:
                if eof: raise
                buffer = buffer[pos:] + f.read(1024*1024)
                pos = 0
                eof = len(buffer) == 0
                if eof: return
                continue
            yield value
            pos = end


def main():
    RDLogger.DisableLog('rdApp.*')
    rng = random.Random(20261005)
    old = json.loads((ROOT/'experiments/polymer_fewshot/prepared/manifest.json').read_text())
    excluded = {r['smiles'] for r in old['demo_pool']+old['test']}
    fingerprint = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    seen = set(excluded)
    pools = {'polyinfo': [], 'poge': []}

    def add(smiles, source):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1: return
        if sum(a.GetAtomicNum()==0 for a in mol.GetAtoms()) != 2: return
        if not 4 <= mol.GetNumHeavyAtoms() <= 160: return
        canonical = Chem.MolToSmiles(mol)
        if canonical in seen: return
        seen.add(canonical)
        pools[source].append({'id': hashlib.sha256(canonical.encode()).hexdigest()[:16],
                              'smiles': canonical, 'source': source,
                              'fingerprint': fingerprint.GetFingerprint(mol)})

    path = ROOT/'result/updated_polyinfo.csv'
    for row in csv.DictReader(path.open()): add(row['SMILES'], 'polyinfo')
    print('PolyInfo candidates', len(pools['polyinfo']), flush=True)
    for path in sorted((ROOT/'poge').glob('*shard.json')):
        chosen = set(rng.sample(range(5000000), 7000))
        last_index = max(chosen)
        for index, smiles in enumerate(strings(path)):
            if index in chosen: add(smiles, 'poge')
            if index >= last_index: break
        print(path.name, 'PoGE candidates', len(pools['poge']), flush=True)
    selected = []
    for source, pool in pools.items():
        rng.shuffle(pool)
        test = pool[:100]
        test_fps = [r['fingerprint'] for r in test]
        training = []
        for row in pool[100:]:
            similarity = max(DataStructs.BulkTanimotoSimilarity(row['fingerprint'], test_fps))
            if similarity >= .90: continue
            row['max_similarity_to_same_source_test'] = similarity
            training.append(row)
            if len(training) == 900: break
        if len(training) != 900: raise ValueError('Not enough candidates '+source)
        for row in training: row['partition'] = 'qwen_train'
        for row in test: row['partition'] = 'grok_test'
        selected += training + test
    # Cross-source exact duplicates were removed above; prevent high-similarity cross-source leakage too.
    test_fps = [r['fingerprint'] for r in selected if r['partition']=='grok_test']
    for source in pools:
        used = {r['id'] for r in selected}
        bad = [r for r in selected if r['partition']=='qwen_train' and r['source']==source
               and max(DataStructs.BulkTanimotoSimilarity(r['fingerprint'], test_fps)) >= .90]
        for row in bad: selected.remove(row)
        needed = len(bad)
        for row in pools[source]:
            if needed == 0: break
            if row['id'] in used: continue
            similarity = max(DataStructs.BulkTanimotoSimilarity(row['fingerprint'], test_fps))
            if similarity >= .90: continue
            row.update(partition='qwen_train', max_similarity_to_test=similarity)
            selected.append(row); used.add(row['id']); needed -= 1
        if needed: raise ValueError('Cannot replace similar structures')
    for row in selected: row.pop('fingerprint')
    rng.shuffle(selected)
    assert len(selected)==2000 and len({r['smiles'] for r in selected})==2000
    manifest = {'seed':20261005, 'structures':selected, 'human_manifest':str(ROOT/'experiments/polymer_fewshot/prepared/manifest.json'),
        'teacher_settings': {'qwen_train':{'model':'qwen/qwen3.8-flash','shots':16,'demo_seed':42,'n':1800},
                             'grok_test':{'model':'x-ai/grok-4.7','shots':8,'demo_seed':42,'n':200}},
        'source_counts':{'polyinfo':1000,'poge':1000}, 'cross_test_similarity_limit':.90,
        'excluded_human_structures':len(excluded), 'selection':'Random source-balanced sample; two connected attachment stars; 4–160 heavy atoms; canonical deduplication',
        'source_files': [str(ROOT/'result/updated_polyinfo.csv')]+[str(p) for p in sorted((ROOT/'poge').glob('*shard.json'))]}
    dump(OUT/'data/manifest.json', manifest)
    dump(OUT/'data/human_manifest.json', old)
    print('Prepared 1800 Qwen training / 200 Grok independent test',flush=True)


if __name__=='__main__': main()
