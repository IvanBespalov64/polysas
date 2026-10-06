#!/usr/bin/env python3
"""Grouped, reproducible few-shot polymer assessment; prepare/run/report."""
import argparse
import collections
import hashlib
import json
import random
import re
import time
import urllib.request
from pathlib import Path

QUESTIONS = [
    'Можно ли предложить мономер или набор мономеров и реалистичную полимеризационную реакцию, которые приводят к этой повторяющейся структуре?',
    'Можно ли подобрать правдоподобный способ полимеризации, при котором преимущественно образуется именно такая цепь, а не другой продукт, смеси продуктов или сшитый материал?',
    'Существуют ли эти мономеры или разумные предшественники, которые можно получить обычным синтетическим маршрутом?',
    'Если целью является получение полимерного материала с этим мономерным звеном, считаете ли вы это реалистичной лабораторной целью?',
    'Если вы считаете это мономерное звено нереальным – укажите основную причину отказа:',
]
YES = ['да', 'скорее да, чем нет', 'скорее нет, чем да', 'нет', 'не уверен']
OPTIONS = [YES, YES, [
    'мономер коммерчески доступен', 'описан в литературе и доступен коротким маршрутом',
    'синтез возможен, но требует сложного или длинного маршрута', 'синтез крайне проблематичен',
    'мономер структурно нереалистичен', 'не уверен'], YES, [
    'считаю реальным', 'невозможно предложить мономеры', 'мономеры слишком нестабильны',
    'отсутствует реалистичный механизм полимеризации', 'функциональные группы несовместимы',
    'вероятно сшивание или неправильная топология', 'мономер получить слишком сложно',
    'структура возможна, но практически нецелесообразна', 'недостаточно информации', 'другое']]
KEYS = [f'question_{i}' for i in range(1, 6)]
SYSTEM = ('Вы эксперт по химии полимеров. SMILES описывает повторяющееся звено, а * — точки продолжения цепи. '
          'Оцените реалистичность синтеза именно этой цепи. Учитывайте механизм, доступность мономеров, '
          'совместимость групп и риск сшивания. Не считайте сложную структуру автоматически невозможной. '
          'Примеры — экспертные оценки; новые структуры оценивайте самостоятельно. '
          'Ответьте только JSON с ключами question_1,...,question_5 и целыми кодами категорий.\n' +
          '\n'.join(f'{k}: {q}\n' + '; '.join(f'{i}: {v}' for i, v in enumerate(o, 1))
                    for k, q, o in zip(KEYS, QUESTIONS, OPTIONS)))


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def prepare(args):
    from rdkit import Chem
    raw = Path(args.input).read_bytes()
    source = json.loads(raw)
    grouped, audit = {}, []
    for expert, rows in source.items():
        for index, row in enumerate(rows):
            mol = Chem.MolFromSmiles(row['smiles'])
            if mol is None:
                raise ValueError(f'Invalid SMILES: {expert}, row {index}')
            smiles = Chem.MolToSmiles(mol)
            labels = {k: row[k] for k in KEYS}
            for k, options in zip(KEYS, OPTIONS):
                if type(labels[k]) is not int or not 1 <= labels[k] <= len(options):
                    raise ValueError(f'Invalid category {expert} {index} {k}')
            entry = grouped.setdefault(smiles, {'smiles': smiles, 'experts': {}})
            if expert in entry['experts']:
                audit.append({'smiles': smiles, 'expert': expert, 'previous': entry['experts'][expert],
                              'replacement': labels, 'row': index})
            # File order is the only available order; do not infer timestamps.
            entry['experts'][expert] = labels
    records = []
    for smiles, entry in sorted(grouped.items()):
        labels, votes = {}, {}
        for k in KEYS:
            count = collections.Counter(v[k] for v in entry['experts'].values())
            best = max(count.values())
            winners = [v for v, n in count.items() if n == best]
            labels[k] = winners[0] if len(winners) == 1 else None
            votes[k] = dict(count)
        records.append({'id': hashlib.sha256(smiles.encode()).hexdigest()[:16], **entry,
                        'labels': labels, 'votes': votes})
    random.Random(args.split_seed).shuffle(records)
    half = len(records) // 2
    pool, test = records[:half], records[half:]
    sizes = sorted({0, 1, 2, 4, 8, 16, half} & set(range(half + 1)))
    orders = {}
    for seed in args.seeds:
        ids = [r['id'] for r in pool]
        random.Random(seed).shuffle(ids)
        orders[str(seed)] = ids
    manifest = {'source_sha256': hashlib.sha256(raw).hexdigest(), 'split_seed': args.split_seed,
                'sizes': sizes, 'orders': orders, 'demo_pool': pool, 'test': test,
                'duplicate_policy': 'one vote per expert; last occurrence in supplied file; no timestamp inferred',
                'ties': 'no hard target on plurality ties; retain expert votes for soft agreement',
                'canonicalization': 'RDKit canonical isomeric SMILES; no repeat-unit rotation equivalence',
                'counts': {'raw_rows': sum(map(len, source.values())), 'unique_structures': len(records),
                           'demo_pool': len(pool), 'test': len(test), 'replaced_duplicates': len(audit)}}
    dump(Path(args.output) / 'manifest.json', manifest)
    dump(Path(args.output) / 'duplicate_audit.json', audit)
    print(json.dumps(manifest['counts'], ensure_ascii=False), 'shots:', sizes)


def examples(manifest, seed, shots):
    lookup = {r['id']: r for r in manifest['demo_pool']}
    return [lookup[rid] for rid in manifest['orders'][str(seed)][:shots]]


def messages(demos, target):
    result = [{'role': 'system', 'content': SYSTEM}]
    for row in demos:
        result.extend([{'role': 'user', 'content': 'SMILES: ' + row['smiles']},
                       {'role': 'assistant', 'content': json.dumps(
                           {k: v for k, v in row['labels'].items() if v is not None}, ensure_ascii=False)}])
    result.append({'role': 'user', 'content': 'SMILES: ' + target['smiles']})
    return result


def parse_response(content):
    if not isinstance(content, str) or not content.strip():
        raise ValueError('Empty final answer')
    content = re.sub(r'<think>.*?</think>', '', content, flags=re.S)
    decoder = json.JSONDecoder()
    for match in re.finditer(r'\{', content):
        try:
            obj, _ = decoder.raw_decode(content[match.start():])
            if all(type(obj.get(k)) is int and 1 <= obj[k] <= len(o) for k, o in zip(KEYS, OPTIONS)):
                return {k: obj[k] for k in KEYS}
        except (ValueError, TypeError, AttributeError):
            pass
    raise ValueError('Response does not contain valid five-question JSON')


class PredictionError(ValueError):
    def __init__(self, message, raw):
        super().__init__(message)
        self.raw = raw


class ChatBackend:
    def __init__(self, args):
        import os
        self.args = args
        self.key = os.environ.get('POLYMER_API_KEY', '')

    def predict(self, demos, target):
        body = {'model': self.args.model, 'messages': messages(demos, target), 'temperature': self.args.temperature,
                'max_tokens': self.args.max_tokens, 'reasoning_effort': self.args.reasoning_effort}
        if self.args.reasoning_budget is not None:
            body['reasoning_budget_tokens'] = self.args.reasoning_budget
        headers = {'Content-Type': 'application/json'}
        if self.key:
            headers['Authorization'] = 'Bearer ' + self.key
        request = urllib.request.Request(self.args.base_url.rstrip('/') + '/chat/completions',
                                         data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(request, timeout=self.args.timeout) as response:
            raw = json.load(response)
        choice = raw['choices'][0]
        if choice.get('finish_reason') == 'length':
            raise PredictionError('Generation truncated at max_tokens', raw)
        content = choice['message'].get('content')
        if not isinstance(content, str) or not content.strip():
            raise PredictionError('Empty final answer', raw)
        try:
            return parse_response(content), raw
        except ValueError as e:
            raise PredictionError(str(e), raw) from e


class JevBackend:
    def __init__(self, args):
        import sys
        sys.path.insert(0, str(Path(args.openjev_code).resolve()))
        from openjev_decide import OpenJev
        self.model = OpenJev.from_pretrained(args.model, subfolder=args.subfolder, device='cuda',
                                             bs=1, max_len=32768)
        # Keep the complete few-shot state and target together; no silent clipping.
        self.model.window_chars = 10**9

    def predict(self, demos, target):
        state = SYSTEM.split('Ответьте только JSON')[0]
        for row in demos:
            state += '\nЭкспертный пример SMILES: ' + row['smiles'] + '\n' + '\n'.join(
                QUESTIONS[i] + ' Ответ: ' + OPTIONS[i][row['labels'][k] - 1]
                for i, k in enumerate(KEYS) if row['labels'][k] is not None)
        state += '\nОцените новую структуру SMILES: ' + target['smiles']
        questions = [{'type': 'choice', 'instructions': q, 'options': o} for q, o in zip(QUESTIONS, OPTIONS)]
        from openjev_decide import TEMPLATE
        for q in questions:
            for option in q['options']:
                hypothesis = TEMPLATE.format(instr=q['instructions'], label=option, crit=option)
                text = self.model.ce.template.format(premise=state.strip(), hypothesis=hypothesis.strip())
                n = len(self.model.tok(text, truncation=False)['input_ids'])
                if n > self.model.ce.max_len:
                    raise ValueError(f'openjev context overflow: {n} > {self.model.ce.max_len}')
        raw = self.model.decide(state, questions)
        pred = {k: o.index(max(r['probabilities'], key=r['probabilities'].get)) + 1
                for k, o, r in zip(KEYS, OPTIONS, raw)}
        return pred, raw


def run(args):
    manifest = json.loads(Path(args.manifest).read_text())
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
    config = {k: v for k, v in vars(args).items() if k != 'func'}
    config['manifest_sha256'] = fingerprint
    config_path = output / 'run_config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError('Existing output has different run configuration; use a new directory')
    dump(config_path, config)
    backend = ChatBackend(args) if args.backend == 'chat' else JevBackend(args)
    path = output / 'predictions.jsonl'
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if r.get('prediction'):
                done.add((r['seed'], r['shots'], r['id']))
    with path.open('a', buffering=1) as handle:
        for seed in map(int, manifest['orders']):
            for shots in manifest['sizes']:
                # Zero-shot is identical across seeds and is evaluated once.
                if shots == 0 and seed != int(next(iter(manifest['orders']))):
                    continue
                demos = examples(manifest, seed, shots)
                for target in manifest['test']:
                    if (seed, shots, target['id']) in done:
                        continue
                    started = time.time()
                    row = {'seed': seed, 'shots': shots, 'id': target['id']}
                    try:
                        pred, raw = backend.predict(demos, target)
                        row.update(prediction=pred, raw=raw)
                    except Exception as e:
                        row.update(prediction=None, error=str(e))
                        if hasattr(e, 'raw'):
                            row['raw'] = e.raw
                    row['seconds'] = time.time() - started
                    handle.write(json.dumps(row, ensure_ascii=False) + '\n')
                    print(seed, shots, target['id'], 'ok' if row['prediction'] else row['error'], flush=True)


def metrics(pairs, options):
    n = len(pairs)
    if not n:
        return {'n': 0, 'accuracy': None, 'macro_f1': None}
    active = sorted(set(y for y, _ in pairs))
    f1 = []
    confusion = [[0] * len(options) for _ in options]
    for y, p in pairs:
        if p is not None:
            confusion[y - 1][p - 1] += 1
    for c in active:
        tp = sum(y == c and p == c for y, p in pairs)
        fp = sum(y != c and p == c for y, p in pairs)
        fn = sum(y == c and p != c for y, p in pairs)
        f1.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0)
    ordinal = [(y, p) for y, p in pairs if p is not None and y <= 4 and p <= 4]
    return {'n': n, 'accuracy': sum(y == p for y, p in pairs) / n,
            'macro_f1': sum(f1) / len(f1), 'macro_f1_classes': active,
            'invalid': sum(p is None for _, p in pairs), 'confusion': confusion,
            'ordinal_mae_1_to_4': sum(abs(y-p) for y,p in ordinal)/len(ordinal) if ordinal else None}


def report(args):
    manifest = json.loads(Path(args.manifest).read_text())
    test = {r['id']: r for r in manifest['test']}
    runs = {}
    for line in Path(args.predictions).read_text().splitlines():
        r = json.loads(line)
        key = (r['seed'], r['shots'], r['id'])
        if key not in runs or r.get('prediction'):
            runs[key] = r
    results = []
    for seed, shots in sorted({(s, k) for s, k, _ in runs}):
        preds = {rid: r['prediction'] for (s, k, rid), r in runs.items() if (s,k)==(seed,shots)}
        entry = {'seed': seed, 'shots': shots, 'completed_requests': len(preds),
                 'expected_requests': len(test), 'questions': {}}
        for key, opts in zip(KEYS, OPTIONS):
            pairs = [(r['labels'][key], (preds.get(rid) or {}).get(key))
                     for rid,r in test.items() if r['labels'][key] is not None]
            m = metrics(pairs, opts)
            votes = []
            for rid, r in test.items():
                p = (preds.get(rid) or {}).get(key)
                count = r['votes'][key]
                votes.append(count.get(str(p), 0) / sum(count.values()))
            m['mean_expert_vote_agreement'] = sum(votes) / len(votes)
            if key not in ('question_1', 'question_2', 'question_4'):
                m.pop('ordinal_mae_1_to_4')
            entry['questions'][key] = m
        entry['mean_accuracy'] = sum(v['accuracy'] for v in entry['questions'].values()) / 5
        results.append(entry)
    baseline = {}
    for k, opts in zip(KEYS, OPTIONS):
        count = collections.Counter(r['labels'][k] for r in manifest['demo_pool'] if r['labels'][k] is not None)
        majority = count.most_common(1)[0][0]
        baseline[k] = {'category': majority, **metrics([(r['labels'][k], majority) for r in test.values()
                                                     if r['labels'][k] is not None], opts)}
    # Paired bootstrap over structures, averaging demo-order repeats before resampling.
    zero = {rid: r['prediction'] for (s,k,rid),r in runs.items() if k == 0}
    deltas = {}
    for shots in manifest['sizes']:
        if shots == 0:
            continue
        values = []
        for rid, target in test.items():
            groups = [r for (s,k,i),r in runs.items() if k == shots and i == rid]
            expected = len(manifest['orders'])
            if rid not in zero or len(groups) != expected:
                continue
            gold = {k:v for k,v in target['labels'].items() if v is not None}
            if not gold:
                continue
            z = sum((zero[rid] or {}).get(k)==v for k,v in gold.items()) / len(gold)
            few = sum(sum((r['prediction'] or {}).get(k)==v for k,v in gold.items()) / len(gold)
                      for r in groups) / len(groups)
            values.append(few-z)
        evaluable = sum(any(v is not None for v in r["labels"].values()) for r in test.values())
        if values and len(values) == evaluable:
            rng = random.Random(42)
            samples = sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(2000))
            deltas[str(shots)] = {'accuracy_delta_vs_zero': sum(values)/len(values),
                                 'paired_structure_bootstrap_95_ci': [samples[49],samples[1949]]}
    valid_count = sum(bool(r.get('prediction')) for r in runs.values())
    dump(args.output, {'validity': {'successful_requests': valid_count,
                                  'observed_requests': len(runs),
                                  'usable_for_quality_assessment': valid_count > 0},
                      'results': results, 'training_majority_baseline': baseline, 'paired_deltas': deltas,
                      'notes': ['Missing/invalid predictions count as incorrect.',
                                'Macro-F1 over target-present classes; unseen predictions are penalized.',
                                'Expert ties excluded from hard metrics; vote agreement retains ties.',
                                'Small fixed test; bootstrap does not establish generalization to all polymers.']})
    for r in results:
        print(r['seed'],r['shots'],round(r['mean_accuracy'],4),r['completed_requests'])


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--input', default='data/results.json')
    prep.add_argument('--output', default='prepared')
    prep.add_argument('--split-seed', type=int, default=20261004)
    prep.add_argument('--seeds', type=int, nargs='+', default=[17, 42, 123])
    prep.set_defaults(func=prepare)
    r = sub.add_parser('run')
    r.add_argument('--manifest', default='prepared/manifest.json')
    r.add_argument('--backend', choices=['chat','openjev'], default='chat')
    r.add_argument('--model', default='strata')
    r.add_argument('--base-url', default='http://127.0.0.1:8080/v1')
    r.add_argument('--subfolder', default='qwen3.5-4b-nli-v5')
    r.add_argument('--openjev-code', default='openjev-code')
    r.add_argument('--reasoning-effort', default='medium')
    r.add_argument('--temperature', type=float, default=0)
    r.add_argument('--reasoning-budget', type=int, default=None)
    r.add_argument('--max-tokens', type=int, default=4096)
    r.add_argument('--timeout', type=int, default=600)
    r.add_argument('--output', required=True)
    r.set_defaults(func=run)
    rep = sub.add_parser('report')
    rep.add_argument('--manifest', default='prepared/manifest.json')
    rep.add_argument('--predictions', required=True)
    rep.add_argument('--output', required=True)
    rep.set_defaults(func=report)
    args = p.parse_args()
    args.func(args)

if __name__ == '__main__':
    main()
