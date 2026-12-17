"""Generate offline review packets and decode answers with a separate private key."""
import argparse
import base64
import csv
import json
import random
import secrets
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path


@lru_cache(None)
def depict(smiles):
    from rdkit import Chem
    from rdkit.Chem.Draw import rdMolDraw2D
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    d = rdMolDraw2D.MolDraw2DCairo(780, 410)
    d.drawOptions().includeMetadata = False
    d.DrawMolecule(mol)
    d.FinishDrawing()
    return base64.b64encode(d.GetDrawingText()).decode()


def prepare(data, out, seed):
    def read(name):
        with (data / name).open() as fp:
            return list(csv.DictReader(fp))

    schema = json.loads((data / "questionnaire_schema.json").read_text())["questions"]
    questions = [schema[f"question_{i}"] for i in range(1, 6)]
    ordinal = [dict(text_en="Rate synthetic feasibility from 0 (lowest) to 4 (highest).",
                    options={str(i): str(i) for i in range(5)})]
    pair = [dict(text_en="Which repeat unit is more feasible to synthesize?",
                 options={"A": "Left (A)", "B": "Right (B)"})]
    groups = defaultdict(list)
    for r in read("sbs_expert_choices_600_anonymized.csv"):
        groups[r["expert_id"], r["stage"]].append([r["candidate_smiles"], r["opponent_smiles"]])
    for r in read("polymer_feasibility_ratings_501_anonymized.csv"):
        groups[r["expertid"], "ordinal"].append([r["smiles"]])
    groups["reviewer", "questionnaire"] = [[r["smiles"]] for r in read("questionnaire_demo_holdout_labels.csv")]
    if sorted(map(len, groups.values())) != sorted([100]*6 + [554, 79, 32, 42]):
        raise ValueError("Check the Zenodo release and expert assignments")
    rng = random.Random(seed)
    template = Path(__file__).with_name("form.html").read_text()
    out.mkdir(parents=True, exist_ok=False)
    key = {}
    packets = list(groups.items())
    rng.shuffle(packets)
    for (expert, task), rows in packets:
        packet = f"{rng.getrandbits(96):024x}"
        qs = {"questionnaire": questions, "ordinal": ordinal}.get(task, pair)
        rng.shuffle(rows)
        visible, private = [], []
        for structures in rows:
            flip = len(structures) == 2 and rng.choice([False, True])
            sides = structures[::-1] if flip else structures
            visible.append([dict(smiles=s, image=depict(s)) for s in sides])
            private.append(dict(structures=structures, aligned_side=("B" if flip else "A")
                                if len(structures) == 2 else None))
        key[packet] = dict(expert=expert, task=task, rows=private, options=[list(q["options"]) for q in qs])
        payload = json.dumps(dict(id=packet, rows=visible, questions=qs)).replace("<", r"\u003c")
        (out / (packet + ".html")).write_text(template.replace("PACKET_JSON", payload))
    (out / "private-key.json").write_text(json.dumps(dict(seed=seed, packets=key)))
    print("Forms:", len(key), "Unique structures without depiction:", sum(
        not depict(s) for s in {s for rows in groups.values() for row in rows for s in row}))


def collect(keyfile, folder, out):
    key = json.loads(keyfile.read_text())["packets"]
    results, seen, rates = [], set(), defaultdict(Counter)
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_text())
        pid = data["id"]
        if pid not in key or pid in seen:
            raise ValueError(f"Unknown or duplicate packet {pid}")
        seen.add(pid)
        meta = key[pid]
        for row, answers in zip(meta["rows"], data["answers"], strict=True):
            if not isinstance(answers, list) or not all(
                    value in options for value, options in zip(answers, meta["options"], strict=True)):
                raise ValueError(f"Invalid answers in {pid}")
            result = dict(packet=pid, task=meta["task"], expert=meta["expert"], answers=answers, **row)
            if row["aligned_side"]:
                result["winner"] = "aligned_candidate" if answers[0] == row["aligned_side"] else "released_poge"
                rates[meta["task"]][result["winner"]] += 1
            results.append(result)
    if not results:
        raise ValueError("No completed packets")
    report = dict(completed=len(seen), missing=sorted(set(key)-seen), choices=rates)
    with out.open("x") as fp:
        json.dump(dict(summary=report, records=results), fp, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    first = commands.add_parser("prepare")
    first.add_argument("data", type=Path)
    first.add_argument("out", type=Path)
    first.add_argument("--seed", type=int, default=secrets.randbits(128))
    second = commands.add_parser("collect")
    for arg in ("keyfile", "folder", "out"):
        second.add_argument(arg, type=Path)
    args = vars(parser.parse_args())
    {"prepare": prepare, "collect": collect}[args.pop("action")](**args)
