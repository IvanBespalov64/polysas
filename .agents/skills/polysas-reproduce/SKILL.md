---
name: polysas-reproduce
description: Run PolySAS training from released PoGE weights, reconstruct Qwen and Grok judge requests, prepare blinded polymer reviews for human experts, and decode returned decisions. For checking previously reported numbers alone, use polysas-audit.
---

# Reproduce PolySAS training and human review

Use Python 3.11 in an isolated environment. Run from the [PolySAS](https://github.com/IvanBespalov64/polysas) repository root. Set S to this skill's scripts directory and DATA to a directory containing the three CSV files and questionnaire_schema.json from [Zenodo](https://doi.org/10.5281/zenodo.25335528). The GitHub checkpoint and pair files were tested at revision 1dc87a12f3454b6c801dbfbf72f7f22b4cd7de88. Use a fresh output directory per run. Keep outputs and participant materials outside version control.

```sh
S="$PWD/.agents/skills/polysas-reproduce/scripts"
DATA="$HOME/polysas-data"
RUN="$HOME/polysas-run"
python3 -m pip install -r "$S/requirements.txt"
```

## Training

This is a reimplementation of the main GRPO trajectory and the separate DPO baseline. Start with offline smoke tests. These perform actual optimizer steps. The GRPO smoke reward is a length function and has no chemical interpretation.

```sh
python3 "$S/train.py" dpo --smoke --out "$RUN/test-dpo"
python3 "$S/train.py" qwen --smoke --data "$DATA" --out "$RUN/test-qwen"
python3 "$S/train.py" grok --smoke --data "$DATA" --out "$RUN/test-grok"
```

For DPO run the following command using the 12,189 training and 2,239 validation pairs in sampled_sbs_data.json. Training retains the published order, batch size 64, beta 0.1 and five epochs. The notebook loads epoch index 2. The descriptive DPO alias in the tested revision matches index 1. Keep the two distinct.

```sh
python3 "$S/train.py" dpo --out "$RUN/dpo"
```

For live GRPO, first confirm the user authorizes sending the demonstration examples and generated SMILES to OpenRouter and paying for the chosen request limit. Read OPENROUTER_API_KEY from the environment. Never print it. Each stage samples 48 groups of 16. The upper bound is 768 requests per stage. The request cap is not a monetary cap. Use a smaller approved limit only if an incomplete run is acceptable. Stop on provider errors or model unavailability. Do not silently substitute judges.

```sh
python3 "$S/train.py" qwen --live --max-calls 768 --data "$DATA" --out "$RUN/qwen"
python3 "$S/train.py" grok --live --max-calls 768 --data "$DATA" --init "$RUN/qwen/step_48/model.safetensors" --out "$RUN/grok"
```

Omit --init to start Grok from the published shared Qwen checkpoint. Released PoGE is always the frozen reference. Qwen uses 16 demonstrations and Grok uses 21 from the demonstration split in the archived order. Q1–Q4 weights are 0.20, 0.35, 0.20 and 0.25. Q5 is diagnostic. Training uses the single-pass group update, no critic, seed 20261008 and the sampling settings in Table S7. Use step_48 for comparisons. The commands do not reproduce the other teacher branches, the pilot or the 100,000-draw library analysis.

For an offline rerun replace --live --max-calls 768 with --replay /path/to/answers.jsonl from a previous live run. Keep the stage and initialization identical. A missing canonical structure stops replay. Historical per-draw answers are not part of the Zenodo release. Record model identifiers, package versions, device, diagnostics and the actual number of completed steps. Hosted model drift and sampling can change results.

## Human review

Generate interactive offline forms. Only RDKit and the Python standard library are needed for preparation. Collection requires Python 3.10+.

```sh
python3 "$S/experts.py" prepare "$DATA" "$RUN/forms"
python3 "$S/experts.py" collect "$RUN/forms/private-key.json" "$RUN/returns" "$RUN/review.json"
```

1. The coordinator keeps private-key.json confidential. It maps opaque filenames to the archived expert slots and tasks. Each expert slot has two independent 100-pair forms and one ordinal form. The 42-structure questionnaire is separate. Use the same slot assignments across the two series. Never send the key, original labels or full folder to a reviewer.
2. Provide only the assigned HTML file to each reviewer. It opens offline in a browser. Reviewers assess the displayed structures, complete each item, then export their JSON. Use separate browser profiles on shared machines. Keep responses private. Store only completed JSON exports in the returns directory.
3. The two pairwise series reuse archived pairs, with randomized order and sides. Original display positions were unavailable. Repeated ordinal assignments are retained. The form labels the 0–4 scale from lowest to highest feasibility. Q1–Q5 options come from Zenodo. Inspect ambiguous stereochemistry against the supplied SMILES.
4. Collection checks packet IDs, duplicates, lengths and allowed answers. Report missing packets before interpreting totals. Each series has 100 shared candidates and 300 judgments. Preserve expert-level variation. The two series use separate comparisons against PoGE.
5. Keep new judgments separate from historical labels and automated scores. Never supply agent-generated decisions as human data. Use polysas-audit on the original release for the archived comparison. A new review can reproduce the protocol but cannot guarantee the original choices.
