---
name: polysas-audit
description: Recalculate PolySAS blinded expert preferences, verify the questionnaire split and rating counts, or check the published PoGE weights for the polymer generation study. Use for replication and manuscript checks. Does not train models or estimate experimental synthesis success.
---

# PolySAS audit

Use the three CSV files from [Zenodo](https://doi.org/10.5281/zenodo.25335528) and, for model verification, the checkpoints directory from [PolySAS](https://github.com/IvanBespalov64/polysas/tree/1dc87a12f3454b6c801dbfbf72f7f22b4cd7de88/checkpoints). Read only the files needed. The script runs offline with standard Python 3.9+.

Run relative to this skill directory. Omit either argument to check one source alone.

```sh
python3 scripts/audit.py --data /path/to/zenodo --checkpoints /path/to/checkpoints
```

Report the numerator and denominator for each comparison, individual expert counts, and any mismatches. Each series has 100 shared candidates scored by three experts with expert-specific opponents. Do not treat 300 judgments as 300 independent candidates or interpret separate comparisons against PoGE as a direct head-to-head trial.

Compare weights by checksum without deserializing them. The DPO notebook uses zero-based epoch indices. At the pinned revision the descriptive DPO alias matches index 1 while the notebook loads index 2. Report this distinction if discussing model identity. A matching checksum confirms the published file, not which run generated a particular sample.
