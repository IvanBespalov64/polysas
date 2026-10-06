# GPT-2 comparison

Fresh 64 samples per checkpoint; seed 424242; temperature 1.2; identical top-p/top-k and length limits.
Scores include invalid generations as zero. DeepSeek is the training judge; Qwen is the independent model audit.
Original GPT-2 means the PoGE pretrained polymer prior (directory poge/data/sft), not a randomly initialized network.
One generation seed; this pilot does not establish statistical significance or laboratory synthesizability.

| Model | Valid % | Unique among valid % | IntDiv | DeepSeek weighted | Qwen weighted | Qwen strict % |
|---|---:|---:|---:|---:|---:|---:|
| original_gpt2 | 87.5 | 100.0 | 0.873 | 0.496 | 0.230 | 32.8 |
| old_grpo_good325 | 93.8 | 36.7 | 0.203 | 0.783 | 0.303 | 32.8 |
| old_grpo_kl28_v2 | 89.1 | 98.2 | 0.869 | 0.555 | 0.297 | 35.9 |
| old_sft_good325 | 89.1 | 100.0 | 0.817 | 0.550 | 0.328 | 42.2 |
| old_dpo_good325 | 56.2 | 100.0 | 0.601 | 0.337 | 0.222 | 28.1 |
| new_grpo_weighted | 90.6 | 98.3 | 0.879 | 0.607 | 0.302 | 37.5 |
