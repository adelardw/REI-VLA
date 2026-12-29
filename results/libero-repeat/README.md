# Joint LIBERO repeat runs

Snapshot collected on 2026-12-29 UTC. The run ID combines backbone, variant and training seed. The backbone aliases smol, qwen and pali map to SmolVLM2, Qwen3-VL and PaliGemma. See [configs.json](configs.json) for exact revisions and schedules.

* [Training](training.csv) records sampled optimizer updates. Runs marked ffn are interrupted pre-dropout attempts and have no completed evaluation. They are separate from drop05.
* [Validation](validation.csv) contains 48 completed evaluations. Online loss is recorded separately from fixed train and validation FM probes. Each probe averages 200 demonstrations with four phases and four noise draws per phase. Historical probe fields retain the previous measurement for comparison.
* [Losses](losses.csv) contains 9,600 paired train and validation measurements. Episode indices are scoped to their suite and task.
* [Episodes](episodes.csv) contains 3,840 simulation outcomes. Its seed column is the rollout seed. Each suite column in validation.csv counts successes out of 20. Divide their sum by 80 for val_sr.
* [Selection](selection.csv) records the minimum validation FM and maximum validation SR independently for each run. The primary checkpoint is the minimum FM within that run. Compare step and SHA-256 before pairing SR with a checkpoint.
* [Seed 401 diagnostics](../libero-401/diagnosis.csv) show changes in loss by suite in the earlier series.

These are intermediate validation measurements. No test episodes enter selection. Training steps and learning rates differ between variants.
