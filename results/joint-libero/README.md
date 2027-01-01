# Joint LIBERO results

For all nine completed pairs see the [full training histories](followup/README.md), [final checks](final/README.md) and [four checkpoint rules and training log](publication/README.md). The tables below preserve the earlier export.

This is a fixed export through 2026-12-31 08:27 UTC. It covers the 21 runs with complete tests available at export. A run can contribute two tested checkpoints. There are 27 tests and 54,000 simulator outcomes. The same 2,000 starts recur across tests.

From the repository root, `bash reproduction/run.sh verify` recomputes the numbers with the Python standard library. See [training and replay](../../reproduction/README.md) for all 24 configurations, including three without a completed test in this export.

[**Matched training curves and overfitting**](paired.md) · [All 204 checkpoints for the seven complete pairs](paired-history.csv). Run `bash reproduction/run.sh paired` to reproduce the equal-step averages, individual losses, peak validation SR, test SR and overfitting flags.

[**Euler integration and validation error**](euler.md) compares one and ten steps in the simulator for the same 14 minimum-loss checkpoints. It also measures action error at one, two, four and ten steps on held-out demonstrations. Run `bash reproduction/run.sh euler` to reproduce the tables.

## Primary comparison

Each run contributes the checkpoint with the lowest validation flow matching MSE. Each test covers 40 tasks and 50 initial states per task. The difference is ReiVLA + FFN minus Dense AE. A win means exactly one policy succeeded on that initial state. The remaining paired outcomes are ties.

| Backbone | Seed | Dense AE | ReiVLA + FFN | Delta (pp) | Rei wins | Dense wins |
|---|---:|---:|---:|---:|---:|---:|
| PaliGemma | 401 | 65.95% | 60.55% | -5.40 | 286 | 394 |
| PaliGemma | 503 | 67.90% | 61.30% | -6.60 | 241 | 373 |
| PaliGemma | 607 | 57.35% | — | — | — | — |
| Qwen3-VL | 401 | 75.65% | 62.95% | -12.70 | 166 | 420 |
| Qwen3-VL | 503 | 67.25% | 61.25% | -6.00 | 261 | 381 |
| SmolVLM2 | 401 | 70.65% | 69.15% | -1.50 | 245 | 275 |
| SmolVLM2 | 503 | 74.10% | 63.55% | -10.55 | 186 | 397 |
| SmolVLM2 | 607 | 67.85% | 54.00% | -13.85 | 203 | 480 |

The seven paired comparisons favor Dense AE on test SR. Seed 401 used no LoRA dropout. Seeds 503 and 607 used 5% dropout in ReiVLA. Peak learning rates, warmup fractions, parameter counts and stopping times differ between policies. These comparisons describe the trained systems. They cannot isolate the architecture effect. The blank result marks an incomplete pair at export.

## Evidence and units

* [Tests](tests.csv) contains selections, training and validation FM, training validation SR, test SR, suite scores, counts, optimizer settings and the SHA-256 of each tested adapter file. All SR and suite columns in this folder use **percent**. Dropout is a fraction. The [older 401 table](../libero-401/tests.csv) uses fractions for SR.
* [Curves](curves.csv) contains 343 validation checkpoints for the 21 runs. One step is one optimizer update on eight examples. The online training loss covers the preceding interval. Fixed train and validation FM use the paired probe. Each validation suite has 20 starts. The stored SHA-256 comes from the original rollout records.
* [Paired loss measurements](loss-pairs.csv.gz) contains 68,600 matched train/validation demonstration pairs, 200 at each checkpoint. The two columns average four phases and four shared noise and time draws per phase. [Validation outcomes](validation-episodes.csv.gz) contains 27,440 single-step Euler episodes. Both files are gzip-compressed CSV.
* [Validation starts](validation-starts.csv) and [official test starts](test-starts.csv) identify each state by suite, task and index. The seed in these files controls action noise. The hash uses the simulator state as little-endian float64 bytes. The training seed is recorded separately in the trial configuration.
* [Seed 401 outcomes](../libero-401/episodes.csv) covers 36,000 tests at the episode level. [Repeat outcomes](repeat-episodes.csv) adds 18,000. Join the former by backbone, policy and checkpoint step, and the latter by trial and step. Each test suite has 500 episodes. The six `later` tests are selected from checkpoints after the minimum, by the smallest distance to a 4.5% relative increase in validation FM. They are sensitivity checks, not independent seeds.
* [Merge checks](merge-validation.csv) compares 80 validation starts per snapshot. `additional` means an explicitly selected step. `original_minus_merged_pp` uses percentage points. The export contains counts for the merged runs. Only the original training validation has per-episode rows here. Signed differences range from −3.75 to +5.00 points. A repeated unmerged control is necessary to separate numerical effects from simulator variability.

Training validation and a later simulator replay can differ for identical weights. For the seed 401 later comparisons, Qwen3-VL Dense AE at step 229,637 scored 73.75% in training validation and 71.25% on replay. PaliGemma ReiVLA + FFN at step 129,171 scored 57.50% and 58.75%. The [seed 401 table](../libero-401/tests.csv) reports those replay values. This export preserves the original training measurements in `val_SR_training_pct`. The held-out test results are unchanged.
