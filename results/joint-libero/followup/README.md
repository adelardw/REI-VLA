# Joint LIBERO follow-up

See the [final checks](../final/README.md) for all checkpoint selection rules, paired scene changes and isolated inference on the RTX 5090.

The two comparisons use the same trained policies. Each complete pair uses the same 2,000 official starts across 40 familiar tasks. Each call predicts eight actions with one Euler update and executes six. A test reused in both tables counts once in the underlying records.

Each difference is REI-VLA + FFN minus Dense AE in percentage points. The two win counts are successes exclusive to that policy on paired starts. Dashes mark results that have not completed verification.

The [test table](tests.csv) contains 31 distinct checkpoints and 62,000 test episodes. Spatial, Object, Goal and Long (libero-10) each contribute 500 starts per checkpoint. Suite scores are percentages. The at_equal_step column identifies all checkpoints at 114,819 updates, including those also selected by minimum loss.

## Minimum validation flow matching loss

Each policy uses its own lowest recorded validation FM. The selection excludes test SR.

| Backbone | Seed | Dense step | REI step | Dense SR (%) | REI SR (%) | Difference (pp) | REI only | Dense only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolVLM2 | 401 | 143524 | 114819 | 70.65 | 69.15 | -1.50 | 245 | 275 |
| SmolVLM2 | 503 | 157876 | 114819 | 74.10 | 63.55 | -10.55 | 186 | 397 |
| SmolVLM2 | 607 | 129171 | 114819 | 67.85 | 54.00 | -13.85 | 203 | 480 |
| Qwen3-VL | 401 | 157876 | 86114 | 75.65 | 62.95 | -12.70 | 166 | 420 |
| Qwen3-VL | 503 | 172228 | 86114 | 67.25 | 61.25 | -6.00 | 261 | 381 |
| Qwen3-VL | 607 | 129171 | 86114 | 57.60 | 62.25 | 4.65 | 400 | 307 |
| PaliGemma | 401 | 143524 | 86114 | 65.95 | 60.55 | -5.40 | 286 | 394 |
| PaliGemma | 503 | 143524 | 114819 | 67.90 | 61.30 | -6.60 | 241 | 373 |
| PaliGemma | 607 | 114819 | 100467 | 57.35 | 58.55 | 1.20 | 314 | 290 |

- SmolVLM2 averaged 70.87% for Dense AE and 62.23% for REI-VLA over three seeds.
- Qwen3-VL averaged 66.83% for Dense AE and 62.15% for REI-VLA over three seeds.
- PaliGemma averaged 63.73% for Dense AE and 60.13% for REI-VLA over three seeds.

The nine pairs average 67.14% for Dense AE and 61.51% for REI-VLA. Each backbone and training seed receives equal weight.

## Equal exposure at 114,819 updates

Both policies saw 918,552 examples. This comparison was added after the initial minimum-loss results. A checkpoint may already be past its validation minimum.

| Backbone | Seed | Dense step | REI step | Dense SR (%) | REI SR (%) | Difference (pp) | REI only | Dense only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolVLM2 | 401 | 114819 | 114819 | 66.85 | 69.15 | 2.30 | 268 | 222 |
| SmolVLM2 | 503 | 114819 | 114819 | 63.45 | 63.55 | 0.10 | 277 | 275 |
| SmolVLM2 | 607 | 114819 | 114819 | 62.70 | 54.00 | -8.70 | 194 | 368 |
| Qwen3-VL | 401 | 114819 | 114819 | 65.55 | 69.95 | 4.40 | 323 | 235 |
| Qwen3-VL | 503 | 114819 | 114819 | 53.50 | 69.45 | 15.95 | 530 | 211 |
| Qwen3-VL | 607 | 114819 | 114819 | 60.65 | 70.25 | 9.60 | 362 | 170 |
| PaliGemma | 401 | 114819 | 114819 | 59.25 | 69.50 | 10.25 | 424 | 219 |
| PaliGemma | 503 | 114819 | 114819 | 56.30 | 61.30 | 5.00 | 355 | 255 |
| PaliGemma | 607 | 114819 | 114819 | 57.35 | 64.75 | 7.40 | 383 | 235 |

- SmolVLM2 averaged 64.33% for Dense AE and 62.23% for REI-VLA over three seeds.
- Qwen3-VL averaged 59.90% for Dense AE and 69.88% for REI-VLA over three seeds.
- PaliGemma averaged 57.63% for Dense AE and 65.18% for REI-VLA over three seeds.

The nine pairs average 60.62% for Dense AE and 65.77% for REI-VLA. Each backbone and training seed receives equal weight.

## Learning curves and stopping

Loss uses 200 fixed demonstration pairs. Each pair contributes four phases and four noise draws per phase. The last column shows the earliest validation step that meets the current stopping rule when replayed offline. Increases relative to a minimum alone do not trigger it.

| Backbone | Seed | Policy | Min step | Last step | Train FM at min → last | Val FM at min → last | Val SR at min → last | First flag |
|---|---:|---|---:|---:|---:|---:|---:|---|
| PaliGemma | 401 | Dense AE | 143524 | 229637 | 0.32211 → 0.26582 | 0.39813 → 0.42586 | 66.25% → 75.00% | overfitting 215285 |
| PaliGemma | 401 | REI-VLA + FFN | 86114 | 172228 | 0.36383 → 0.21780 | 0.42669 → 0.50453 | 65.00% → 77.50% | overfitting 172228 |
| PaliGemma | 503 | Dense AE | 143524 | 229637 | 0.32488 → 0.27551 | 0.39421 → 0.41349 | 67.50% → 71.25% | overfitting 229637 |
| PaliGemma | 503 | REI-VLA + FFN | 114819 | 186581 | 0.30892 → 0.20270 | 0.43799 → 0.52179 | 66.25% → 80.00% | overfitting 186581 |
| PaliGemma | 607 | Dense AE | 114819 | 215285 | 0.34191 → 0.26443 | 0.39462 → 0.42381 | 58.75% → 67.50% | overfitting 215285 |
| PaliGemma | 607 | REI-VLA + FFN | 100467 | 172228 | 0.33049 → 0.21468 | 0.42517 → 0.49565 | 62.50% → 80.00% | overfitting 172228 |
| Qwen3-VL | 401 | Dense AE | 157876 | 229637 | 0.30839 → 0.27083 | 0.39263 → 0.41044 | 73.75% → 73.75% | overfitting 229637 |
| Qwen3-VL | 401 | REI-VLA + FFN | 86114 | 172228 | 0.35844 → 0.20874 | 0.40942 → 0.50228 | 65.00% → 82.50% | overfitting 143524 |
| Qwen3-VL | 503 | Dense AE | 172228 | 229637 | 0.30014 → 0.27342 | 0.38959 → 0.40906 | 65.00% → 77.50% | overfitting 229637 |
| Qwen3-VL | 503 | REI-VLA + FFN | 86114 | 172228 | 0.35395 → 0.21326 | 0.41342 → 0.48468 | 65.00% → 70.00% | overfitting 172228 |
| Qwen3-VL | 607 | Dense AE | 129171 | 229637 | 0.33450 → 0.27293 | 0.38941 → 0.40379 | 62.50% → 72.50% | overfitting 229637 |
| Qwen3-VL | 607 | REI-VLA + FFN | 86114 | 172228 | 0.35643 → 0.21861 | 0.40455 → 0.47534 | 66.25% → 78.75% | overfitting 172228 |
| SmolVLM2 | 401 | Dense AE | 143524 | 229637 | 0.33093 → 0.28493 | 0.39792 → 0.41308 | 66.25% → 75.00% | overfitting 229637 |
| SmolVLM2 | 401 | REI-VLA + FFN | 114819 | 215285 | 0.34748 → 0.26894 | 0.42254 → 0.46305 | 68.75% → 73.75% | overfitting 186581 |
| SmolVLM2 | 503 | Dense AE | 157876 | 258342 | 0.32156 → 0.27998 | 0.39478 → 0.41182 | 72.50% → 80.00% | overfitting 258342 |
| SmolVLM2 | 503 | REI-VLA + FFN | 114819 | 186581 | 0.34549 → 0.28147 | 0.42275 → 0.44909 | 71.25% → 71.25% | overfitting 186581 |
| SmolVLM2 | 607 | Dense AE | 129171 | 229637 | 0.34394 → 0.28433 | 0.39469 → 0.40825 | 63.75% → 77.50% | overfitting 229637 |
| SmolVLM2 | 607 | REI-VLA + FFN | 114819 | 186581 | 0.34426 → 0.28143 | 0.41531 → 0.43718 | 63.75% → 77.50% | overfitting 186581 |

## Training and selection

The [history](history.csv) records online and fixed train FM, validation FM, validation SR, the minimum, peak SR and the stopping decision at each check. The [pair table](pairs.csv) lists individual losses and the first flag under the current rule. A flag can precede the historical training stop. See the [stopping function](../../../reproduction/convergence.py) for the four consecutive paired intervals and 1% plateau criterion.

Seed 401 used no LoRA dropout. Seeds 503 and 607 used 5%. Dense AE and REI-VLA used different learning rates, warmup schedules and parameter counts. Results compare complete training recipes. Repeated starts across seeds are dependent, and these scores do not measure transfer to unseen tasks.

## Public inference API

Measurements use seed 503 at 114,819 updates. Each mode runs in a fresh process. Times are synchronized medians for batch size one. Thirty action calls reuse ten held-out scenes with matched noise. Prefill and cached decoding were timed separately. Cached decoding assumes the observation is unchanged. The text test compares exact greedy token sequences on 20 prompts with the first unmerged run.

Peak memory is the per-process PyTorch CUDA allocation, including model parameters. Setup and merge peaks are separate from steady inference. Other processes shared the GPUs, so timings reflect contention. Compare modes within a backbone. See [measurements](inference.csv) for hardware, process counts and action differences.

| Backbone | Mode | Full action (ms) | Prefill (ms) | Cached (ms) | First text token (ms) | Action peak (GiB) | Merge peak (GiB) | Same text / 20 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SmolVLM2 | original | 127.05 | 90.32 | 54.70 | 53.85 | 1.029 | — | 20 |
| SmolVLM2 | repeat | 126.92 | 90.10 | 54.54 | 45.28 | 1.029 | — | 20 |
| SmolVLM2 | dense | 93.75 | 56.63 | 32.36 | 58.68 | 1.026 | — | 20 |
| SmolVLM2 | merged | 90.36 | 50.44 | 28.99 | 66.11 | 1.516 | 1.544 | 20 |
| SmolVLM2 | reverse | 77.32 | 54.97 | 27.99 | 90.16 | 1.029 | 1.544 | 15 |
| Qwen3-VL | original | 208.97 | 145.72 | 61.73 | 120.95 | 4.118 | — | 20 |
| Qwen3-VL | repeat | 200.98 | 149.57 | 58.96 | 113.17 | 4.118 | — | 20 |
| Qwen3-VL | dense | 150.32 | 112.82 | 34.90 | 107.80 | 4.132 | — | 20 |
| Qwen3-VL | merged | 156.62 | 99.58 | 34.09 | 121.50 | 6.436 | 6.565 | 20 |
| Qwen3-VL | reverse | 144.20 | 104.57 | 35.51 | 134.77 | 4.119 | 6.565 | 19 |
| PaliGemma | original | 81.07 | 48.15 | 33.94 | 39.15 | 5.614 | — | 20 |
| PaliGemma | repeat | 80.62 | 48.13 | 33.80 | 39.98 | 5.614 | — | 20 |
| PaliGemma | dense | 52.46 | 36.28 | 19.53 | 41.07 | 5.561 | — | 20 |
| PaliGemma | merged | 50.20 | 38.72 | 18.01 | 40.14 | 9.051 | 9.302 | 20 |
| PaliGemma | reverse | 50.86 | 37.95 | 18.22 | 54.15 | 5.606 | 9.302 | 18 |

On SmolVLM2, 30/30 normalized action sequences matched the ordinary merge exactly. The reverse text correction matched the unmerged output on 15/20 prompts. These comparisons measure agreement.

On Qwen3-VL, 30/30 normalized action sequences matched the ordinary merge exactly. The reverse text correction matched the unmerged output on 19/20 prompts. These comparisons measure agreement.

On PaliGemma, 30/30 normalized action sequences matched the ordinary merge exactly. The reverse text correction matched the unmerged output on 18/20 prompts. These comparisons measure agreement.

## Simulator repeatability

Each row replays 80 fixed validation starts. Repeat is a second unmerged run. Merged keeps the original text projections. Reverse uses the public inverse correction for text. Counts of changed outcomes refer to the first unmerged run. These checks are separate from the 2,000-episode tests.

| Backbone | Mode | Successes / 80 | SR (%) | Changed | Gained | Lost |
|---|---|---:|---:|---:|---:|---:|
| SmolVLM2 | original | 57 | 71.25 | 0 | 0 | 0 |
| SmolVLM2 | repeat | 57 | 71.25 | 0 | 0 | 0 |
| SmolVLM2 | merged | 54 | 67.50 | 3 | 0 | 3 |
| SmolVLM2 | reverse | 54 | 67.50 | 3 | 0 | 3 |
| Qwen3-VL | original | 62 | 77.50 | 0 | 0 | 0 |
| Qwen3-VL | repeat | 62 | 77.50 | 0 | 0 | 0 |
| Qwen3-VL | merged | 58 | 72.50 | 4 | 0 | 4 |
| Qwen3-VL | reverse | 58 | 72.50 | 4 | 0 | 4 |
| PaliGemma | original | 53 | 66.25 | 0 | 0 | 0 |
| PaliGemma | repeat | 53 | 66.25 | 0 | 0 | 0 |
| PaliGemma | merged | 56 | 70.00 | 7 | 5 | 2 |
| PaliGemma | reverse | 56 | 70.00 | 7 | 5 | 2 |

## Reproduce

Run `bash reproduction/run.sh verify` for the [original export](../README.md), then `bash reproduction/run.sh followup` for the additional [records](measurements.json.gz) and tables. The scripts validate the start identifiers, hashes, loss pairs, checkpoint steps and rollout settings. See the [reproduction guide](../../../reproduction/README.md) for profiling.
