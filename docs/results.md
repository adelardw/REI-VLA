# REI-VLA and Action Expert on Joint LIBERO

[Four test results](../README.md#joint-libero-results) · [Per-run records](../results/joint-libero/followup/history.csv) · [Reproduction](../README.md#reproduction)

We compared a shared decoder with LoRA on attention and FFN against a frozen VLM with a separate dense action expert. Each of three backbones contributed three paired runs. Both policies used a single camera, the same training demonstrations and the same continuous flow matching objective. They predicted eight actions in one Euler step and executed up to six before observing again.

## Why the ranking changed

Selecting each run’s minimum validation flow matching loss (FM) favored Action Expert by 5.64 percentage points. Taking both policies at the end of four epochs favored REI-VLA by 5.14 points. The difference between those two gaps is **10.78 points**. The gap moved toward REI-VLA in every pair and the winner changed in six of nine pairs. The [paired 95% task interval](../results/joint-libero/publication/paired_contrasts.csv) for the change is +7.78 to +14.04 points.

Two comparisons separate the effects of the selection window and the selection rule in these runs.

1. **Keep the loss rule and shorten the window.** Limiting the search to four epochs changes eight AE checkpoints and no REI-VLA checkpoints. AE falls from 67.14% to 60.62%. REI-VLA stays at 61.51%. The gap is +0.88 points with an interval of −2.67 to +4.39. Either policy could lead under this rule.
2. **Keep the four-epoch window and take the last checkpoint.** This changes five REI-VLA checkpoints and no AE checkpoints. REI-VLA rises to 65.77%. Selecting the highest validation success rate (SR) in the same window instead gives a gap of +4.71 points. Its difference from taking the last checkpoint is −0.43 points with an interval of −2.27 to +1.39.

Only the full-run FM rule was primary. The three alternatives reuse the same runs and test starts. The 34 distinct checkpoints account for 68,000 test episodes on 2,000 starts across 40 familiar tasks. Intervals resample ten tasks per suite with replacement and preserve the pairing across seeds and methods. They describe task variation conditional on the trained policies. They do not account for a new training seed or the retrospective choice of comparisons.

[Checkpoint identities](../results/joint-libero/publication/checkpoint_audit.csv) · [Validation SR choices](../results/joint-libero/final/best_val_sr.csv) · [Results by suite](../results/joint-libero/publication/suite_effects.csv)

## Loss and closed-loop success

Each cell averages nine runs at the same update. Train and validation FM use fixed demonstration probes. Validation SR uses 80 simulator starts per policy and checkpoint. The final row is the last check shared by all 18 runs.

| Updates | AE train FM | REI train FM | AE val FM | REI val FM | AE val SR | REI val SR |
|---:|---:|---:|---:|---:|---:|---:|
| 86,114 | 0.38092 | 0.36579 | 0.40641 | 0.42160 | 53.47% | 60.97% |
| 114,819 | 0.34989 | 0.32060 | 0.39616 | 0.42239 | 62.78% | 69.86% |
| 172,228 | 0.30157 | 0.24042 | 0.39814 | 0.47450 | 70.28% | 76.25% |

From four to six epochs REI-VLA’s training loss fell while its validation loss increased by 12.3%. Its validation SR rose by 6.39 points over the same period. AE’s validation loss rose by 0.5% and validation SR rose by 7.50 points. These are aggregate trends. We have no complete paired test at six epochs.

At four epochs AE had lower validation FM in all nine pairs, yet higher test SR in only one. At the individual minima AE won all nine pairs on the Long suite, averaging 35.36% versus 24.58%. These observations address different choices a practitioner can make.

[All shared checks](../results/joint-libero/publication/common_history.csv) · [Fixed-step audit](../results/joint-libero/publication/fixed_pair_audit.csv) · [Stopping rule](../reproduction/README.md#checkpoints-and-stopping)

## What the comparison controls

The fixed step equalizes exposure at 918,552 examples. Peak learning rates were 2.5 × 10⁻⁵ for AE and 7 × 10⁻⁵ for REI-VLA. Warmup lasted 45,927 and 34,446 updates respectively. [Trainable parameter counts](../README.md#rei-vla-and-action-expert) differ across backbones. The two policies also condition on time differently. The comparison measures these two training recipes together with their architectures.

Seed 401 used zero LoRA dropout and a recorded stopping schedule. Seeds 503 and 607 used 5% dropout. [Excluding seed 401](../results/joint-libero/publication/selection_sensitivity.csv) gives −5.19 points at the full minimum, +1.16 at the capped minimum and +4.89 at the fixed step. For [selection by validation SR](../results/joint-libero/final/val_sr_summary.csv) the gap falls to +2.91 points with an interval of −0.80 to +6.75.

## Limits on deployment claims

- **Changed scenes.** On [LIBERO-Object](../results/joint-libero/final/README.md#scene-changes), moving the target 5 cm reduced success from 71.67% to 4.67% for AE and from 87.67% to 15.67% for REI-VLA. Changing the requested product and goal while keeping the image fixed gave 6.33% and 14.00%. This test uses seed 503, three backbones and 100 scene sets per backbone. It cannot isolate language, localization and control errors.
- **Speed and quality.** The [unmerged policy](../README.md#action-latency) was slower than AE on all three backbones. Merging made action calls faster than AE on all three. The full test used unmerged weights. BF16 merging changed 14 of 240 validation outcomes. The [text check](../results/joint-libero/publication/isolated_text.csv) measures exact sequence agreement on 60 prompts. It leaves language understanding untested.
- **Replay.** The released logs support recomputing the tables. The [checkpoint index](../results/joint-libero/publication/adapters.csv) records digests. Replaying a checkpoint also requires its adapter weights, which are stored separately.
