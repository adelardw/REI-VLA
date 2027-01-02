# Joint LIBERO training curves for seven matched pairs

The source is the [fixed results export](README.md) at 2026-12-31 08:27 UTC. Each pair matches Dense AE to ReiVLA + FFN on the same backbone and training seed. Both policies must have a complete 2,000-episode test at their own minimum validation FM. The matched seeds are 401 and 503 for all three backbones, plus 607 for SmolVLM2. Each pair has weight 1/7. This gives SmolVLM2 three votes. Seed 401 used no LoRA dropout. Seeds 503 and 607 used 5%. The final analysis covers [all nine pairs](publication/README.md).

**Trace any number** in the [204 checkpoint records](paired-history.csv). Each record links to [curves.csv](curves.csv) via the one-based `curves_line` including the header, trial ID, step and adapter SHA-256. Match [validation episodes](validation-episodes.csv.gz) by trial and step. [Tests](tests.csv) supply test SR only where the matching checkpoint was evaluated. Empty entries represent missing evaluations.

From the repository root, run `bash reproduction/run.sh verify` for the raw outcomes and paired loss checks. Run `bash reproduction/run.sh paired` with NumPy 1.26.4 to print the tables below. Append `--csv` to refresh the annotated history. [Analysis code](../../reproduction/paired.py) · [Stopping rule](../../reproduction/convergence.py)

## Reading the comparison

The [Euler comparison](euler.md) holds each checkpoint fixed and varies the number of integration steps per predicted chunk. The steps in the tables below count optimizer updates.

- Each step uses eight observations. The same 80 simulation starts are used at every validation for every policy. A row aggregates 7 × 80 outcomes. For example, 172,228 updates give 1,377,824 observations, approximately six passes over 229,637 examples. Dense AE had 395 successes, ReiVLA had 422. The denominator of 560 includes repeated starts. Equal steps control sample exposure. The optimizer schedules, parameter counts and runtime still differ.
- The 12 shared steps include measurements after the observed minimum. The last shared step at or before **every** run's minimum is 86,114. At that step, the difference is 21 successes out of 560 in favor of ReiVLA. On the primary held-out tests selected separately at the minima, Dense AE had 9,787/14,000 and ReiVLA 8,655/14,000. These compare different checkpoints on a different set of starts.
- Train and validation FM are velocity MSE on 200 matched demonstration pairs with fixed inputs, four phases and four shared noise and time draws per phase. Online train FM averages the preceding optimizer interval. The paired CSV keeps all three series and the validation minus training gap.
- **Rise** is computed per run as 100 × (current validation FM / that run's minimum − 1) before taking the mean or median. It is blank before that minimum. The separate `min_so_far` and `rise_from_min_so_far_pct` fields use only observations available at that check. The minimum, peak validation SR and last check are selected separately for each run. Ties use the earliest step. The peak uses the same validation starts for selection and scoring, so it is optimistic.
- **Past min** counts runs strictly past their observed minimum. **Flagged** counts runs where the current stopping rule first indicated overfitting at or before that step. The rule compares the latest four checks against the best validation FM preceding them. It requires the paired 95% intervals to show decreasing train FM and increasing validation FM in all four checks. The intervals use 1,000 resamples of the five demonstration pairs within each task. This is a training diagnostic. It does not measure uncertainty across independent training runs. The flag is retrospective for seed 401 because that series used a different review schedule.
- An empty mean test SR with a count shows how many checkpoints actually have a full test. At six epochs the two tests are from different pairs. There is no matched test at that step. No peak validation SR checkpoint in this cohort had a full test. For the six additional seed 401 tests the criterion was the later validation FM nearest a 4.5% increase. Test SR improved in five out of six comparisons despite the higher loss. A rise in FM by itself does not establish a decline in rollout success.

## All shared steps

| Step | Examples | Dense successes | Rei successes | Dense Val SR | Rei Val SR | Past min D / R |
|---:|---:|---:|---:|---:|---:|---:|
| 14,353 | 114,824 | 8/560 | 39/560 | 1.43% | 6.96% | 0 / 0 |
| 28,705 | 229,640 | 18/560 | 64/560 | 3.21% | 11.43% | 0 / 0 |
| 43,057 | 344,456 | 115/560 | 187/560 | 20.54% | 33.39% | 0 / 0 |
| 57,410 | 459,280 | 214/560 | 251/560 | 38.21% | 44.82% | 0 / 0 |
| 71,762 | 574,096 | 224/560 | 259/560 | 40.00% | 46.25% | 0 / 0 |
| 86,114 | 688,912 | 316/560 | 337/560 | 56.43% | 60.18% | 0 / 0 |
| 100,467 | 803,736 | 302/560 | 324/560 | 53.93% | 57.86% | 0 / 3 |
| 114,819 | 918,552 | 356/560 | 395/560 | 63.57% | 70.54% | 0 / 3 |
| 129,171 | 1,033,368 | 346/560 | 382/560 | 61.79% | 68.21% | 0 / 7 |
| 143,524 | 1,148,192 | 370/560 | 407/560 | 66.07% | 72.68% | 1 / 7 |
| 157,876 | 1,263,008 | 389/560 | 418/560 | 69.46% | 74.64% | 4 / 7 |
| 172,228 | 1,377,824 | 395/560 | 422/560 | 70.54% | 75.36% | 6 / 7 |

## Loss at the same steps

Each column gives Dense AE / ReiVLA + FFN. Gap is validation FM minus fixed train FM.

| Step | Online train FM | Fixed train FM | Val FM | Gap | Flagged |
|---:|---:|---:|---:|---:|---:|
| 14,353 | 1.38608 / 1.35880 | 0.80191 / 0.64311 | 0.78890 / 0.64883 | -0.01301 / 0.00572 | 0 / 0 |
| 28,705 | 0.64137 / 0.55550 | 0.55892 / 0.51218 | 0.55026 / 0.52715 | -0.00866 / 0.01497 | 0 / 0 |
| 43,057 | 0.49547 / 0.47922 | 0.46782 / 0.45006 | 0.46762 / 0.46832 | -0.00021 / 0.01826 | 0 / 0 |
| 57,410 | 0.44201 / 0.43523 | 0.42792 / 0.41750 | 0.43751 / 0.44494 | 0.00959 / 0.02744 | 0 / 0 |
| 71,762 | 0.40987 / 0.40549 | 0.39895 / 0.38716 | 0.41771 / 0.43371 | 0.01876 / 0.04654 | 0 / 0 |
| 86,114 | 0.39169 / 0.38566 | 0.38044 / 0.36813 | 0.40653 / 0.42313 | 0.02610 / 0.05500 | 0 / 0 |
| 100,467 | 0.37478 / 0.36279 | 0.36798 / 0.35075 | 0.40419 / 0.42810 | 0.03622 / 0.07735 | 0 / 0 |
| 114,819 | 0.36165 / 0.34447 | 0.35167 / 0.32507 | 0.39721 / 0.42403 | 0.04553 / 0.09895 | 0 / 0 |
| 129,171 | 0.34674 / 0.32044 | 0.33820 / 0.30474 | 0.39711 / 0.43186 | 0.05891 / 0.12713 | 0 / 0 |
| 143,524 | 0.33603 / 0.30290 | 0.32691 / 0.28494 | 0.39604 / 0.44166 | 0.06913 / 0.15672 | 0 / 1 |
| 157,876 | 0.32244 / 0.27909 | 0.31503 / 0.26490 | 0.39708 / 0.45648 | 0.08205 / 0.19158 | 0 / 1 |
| 172,228 | 0.31281 / 0.26336 | 0.30347 / 0.24721 | 0.39778 / 0.47135 | 0.09431 / 0.22414 | 0 / 3 |

## Four checkpoint rules

| Checkpoint | Policy | Train FM | Val FM | Mean rise | Median rise | Flagged | Val SR | Test SR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Min Val FM | Dense AE | 0.32171 | 0.39457 | 0.00% | 0.00% | 0/7 | 67.86% | 69.91% |
| Min Val FM | ReiVLA + FFN | 0.34605 | 0.42116 | 0.00% | 0.00% | 0/7 | 66.43% | 61.82% |
| Six epochs | Dense AE | 0.30347 | 0.39778 | 0.81% | 0.68% | 0/7 | 70.54% | — (1/7) |
| Six epochs | ReiVLA + FFN | 0.24721 | 0.47135 | 11.95% | 13.27% | 3/7 | 75.36% | — (1/7) |
| Peak Val SR | Dense AE | 0.28228 | 0.41044 | 4.02% | 3.76% | 3/7 | 77.50% | — (0/7) |
| Peak Val SR | ReiVLA + FFN | 0.26529 | 0.45921 | 9.01% | 6.34% | 3/7 | 78.93% | — (0/7) |
| Last check | Dense AE | 0.27640 | 0.41314 | 4.71% | 4.53% | 7/7 | 75.71% | — (2/7) |
| Last check | ReiVLA + FFN | 0.23919 | 0.48037 | 14.05% | 17.24% | 7/7 | 76.07% | — (0/7) |

## Individual runs at six epochs

| Backbone | Seed | Policy | Minimum step | Min Val FM | Train FM at six | Val FM at six | Rise | Val SR at six | First flag |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| PaliGemma | 401 | Dense AE | 143,524 | 0.39813 | 0.29576 | 0.40812 | 2.51% | 71.25% | 215,285 |
| PaliGemma | 401 | ReiVLA + FFN | 86,114 | 0.42669 | 0.21780 | 0.50453 | 18.24% | 77.50% | 172,228 |
| PaliGemma | 503 | Dense AE | 143,524 | 0.39421 | 0.30171 | 0.39545 | 0.31% | 66.25% | 229,637 |
| PaliGemma | 503 | ReiVLA + FFN | 114,819 | 0.43799 | 0.21821 | 0.49610 | 13.27% | 75.00% | 186,581 |
| Qwen3-VL | 401 | Dense AE | 157,876 | 0.39263 | 0.29627 | 0.39633 | 0.94% | 81.25% | 229,637 |
| Qwen3-VL | 401 | ReiVLA + FFN | 86,114 | 0.40942 | 0.20874 | 0.50228 | 22.68% | 82.50% | 143,524 |
| Qwen3-VL | 503 | Dense AE | 172,228 | 0.38959 | 0.30014 | 0.38959 | 0.00% | 65.00% | 229,637 |
| Qwen3-VL | 503 | ReiVLA + FFN | 86,114 | 0.41342 | 0.21326 | 0.48468 | 17.24% | 70.00% | 172,228 |
| SmolVLM2 | 401 | Dense AE | 143,524 | 0.39792 | 0.30857 | 0.39945 | 0.38% | 67.50% | 229,637 |
| SmolVLM2 | 401 | ReiVLA + FFN | 114,819 | 0.42254 | 0.28877 | 0.44313 | 4.87% | 75.00% | 186,581 |
| SmolVLM2 | 503 | Dense AE | 157,876 | 0.39478 | 0.31324 | 0.39745 | 0.68% | 75.00% | 258,342 |
| SmolVLM2 | 503 | ReiVLA + FFN | 114,819 | 0.42275 | 0.29087 | 0.43901 | 3.85% | 70.00% | 186,581 |
| SmolVLM2 | 607 | Dense AE | 129,171 | 0.39469 | 0.30864 | 0.39807 | 0.86% | 67.50% | 229,637 |
| SmolVLM2 | 607 | ReiVLA + FFN | 114,819 | 0.41531 | 0.29285 | 0.42974 | 3.48% | 77.50% | 186,581 |

## Additional tests after the minimum, seed 401

| Backbone | Policy | Min step | Later step | Val FM rise | Test SR at min | Test SR later | Change (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| PaliGemma | Dense AE | 143,524 | 200,933 | 4.48% | 65.95% | 71.05% | +5.10 |
| PaliGemma | ReiVLA + FFN | 86,114 | 129,171 | 4.26% | 60.55% | 57.50% | -3.05 |
| Qwen3-VL | Dense AE | 157,876 | 229,637 | 4.53% | 75.65% | 77.60% | +1.95 |
| Qwen3-VL | ReiVLA + FFN | 86,114 | 129,171 | 5.44% | 62.95% | 66.45% | +3.50 |
| SmolVLM2 | Dense AE | 143,524 | 229,637 | 3.81% | 70.65% | 74.45% | +3.80 |
| SmolVLM2 | ReiVLA + FFN | 114,819 | 172,228 | 4.87% | 69.15% | 71.35% | +2.20 |
