# Four final checks on Joint LIBERO

These evaluations reuse existing policies. The [training histories](../followup/history.csv) and [full minimum-loss tests](../followup/pairs.csv) stay separate from the additional results. Each simulation uses one Euler update, a horizon of eight and six actions per observation.

## Test success by checkpoint rule

All four checks are complete. Each row averages nine backbone and seed pairs. Each policy is tested on 2,000 official starts across 40 familiar LIBERO tasks. Across the three rules, 34 distinct checkpoints account for 68,000 test episodes. Some checkpoints appear in multiple rows, so the comparisons are correlated.

| Selection rule | Dense AE | REI-VLA + FFN | REI minus Dense (pp) | 95% task interval (pp) | REI wins |
|---|---:|---:|---:|---:|---:|
| Minimum validation FM over each run | 67.14% | 61.51% | −5.64 | [−8.82, −2.58] | 2/9 |
| Same 114,819 updates | 60.62% | 65.77% | +5.14 | [+1.65, +8.68] | 8/9 |
| Highest validation SR through 114,819 updates | 60.40% | 65.11% | +4.71 | [+1.52, +8.08] | 8/9 |

Dense AE reached its minimum validation loss later in all nine pairs. The selected checkpoints averaged 143,524 updates for Dense AE and 100,467 for REI-VLA. At equal exposure both policies saw 918,552 examples. The ranking depends on checkpoint selection and exposure. Both four-epoch analyses were retrospective. The [summary](selection_summary.csv) uses the same paired task bootstrap for each rule. Differences are computed before rounding.

### PaliGemma seed 607

REI-VLA stopped at update 172,228 when four consecutive paired checks showed decreasing training FM and increasing validation FM relative to update 100,467. Train FM fell from 0.33049 to 0.21468, validation FM rose from 0.42517 to 0.49565 and validation SR rose from 62.50% to 80.00%.

The minimum-loss checkpoint at 100,467 succeeded on 1,171 of 2,000 starts (58.55%). It scored 406/500 Spatial, 338/500 Object, 338/500 Goal and 89/500 Long. Spatial and Object ran on one RTX 4090, Goal on a second RTX 4090 and Long on an RTX 5090. The evaluator verified the same checkpoint checksum, one Euler update, and the expected start and seed for each episode. Dense AE scored 57.35% at its own minimum. At equal exposure REI-VLA scored 64.75% and Dense AE scored 57.35%.

## Selection

1. **Minimum validation FM.** Keep the weights with the lowest validation FM over all recorded checks. A rise in FM and a change in simulator success are separate observations.
2. **Highest validation success within four epochs.** Compare all 18 policies. Within each training run, choose the highest success rate on the same 80 validation starts across the first eight checks through 114,819 updates. Break ties in favor of the earliest step. Evaluate the selected weights on the same 2,000 official starts in four suites, 50 per task. The [selection table](best_val_sr.csv) records the inputs to this decision. The [pair table](val_sr_pairs.csv) includes complete pairs only. Use the existing test whenever the checkpoint matches. This is a retrospective alternative selection rule.

### Test success after selection by validation SR

All nine pairs have finished. The 18 policies used 15 existing evaluations and three additional tests. Each row for a backbone averages three seeds. Values in the last column count pairs with higher REI-VLA success.

| Backbone | Dense AE | REI-VLA + FFN | Difference (pp) | REI wins |
|---|---:|---:|---:|---:|
| SmolVLM2 | 64.33% | 62.23% | −2.10 | 2/3 |
| Qwen3-VL | 61.90% | 67.22% | +5.32 | 3/3 |
| PaliGemma | 54.97% | 65.88% | +10.92 | 3/3 |
| All | 60.40% | 65.11% | +4.71 | 8/9 |

The [paired task bootstrap](val_sr_summary.csv) gives a 95% interval of +1.52 to +8.08 pp. The 50,000 draws resample ten tasks per suite and keep all starts and policies together. This interval conditions on the fitted policies. Seed 401 used zero LoRA dropout. For seeds 503 and 607 alone, the difference was +2.91 pp (−0.80 to +6.75). Different learning rate schedules and parameter counts limit attribution to the architecture.

## Scene changes

This separate diagnostic uses seed 503, unmerged policies at step 114,819. Each of the three backbones uses the same scene manifest for Dense AE and REI-VLA. Ten fresh starts for each of the ten LIBERO-Object tasks give 100 sets. Each set includes four conditions.

| Condition | Change from the reference scene |
|---|---|
| control | Fresh simulator reset |
| target_shift | Move only the requested object 5 cm along one horizontal axis |
| distractor_shift | Move only a different product 5 cm |
| change_goal | Keep the image, request the other product and change the simulator goal to that product |

For each task the five other products are used twice each. Reject overlapping starts and unstable placements before scoring. The reset generator checks initial object poses against official and validation starts, then checks contact and displacement after settling. The same noise seed is used across the four conditions and both models. Check that the first image is identical for control and change_goal, and differs for the shifted scenes. The first grasp is the first simulator step with both finger pads touching the same product. No grasp and simultaneous grasps of multiple products count as incorrect. The task outcome uses the LIBERO basket predicate. Changing the requested product can also change the difficulty of the grasp. These measurements cover familiar objects in altered arrangements.

### Paired results

All 2,400 episodes were verified. Each condition covers the same 100 scene sets for six policies. Each architecture's column is the mean across three backbones at seed 503. First grasp means the requested object was the first product held by both finger pads, as a percentage of all episodes. The [per-backbone table](scenes.csv) also reports changes from the control and episodes with no grasp.

| Condition | Dense SR | REI SR | Dense first grasp | REI first grasp |
|---|---:|---:|---:|---:|
| Unchanged fresh scene | 71.67% | 87.67% | 75.67% | 87.67% |
| Target moved 5 cm | 4.67% | 15.67% | 8.33% | 23.67% |
| Distractor moved 5 cm | 69.00% | 84.00% | 72.33% | 83.67% |
| Different requested product | 6.33% | 14.00% | 7.67% | 15.33% |

Relative to their own controls, Dense AE lost 67 points and REI-VLA lost 72 points after the target moved. Moving the distractor cost 2.67 and 3.67 points respectively. Both methods were sensitive to changes in target position. On changed requests the correct first grasp was infrequent for both methods. This test alone cannot separate visual localization, language grounding and motor errors.

## Isolated inference

For each backbone run Dense AE, original REI-VLA, merged and reverse in fresh processes on the same GPU. Use seed 503 and step 114,819. Wait for an empty GPU, then sample the active process list every 0.5 seconds and check the profiler's own observations. Discard contended attempts. After four warmup calls, use 30 synchronized calls at batch size one. Report the full action median, nearest-rank p95, prefill, cached decoding and peak allocated memory. The full measurement starts with prepared model inputs. Cached timings assume the observation has stayed fixed. Results from the earlier shared GPU runs remain in [followup](../followup/inference.csv).

All twelve profiles ran on the same RTX 5090. The monitor recorded no competing GPU process in any accepted run. Full latency includes prefill and one Euler update. The split timings come from a separate pass using the same noise. All times below are milliseconds. Memory is peak allocated GPU memory during action prediction, in GiB.

| Backbone | Policy | Full median | Full p95 | Prefill | Cached | Peak GiB | Next text token |
|---|---|---:|---:|---:|---:|---:|---:|
| SmolVLM2 | Dense AE | 78.12 | 80.87 | 41.06 | 34.30 | 1.05 | 24.80 |
| SmolVLM2 | REI-VLA | 132.75 | 136.76 | 70.19 | 59.96 | 1.05 | 25.62 |
| SmolVLM2 | Merged | 104.08 | 113.30 | 59.89 | 42.94 | 1.54 | 25.41 |
| SmolVLM2 | Reverse | 73.60 | 80.81 | 40.64 | 30.01 | 1.05 | 51.61 |
| Qwen3-VL | Dense AE | 94.41 | 98.01 | 58.89 | 33.51 | 4.13 | 29.60 |
| Qwen3-VL | REI-VLA | 143.11 | 147.70 | 83.35 | 58.40 | 4.12 | 29.70 |
| Qwen3-VL | Merged | 89.95 | 95.91 | 56.10 | 32.16 | 6.44 | 28.66 |
| Qwen3-VL | Reverse | 91.82 | 97.39 | 57.15 | 32.69 | 4.12 | 51.59 |
| PaliGemma | Dense AE | 56.68 | 61.41 | 34.22 | 21.15 | 5.58 | 18.00 |
| PaliGemma | REI-VLA | 83.54 | 89.16 | 48.13 | 34.63 | 5.64 | 17.05 |
| PaliGemma | Merged | 49.60 | 55.52 | 31.07 | 17.82 | 9.07 | 17.30 |
| PaliGemma | Reverse | 50.38 | 54.67 | 31.56 | 18.06 | 5.63 | 31.76 |

Reverse used similar action memory to Dense AE and took longer to generate text tokens. The one-time merge peaked at 1.57, 6.56 and 9.33 GiB respectively for both merged configurations. See [all timings and memory peaks](isolated.csv). Each mode ran in one process on ten observations repeated three times. The timings describe these runs only. The large gap between the two SmolVLM2 merged modes warrants caution.

Merged and Reverse produced identical action tensors on the measured inputs. Compared with unmerged REI-VLA, the largest absolute differences in predicted action coordinates were 0.06641, 0.04102 and 0.03125 respectively. Within each mode, cached and full predictions matched with fixed noise. These checks do not establish equal success rates in closed-loop simulation.

## Reproduce

From the repository root, run `bash reproduction/run.sh final_checks` to validate the saved labels and regenerate tables. Missing evaluations are omitted from comparisons. Checkpoint replay requires the exact local weights and the simulator setup in [reproduction](../../../reproduction/README.md).

```bash
bash reproduction/run.sh evaluate "$TRIAL" --split test --step "$STEP" --published "$WEIGHTS"
bash reproduction/run.sh scene_pairs "$MANIFEST"
bash reproduction/run.sh scene_rollout "$BACKBONE" "$MODE" "$MANIFEST" "$MANIFEST_SHA256"
bash reproduction/run.sh isolated "$BACKBONE"
```

For scene tests choose dense or original. Supply the published reset manifest for matching starts. A new manifest can be generated with scene_pairs by supplying an unused path. Scene generation is separate from the training and selection inputs.
