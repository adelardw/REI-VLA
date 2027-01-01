# Four final checks on Joint LIBERO

These evaluations reuse existing policies. The [training histories](../followup/history.csv) and [full minimum-loss tests](../followup/pairs.csv) stay separate from the additional results. Each simulation uses one Euler update, a horizon of eight and six actions per observation.

## Selection

1. **Minimum validation FM.** Complete the existing PaliGemma 607 run under its original stopping rule. Keep the weights with the lowest validation FM over all recorded checks. A rise in FM and a change in simulator success are separate observations.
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

## Reproduce

From the repository root, run `bash reproduction/run.sh final_checks` to validate the saved labels and regenerate tables. Missing evaluations are omitted from comparisons. Checkpoint replay requires the exact local weights and the simulator setup in [reproduction](../../../reproduction/README.md).

```bash
bash reproduction/run.sh evaluate "$TRIAL" --split test --step "$STEP" --published "$WEIGHTS"
bash reproduction/run.sh scene_pairs "$MANIFEST"
bash reproduction/run.sh scene_rollout "$BACKBONE" "$MODE" "$MANIFEST" "$MANIFEST_SHA256"
bash reproduction/run.sh isolated "$BACKBONE"
```

For scene tests choose dense or original. Supply the published reset manifest for matching starts. A new manifest can be generated with scene_pairs by supplying an unused path. Scene generation is separate from the training and selection inputs.
