# Archived pilot results

[Overview](../../README.md) · [Architecture](../attention.md) · [CSV summary](../../results/summary.csv) · [Data dictionary](../../results/README.md) · [Supplement](supplement.md)

This pilot used **REI-VLA** with QKV LoRA on the prefix and suffix, and **ProjectedAE**, a separate action expert with a learned K/V projection. All columns labeled AE below refer to ProjectedAE. Both policies use flow matching. See the [final comparison](../results.md) for the time-conditioned dense expert.

## Reading the numbers

A pair shares a task, initial state and Euler count across both methods. In the first sweep, LIBERO-Goal has 10 tasks × 10 starts and LangGap has 3 tasks × 34 starts per model and Euler setting. LangGap starts are disjoint from six rollout-validation starts. Exact scene independence from training demonstrations is unknown for both datasets. Tasks in this sweep are familiar.

**Δ pp** is REI-VLA minus ProjectedAE in percentage points. **Only** counts starts solved by one method alone. **ms** is the median over logged action chunks from paired episodes on Apple MPS, including preprocessing, prefix, flow sampling and output conversion. Longer episodes contribute more timings. These are historical measurements with the experiment scripts. No robot dynamics or optional text generation are timed in those chunks.

The same starts recur across Euler counts and backbones. A descriptive total does not count independent tasks or training seeds. There are no independent seed-level error bars. All completed and partial groups are shown.

## Familiar tasks

![Success at one Euler step across six comparisons](assets/success.svg)

Across these two suites at one Euler step, 141 pairs succeeded with both methods, 151 with REI-VLA alone, 79 with AE alone and 235 with neither. Removing Qwen3-VL leaves **172/404 vs 180/404**. The aggregate advantage depends on the backbone.

### LIBERO-Goal

| Model | Steps | REI-VLA | ProjectedAE | Δ pp | REI ms | AE ms | REI only | AE only |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| SmolVLM2 | 1 | 52/100 (52.0%) | 40/100 (40.0%) | +12.00 | 144.9 | 124.6 | 25 | 13 |
| SmolVLM2 | 2 | 60/100 (60.0%) | 41/100 (41.0%) | +19.00 | 177.4 | 132.5 | 23 | 4 |
| SmolVLM2 | 3 | 55/100 (55.0%) | 49/100 (49.0%) | +6.00 | 202.0 | 140.1 | 15 | 9 |
| SmolVLM2 | 8 | 48/100 (48.0%) | 40/100 (40.0%) | +8.00 | 371.9 | 178.8 | 18 | 10 |
| Qwen3-VL | 1 | 58/100 (58.0%) | 32/100 (32.0%) | +26.00 | 215.7 | 190.2 | 30 | 4 |
| Qwen3-VL | 2 | 56/100 (56.0%) | 27/100 (27.0%) | +29.00 | 249.1 | 197.2 | 35 | 6 |
| Qwen3-VL | 3 | 55/100 (55.0%) | 19/100 (19.0%) | +36.00 | 283.3 | 204.0 | 37 | 1 |
| Qwen3-VL | 8 | 42/100 (42.0%) | 17/100 (17.0%) | +25.00 | 450.8 | 238.8 | 31 | 6 |
| PaliGemma | 1 | 26/100 (26.0%) | 41/100 (41.0%) | -15.00 | 309.6 | 283.0 | 6 | 21 |
| PaliGemma | 2 | 33/100 (33.0%) | 47/100 (47.0%) | -14.00 | 335.7 | 286.9 | 5 | 19 |
| PaliGemma | 3 | 38/100 (38.0%) | 47/100 (47.0%) | -9.00 | 361.7 | 290.6 | 10 | 19 |
| PaliGemma | 8 | 27/100 (27.0%) | 39/100 (39.0%) | -12.00 | 498.5 | 311.4 | 5 | 17 |

### LangGap

| Model | Steps | REI-VLA | ProjectedAE | Δ pp | REI ms | AE ms | REI only | AE only |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| SmolVLM2 | 1 | 28/102 (27.5%) | 54/102 (52.9%) | -25.49 | 132.9 | 132.4 | 8 | 34 |
| SmolVLM2 | 2 | 41/102 (40.2%) | 57/102 (55.9%) | -15.69 | 154.3 | 140.3 | 6 | 22 |
| SmolVLM2 | 3 | 26/102 (25.5%) | 62/102 (60.8%) | -35.29 | 172.7 | 148.4 | 4 | 40 |
| SmolVLM2 | 8 | 39/102 (38.2%) | 53/102 (52.0%) | -13.73 | 263.8 | 186.8 | 9 | 23 |
| Qwen3-VL | 1 | 62/102 (60.8%) | 8/102 (7.8%) | +52.94 | 204.1 | 196.7 | 56 | 2 |
| Qwen3-VL | 2 | 63/102 (61.8%) | 30/102 (29.4%) | +32.35 | 225.1 | 203.8 | 39 | 6 |
| Qwen3-VL | 3 | 58/102 (56.9%) | 37/102 (36.3%) | +20.59 | 245.4 | 210.9 | 32 | 11 |
| Qwen3-VL | 8 | 59/102 (57.8%) | 38/102 (37.3%) | +20.59 | 347.0 | 246.0 | 32 | 11 |
| PaliGemma | 1 | 66/102 (64.7%) | 45/102 (44.1%) | +20.59 | 282.2 | 278.7 | 26 | 5 |
| PaliGemma | 2 | 61/102 (59.8%) | 48/102 (47.1%) | +12.75 | 303.3 | 283.5 | 24 | 11 |
| PaliGemma | 3 | 69/102 (67.6%) | 51/102 (50.0%) | +17.65 | 325.3 | 288.2 | 22 | 4 |
| PaliGemma | 8 | 49/102 (48.0%) | 42/102 (41.2%) | +6.86 | 442.5 | 311.4 | 20 | 13 |

## Quality and latency

![Success across four Euler settings on two suites](assets/steps.svg)

![Chunk latency across four Euler settings on two suites](assets/latency.svg)

The table pools successes across the six complete cells per setting. The final column is the median of the six relative changes in median chunk time, each computed as REI / AE − 1. This gives each backbone–suite combination equal weight for latency.

| Euler steps | REI-VLA | ProjectedAE | Δ pp | Median overhead |
|:--|--:|--:|--:|--:|
| 1 | 292/606 (48.2%) | 220/606 (36.3%) | +11.88 | +6.6% |
| 2 | 314/606 (51.8%) | 250/606 (41.3%) | +10.56 | +13.7% |
| 3 | 301/606 (49.7%) | 265/606 (43.7%) | +5.94 | +20.4% |
| 8 | 264/606 (43.6%) | 229/606 (37.8%) | +5.78 | +51.1% |

The largest observed REI-VLA total in this sweep was at two steps. Selecting a step count on these results would make this an exploratory choice. No separate tuning set was used for this comparison.

## CALVIN ABC → D

Success requires finishing all five commands. Mean length counts consecutive commands completed. The sweep stopped at **119 paired comparisons** across 20 distinct sequences. The target was 100 pairs per cell. The later held-out cohort is shown separately. No full chain was solved.

A checkpoint-selection audit found 975 of 1,600 validation windows in full training trajectories, including 131 among sampled training windows. This weakens interpretation of validation loss. The rollout results describe the already selected checkpoints.

| Cohort | Backbone | Steps | Pairs | REI / AE successes | REI length | AE length | REI ms | AE ms |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| sweep | SmolVLM2 | 1 | 20 | 0 / 0 | 0.05 | 0.0 | 144.4 | 124.0 |
| sweep | SmolVLM2 | 2 | 20 | 0 / 0 | 0.0 | 0.1 | 179.5 | 132.0 |
| sweep | SmolVLM2 | 3 | 20 | 0 / 0 | 0.05 | 0.1 | 204.3 | 139.9 |
| sweep | SmolVLM2 | 8 | 19 | 0 / 0 | 0.1053 | 0.1053 | 386.4 | 178.5 |
| sweep | Qwen3-VL | 1 | 5 | 0 / 0 | 0.0 | 0.0 | 217.6 | 190.8 |
| sweep | Qwen3-VL | 2 | 5 | 0 / 0 | 0.2 | 0.2 | 253.8 | 198.0 |
| sweep | Qwen3-VL | 3 | 5 | 0 / 0 | 0.4 | 0.0 | 292.4 | 205.0 |
| sweep | Qwen3-VL | 8 | 5 | 0 / 0 | 0.4 | 0.0 | 473.2 | 239.6 |
| sweep | PaliGemma | 1 | 5 | 0 / 0 | 0.0 | 0.0 | 314.6 | 299.3 |
| sweep | PaliGemma | 2 | 5 | 0 / 0 | 0.0 | 0.0 | 341.5 | 303.1 |
| sweep | PaliGemma | 3 | 5 | 0 / 0 | 0.4 | 0.0 | 369.6 | 306.0 |
| sweep | PaliGemma | 8 | 5 | 0 / 0 | 0.2 | 0.0 | 511.0 | 325.5 |
| transfer | PaliGemma | 1 | 25 | 0 / 0 | 0.0 | 0.0 | 315.3 | 293.3 |
| transfer | Qwen3-VL | 1 | 25 | 0 / 0 | 0.04 | 0.0 | 219.0 | 192.0 |
| transfer | SmolVLM2 | 1 | 25 | 0 / 0 | 0.0 | 0.0 | 145.8 | 125.0 |

## Transfer

A separate one-step evaluation uses different start and prompt cohorts. **Known** denotes familiar tasks with reserved prompts. **Novel** denotes LIBERO-Object transfer or changed object assignments in LangGap. The dataset column in the CSV identifies the source policy. Split counts differ because the evaluation was paused. The 750 available pairs include 75 CALVIN sequences above.

On the novel **test** cohorts both methods finished **0/150** episodes. On known test prompts the totals were **38/225** and **42/225**. The larger SmolVLM2 group changes the weighting. The familiar sweep and these transfer tests answer different questions.

### LIBERO-Goal transfer

| Split | Backbone | REI-VLA | ProjectedAE | REI ms | AE ms |
|:--|--:|--:|--:|--:|--:|
| known test | PaliGemma | 4/25 (16.0%) | 1/25 (4.0%) | 305.1 | 279.8 |
| known test | Qwen3-VL | 5/25 (20.0%) | 4/25 (16.0%) | 214.8 | 189.7 |
| known test | SmolVLM2 | 4/100 (4.0%) | 16/100 (16.0%) | 143.1 | 123.1 |
| known validation | PaliGemma | 6/25 (24.0%) | 6/25 (24.0%) | 308.2 | 273.7 |
| known validation | Qwen3-VL | 6/25 (24.0%) | 2/25 (8.0%) | 215.1 | 190.0 |
| known validation | SmolVLM2 | 1/25 (4.0%) | 4/25 (16.0%) | 150.6 | 126.3 |
| novel test | PaliGemma | 0/25 (0.0%) | 0/25 (0.0%) | 311.4 | 285.7 |
| novel test | Qwen3-VL | 0/25 (0.0%) | 0/25 (0.0%) | 214.2 | 189.1 |
| novel test | SmolVLM2 | 0/25 (0.0%) | 0/25 (0.0%) | 142.5 | 122.1 |
| novel validation | PaliGemma | 0/25 (0.0%) | 0/25 (0.0%) | 307.8 | 287.1 |
| novel validation | Qwen3-VL | 0/25 (0.0%) | 0/25 (0.0%) | 216.2 | 192.7 |
| novel validation | SmolVLM2 | 0/25 (0.0%) | 0/25 (0.0%) | 142.8 | 122.2 |

### LangGap transfer

| Split | Backbone | REI-VLA | ProjectedAE | REI ms | AE ms |
|:--|--:|--:|--:|--:|--:|
| known test | PaliGemma | 15/25 (60.0%) | 9/25 (36.0%) | 281.2 | 279.3 |
| known test | Qwen3-VL | 6/25 (24.0%) | 2/25 (8.0%) | 202.9 | 196.1 |
| known test | SmolVLM2 | 4/25 (16.0%) | 10/25 (40.0%) | 130.8 | 130.6 |
| known validation | PaliGemma | 15/25 (60.0%) | 4/25 (16.0%) | 281.3 | 278.9 |
| known validation | Qwen3-VL | 9/25 (36.0%) | 5/25 (20.0%) | 203.5 | 195.9 |
| known validation | SmolVLM2 | 4/25 (16.0%) | 12/25 (48.0%) | 130.5 | 130.9 |
| novel test | PaliGemma | 0/25 (0.0%) | 0/25 (0.0%) | 281.3 | 279.3 |
| novel test | Qwen3-VL | 0/25 (0.0%) | 0/25 (0.0%) | 203.4 | 196.2 |
| novel test | SmolVLM2 | 0/25 (0.0%) | 0/25 (0.0%) | 131.0 | 130.7 |
| novel validation | PaliGemma | 0/25 (0.0%) | 0/25 (0.0%) | 283.3 | 278.9 |
| novel validation | Qwen3-VL | 0/25 (0.0%) | 0/25 (0.0%) | 205.6 | 198.1 |
| novel validation | SmolVLM2 | 0/25 (0.0%) | 0/25 (0.0%) | 131.5 | 131.4 |

## Ramekin on the cabinet

This controlled LangGap pilot retrained on five tasks, with 120 demonstrations per task for training, 15 for validation and 15 reserved. The held-out combination was *Place the ramekin on the cabinet*. Both the object and destination appeared in other tasks. This target had already been investigated with older models. Exact duplicate checks on selected RGB frames and eight-step state/action windows cannot exclude similar scenes.

Each arm used AdamW, learning rate 0.0003, batch size 8, microbatch 2, gradient clipping at 1, horizon 8, up to 6 actions executed before replanning and one Euler step. For SmolVLM2, selection averaged success on 25 familiar validation episodes and 5 cookie-box-to-stove episodes with equal weight. Ties used lower fixed-window MSE and then earlier update. Selected updates were 8,192 for REI-VLA and 6,144 for ProjectedAE.

![Correct lift and completion for the cabinet experiment](assets/control.svg)

| SmolVLM2 test | REI-VLA | ProjectedAE | REI first lift | AE first lift | REI ms | AE ms |
|:--|--:|--:|--:|--:|--:|--:|
| known | 60/125 (48.0%) | 66/125 (52.8%) | 87/125 | 87/125 | 139.8 | 119.5 |
| novel | 1/25 (4.0%) | 0/25 (0.0%) | 8/25 | 22/25 | 139.1 | 121.4 |

A correct first lift requires the intended object to rise by more than 3 cm before another object. ProjectedAE lifted the intended object first more often on the new task. A single completed placement cannot establish a reliable advantage.

### Recorded successes

[Watch the two-camera demo](../assets/demo.mp4) from SmolVLM2 with the selected REI-VLA weights. Task 47, start 46 reached the cabinet goal in 61 action steps. Task 43, start 26 reached the stove goal in 41. The seeds were 117 and 97 respectively. The simulator repeated each command for up to two 20 Hz ticks, stopping early at success. The wrist view was recorded for presentation. Only the scene view went into the policy. Both starts were chosen for illustration after evaluation.

### Training and validation

![Fixed-window validation MSE for both backbones](assets/training.svg)

The Qwen3-VL run paused after 4,096 REI-VLA updates and 3,200 AE updates. Only two validation rollout checkpoints have matches. **No Qwen3-VL cabinet test result is available.** Blank cells mean unavailable. [Logged losses and seconds per update](../../results/control-training.csv)

| Backbone | Update | REI MSE | AE MSE | Known hits /25 (REI / AE) | New hits /5 (REI / AE) |
|:--|--:|--:|--:|--:|--:|
| SmolVLM2 | 256 | 1.1476 | 0.8012 | — | — |
| SmolVLM2 | 1024 | 0.4867 | 0.4989 | 2 / 0 | 0 / 0 |
| SmolVLM2 | 2048 | 0.3407 | 0.4271 | 2 / 0 | 0 / 0 |
| SmolVLM2 | 4096 | 0.2351 | 0.2803 | 3 / 3 | 0 / 0 |
| SmolVLM2 | 6144 | 0.1968 | 0.2334 | 2 / 14 | 0 / 0 |
| SmolVLM2 | 8192 | 0.1969 | 0.1818 | 12 / 13 | 0 / 0 |
| Qwen3-VL | 256 | 1.0236 | 1.1996 | — | — |
| Qwen3-VL | 1024 | 0.4694 | 0.6159 | 4 / 0 | 0 / 0 |
| Qwen3-VL | 2048 | 0.3055 | 0.5117 | 7 / 0 | 0 / 0 |
| Qwen3-VL | 4096 | 0.2057 | — | — | — |

## Earlier GPU campaign

Separate 8,192-update training budget with checkpoint selection. This archive uses larger LIBERO-Goal test sets, different LangGap starts and an incomplete CALVIN evaluation. Reused checkpoints and starts may overlap the MPS sweep. Do not add these counts to the first sweep. [Selected checkpoints and command breakdown](../../results/gpu.csv)

| Dataset | Backbone | Pairs | REI successes | AE successes | REI mean length | AE mean length |
|:--|--:|--:|--:|--:|--:|--:|
| CALVIN | PaliGemma | 700 | 0 | 0 | 0.064 | 0.097 |
| CALVIN | Qwen3-VL | 600 | 0 | 0 | 0.205 | 0.147 |
| CALVIN | SmolVLM2 | 700 | 0 | 0 | 0.106 | 0.099 |
| LangGap | PaliGemma | 60 | 32 | 25 | — | — |
| LangGap | Qwen3-VL | 60 | 35 | 27 | — | — |
| LangGap | SmolVLM2 | 60 | 18 | 33 | — | — |
| LIBERO-Goal | PaliGemma | 500 | 151 | 168 | — | — |
| LIBERO-Goal | Qwen3-VL | 500 | 222 | 87 | — | — |
| LIBERO-Goal | SmolVLM2 | 500 | 214 | 200 | — | — |

## Text and object grounding

**What changes when the name changes?** In one stove scene the noun *ramekin* was replaced with *light-colored bowl*. The two prompts shared the same initial state. The action trials below count completed tasks, one trial per prompt per method. Text choices were scored separately against exact expected labels after trimming case and terminal punctuation. Full frames and paired crops have different framing and denominators.

| Backbone | Noun frame | Color frame | Noun crops | Color crops | REI hits | AE hits |
|:--|--:|--:|--:|--:|--:|--:|
| SmolVLM2 | 4/8 | 4/8 | 2/4 | 2/4 | 0/2 | 0/2 |
| Qwen3-VL | 3/8 | 2/8 | 2/4 | 4/4 | 0/2 | 0/2 |
| PaliGemma | 4/8 | 1/8 | 4/4 | 3/4 | 0/2 | 0/2 |

Qwen3-VL answered 2/8 full-frame color prompts and 4/4 crop prompts correctly. These results are consistent with a localization or framing difficulty. They cannot isolate the vision encoder, language decoder or action policy.

### Action LoRA during text generation

Correct noun choices out of 12 per model across full frames and crops. In the prefill condition the adapter was active while reading the prompt. The release defaults to a fresh text pass with the adapter off. [Individual probes](../../results/grounding.csv)

| Backbone | Off | Prefill only | On |
|:--|--:|--:|--:|
| SmolVLM2 | 6/12 | 0/12 | 0/12 |
| Qwen3-VL | 5/12 | 0/12 | 0/12 |
| PaliGemma | 8/12 | 7/12 | 7/12 |

### Independent text worker

Earlier two-model timing probe with independent KV caches, three trials each. Reported values are medians in milliseconds. Concurrent decoding increased chunk latency on this device. The public single-instance API runs sequentially. [Samples](../../results/parallel.csv)

| Backbone | Action alone | Action with text | Both complete | Text ready by action | Max action difference |
|:--|--:|--:|--:|--:|--:|
| SmolVLM2 | 131.7 | 249.8 | 249.8 | 3/3 | 0.0 |
| Qwen3-VL | 211.8 | 446.7 | 1061.3 | 0/3 | 0.0 |

## Failure replay

[![The gripper moves the black bowl while the ramekin stays still](../assets/trajectory.png)](../assets/trajectory.mp4)

[Play MP4](../assets/trajectory.mp4) · [441 recorded states](../../results/trajectory.csv) · [12 diagnostic traces](../../results/traces.json)

Qwen3-VL with REI-VLA, LangGap, initial state 34. In this **stove** episode the black bowl rose about 22 cm while the target stayed at its initial height. The replay plots simulator telemetry every two steps. Playback speed is illustrative. The top view shows selected objects only.

[More measurements and offline studies →](supplement.md)
