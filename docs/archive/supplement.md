# Archived measurements

[Pilot results](results.md) · [Data files](../../results/README.md)

These are archived engineering and offline experiments. The earlier prototypes differ in tokenization, action dimensionality, placement of adapters or training objective. Their names are preserved so they can be located in the numerical exports.

[Shared GPU timing](smol-timing.md) · [Rank-8 results](libero-r8.md)

## Parameter counts

The earlier `ActionExpert(vlm)` uses dense attention and keeps the previous rank-64 expert's SwiGLU shapes, including the first layer's gate biases. These are trainable parameter counts for eight state dimensions and seven action dimensions.

| Backbone | Expert width | SwiGLU hidden width | First-layer gate biases | Trainable parameters |
|:--|--:|:--|--:|--:|
| SmolVLM2-500M | 80 | 497 for 12 layers, then 496 | 16 | 10,392,263 |
| Qwen3-VL-2B | 128 | 702 for 25 layers, then 701 | 256 | 29,634,055 |
| PaliGemma-3B | 128 | 752 for 4 layers, then 751 | 0 | 15,866,503 |

### Matched ranks

[LIBERO configurations](../../examples/matched.py) use one rank for all LoRA layers in both methods and all factorized LELE expert projections. The scale is fixed at `alpha / r = 1`. Dense AE has no attention rank. The LELE constructor uses its own parameter count to retain the FFN shapes from the r64 reference. The percentages below give deviations from Dense AE.

| Backbone | Rank | ReiVLA | LELE | Dense AE |
|:--|--:|--:|--:|--:|
| SmolVLM2-500M | 64 | 9,736,903 (−6.31%) | 9,761,655 (−6.07%) | 10,392,263 |
| Qwen3-VL-2B | 96 | 28,719,239 (−3.09%) | 27,130,823 (−8.45%) | 29,634,055 |
| PaliGemma-3B | 96 | 16,163,143 (+1.87%) | 15,148,647 (−4.52%) | 15,866,503 |

### Archived configurations

The original comparison below uses rank 8 for REI-VLA. The archived dense native AE used a SwiGLU width of four times the expert width. The projected comparison used the exact REI-VLA budget. The native-key and alternating columns are **configuration checks**. Low-rank expert projections plus adjusted FFN widths can match the budget, while dense projections are larger.

| Backbone | Depth | REI / ProjectedAE | Dense native AE | Dense LELE | Matched native / LELE | LELE expert layers |
|:--|--:|--:|--:|--:|--:|--:|
| SmolVLM2 | 32 | 1,703,367 | 9,037,687 | 5,128,951 | 1,703,367 | 16 |
| Qwen3-VL | 28 | 3,480,487 | 27,592,071 | 15,026,903 | 3,480,487 | 14 |
| PaliGemma | 18 | 2,371,255 | 14,212,999 | 7,782,751 | 2,371,255 | 9 |

The matched state-15 budgets for CALVIN are 1,705,159, 3,482,279 and 2,373,047 respectively. REI-VLA uses an intermediate width of 256. The experts use widths 80, 128 and 128. Matching trainable parameters does not equalize compute. See [CPU and parameter checks](../../tests/check_models.py).

## Five-backbone timing probes

Earlier FAST experiments on MPS with BF16, batch 1, horizon 8, six-dimensional actions, rank 8, three warmups and seven timed calls. Each cell reports the median total in ms. Column names are the original probe identifiers. Prefix length is for the full variant. These do not imply support in the released wrapper or trained policy success on Gemma 3 or LLaVA.

| Backbone | Prefix | full | ae | even | ae_even | flow | direct |
|:--|--:|--:|--:|--:|--:|--:|--:|
| SmolVLM2-500M-Video-Instruct | 153 | 113.7 | 107.0 | 96.2 | 107.4 | 243.4 | 105.2 |
| Qwen3-VL-2B-Instruct | 151 | 229.8 | 184.2 | 196.0 | 182.7 | 410.9 | 195.7 |
| paligemma-3b-mix-224 | 334 | 361.4 | 297.9 | 322.3 | 298.3 | 519.6 | 316.1 |
| gemma-3-4b-it | 345 | 1461.2 | 1348.1 | 1390.9 | 1354.9 | 1815.8 | 1411.7 |
| llava-1.5-7b-hf | 666 | 1727.1 | 1538.2 | 1607.1 | 1527.8 | 2325.2 | 1588.3 |

[All archived numeric probes](../../results/probes.json) include prefill, action timing, depth and cache checks. The `rei0fast-five-backbones` records have three columns per observation, prefix, remaining work and total milliseconds. The separate `latency-0` to `latency-4` series below uses its own prompt lengths, model versions and modes. Historical identifiers such as `user_ae` refer to earlier code paths.

| Backbone | Prefix | user_ae ms | original_ae ms | lora ms |
|:--|--:|--:|--:|--:|
| SmolVLM2-500M-Video-Instruct | 1144 | 1013.3 | 851.7 | 1033.1 |
| Qwen3-VL-2B-Instruct | 82 | 309.7 | 163.6 | 385.3 |
| paligemma-3b-mix-224 | 265 | 355.5 | 263.0 | 470.6 |
| gemma-3-4b-it | 276 | 1615.1 | 1321.0 | 1764.1 |
| llava-1.5-7b-hf | 597 | 1910.3 | 1471.2 | 2153.9 |

## Training histories

These are the last validation entries of the longest recorded run per dataset, model and training arm. A run can end early. Numeric token objectives and flow objectives have different scales. Resumed parts overlap and should not be counted as additional seeds.

[Validation records](../../results/validation.csv) · [Training and ablation archive](../../results/pilot-metrics.json)

| Dataset | Backbone | Arm | Update | Completed | CE | Flow MSE |
|:--|--:|--:|--:|--:|--:|--:|
| CALVIN | PaliGemma | anchors | 30000 | yes | 10.2830 | — |
| CALVIN | PaliGemma | ids | 26828 | partial | 5.0089 | — |
| CALVIN | PaliGemma | labels | 30000 | yes | 4.9541 | — |
| CALVIN | PaliGemma | lora | 8192 | yes | — | 0.7770 |
| CALVIN | PaliGemma | separate | 8192 | yes | — | 0.7257 |
| CALVIN | Qwen3-VL | anchors | 24699 | partial | 10.3133 | — |
| CALVIN | Qwen3-VL | ids | 30000 | yes | 4.9608 | — |
| CALVIN | Qwen3-VL | labels | 21583 | partial | 4.9638 | — |
| CALVIN | Qwen3-VL | lora | 8192 | yes | — | 0.6885 |
| CALVIN | Qwen3-VL | separate | 8192 | yes | — | 0.8777 |
| CALVIN | SmolVLM2 | anchors | 12526 | partial | 10.4267 | — |
| CALVIN | SmolVLM2 | ids | 11298 | partial | 5.0701 | — |
| CALVIN | SmolVLM2 | lora | 8192 | yes | — | 0.7297 |
| CALVIN | SmolVLM2 | separate | 20083 | partial | — | 0.6619 |
| LIBERO-Goal | PaliGemma | lora | 8192 | yes | — | 0.4125 |
| LIBERO-Goal | PaliGemma | separate | 8192 | yes | — | 0.4080 |
| LIBERO-Goal | Qwen3-VL | lora | 8192 | yes | — | 0.3649 |
| LIBERO-Goal | Qwen3-VL | separate | 8192 | yes | — | 0.5527 |
| LIBERO-Goal | SmolVLM2 | anchors | 30000 | yes | 11.9272 | — |
| LIBERO-Goal | SmolVLM2 | ids | 30000 | yes | 7.5023 | — |
| LIBERO-Goal | SmolVLM2 | labels | 30000 | yes | 6.6223 | — |
| LIBERO-Goal | SmolVLM2 | lora | 8192 | yes | — | 0.3834 |
| LIBERO-Goal | SmolVLM2 | separate | 30000 | yes | — | 0.3698 |

### LangGap 30k pilot

The archived Qwen3-VL run used an earlier suffix-only LoRA implementation. Each arm saw 240,000 examples. These are validation losses and training times. They cannot establish rollout performance of the released prefix-and-suffix implementation.

| Pilot arm | MSE at 8,192 | MSE at 30,000 | Training seconds |
|:--|--:|--:|--:|
| Suffix LoRA | 0.1506 | 0.1126 | 15,250.1 |
| Separate expert | 0.3087 | 0.1496 | 9,808.8 |

## SO-101 offline action prediction

An earlier pick-and-place experiment used a different adapter family. Entries use test metrics at the validation-selected update when available. The mean-trajectory reference uses the recorded final metric. Lower is better. [Loss curves and split indices](../../results/so101.json)

| Arm | Trainable | Selected update | Normalized MSE | Normalized MAE | Raw action MAE |
|:--|--:|--:|--:|--:|--:|
| mean_training_trajectory | 0 | — | 0.9191 | 0.8050 | 20.1376 |
| actions_1 | 2725642 | 3584 | 0.5503 | 0.5110 | 11.5269 |
| actions_3 | 2725642 | 3584 | 0.5913 | 0.5431 | 12.4693 |
| state_actions_1 | 2725642 | 4096 | 0.1971 | 0.2925 | 6.7526 |
| state_actions_3 | 2725642 | 4096 | 0.1829 | 0.2909 | 6.9274 |

## ChartQA offline visual question answering

An earlier modality-adaptation control. Training used 4,096 examples, validation used 128 and testing used 384. Higher accuracy is better. These scores are independent of the text-generation smoke tests in this repository. [Measurement archive](../../results/chartqa.json)

| Arm | Trainable | Selected update | Exact | Relaxed | Shuffled relaxed |
|:--|--:|--:|--:|--:|--:|
| image_projection | 1597440 | 4096 | 2.08% | 10.16% | 7.81% |
| image_expert_1 | 1762692 | 1024 | 4.69% | 10.16% | 10.42% |
| image_expert_3 | 1762692 | 1024 | 5.47% | 11.46% | 11.20% |
| native_vlm_frozen | 0 | — | 0.00% | 0.00% | 0.00% |
| native_vlm_lora | 1146880 | 1536 | 22.66% | 31.51% | 12.50% |

The [SmolVLA action-loop check](../../results/smolvla.json) is a separate implementation test on a single example. Both the maximum action difference and the training loss difference were zero with the added path closed. It is not a rollout benchmark.
