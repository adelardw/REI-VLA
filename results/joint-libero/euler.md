# Euler steps and validation error on Joint LIBERO

Changing the number of Euler steps leaves validation flow matching loss (Val FM) unchanged at fixed weights. The archived simulator validations favor one over ten steps in all 14 matched runs at their own minimum Val FM. Two and four steps have offline action measurements only. The official 2,000-start tests used one step.

On the 40 shared observation inputs, all 12 checkpoints have their lowest mean action MSE with one step. The checkpoint ordering can still change with the solver. For PaliGemma ReiVLA + FFN the later checkpoint has higher Val FM and higher one-step MSE, yet lower ten-step MSE. The SmolVLM2 one-step checkpoint ordering reverses when expanding from 40 observations to 200 for both policies. Small differences on 40 observations alone are fragile.

## What changes with the number of steps

For normalized expert actions $a$, context $c$ and initial noise $e$, the [validation probe](../../reproduction/phase_loss.py) scores the velocity on $z_t=e+t(a-e)$ at stored times. The probe averages 200 held-out demonstrations, four phases per demonstration and four time/noise draws per phase. It does not integrate a trajectory.

The [policy](../../reproduction/inference.py) starts at $z_0=e$ and takes $N$ updates $z_{k+1}=z_k+v_\theta(z_k,k/N,c)/N$. For a given noise and target, the following equality holds exactly.

$$
z_N-a=\frac1N\sum_{k=0}^{N-1}\left[v_\theta(z_k,k/N,c)-(a-e)\right].
$$

At one step, the action MSE equals the velocity MSE at zero time. At multiple steps the policy visits its own intermediate states. The average of the squared velocity errors on the demonstration line does not determine the squared norm of this sum. Numerical accuracy for the learned field and agreement with one expert demonstration measure different properties.

## How to read the measurements

* **Simulation.** The [seven pairs](paired.md) use the same 40 LIBERO tasks and two validation starts per task. The [80 validation starts](validation-starts.csv) and [2,000 test starts](test-starts.csv) share no state hashes. The 560 outcomes per policy reuse those 80 starts across seven runs. We matched [one-step](validation-episodes.csv.gz) and [ten-step](validation-euler10.csv.gz) validation logs on trial, model update, adapter hash, task, reset state and rollout seed. The two exclusive-success columns count starts solved with just that setting. The controller executes up to six of eight actions per chunk in both cases.
* **Task-level uncertainty.** Within each of the 40 tasks, average over the seven runs and both starts. Resample ten tasks within each suite, keeping starts, policies, training runs and integration counts paired. The table shows percentile intervals from 10,000 resamples with seed 2026. These intervals describe variation across tasks for these fixed runs. The correlation is Pearson's correlation across 40 tasks between mean Val FM on the five held-out demonstrations per run and the one-step SR advantage. This is a descriptive association at the selected checkpoints.
* **Offline actions.** The [paired predictions](euler-actions.csv.gz) use seed 401 at its minimum and the previously recorded later checkpoint. Each of the 12 checkpoints sees the same 40 observations, one per task. SmolVLM2 also covers all 200 held-out demonstrations, one observation per demonstration. For demonstration index $i$ in the fixed probe we take row $4i+(i\bmod4)$, column 1 and noise draw 0. The 40-observation set uses indices 0, 5, …, 195. We hold image, instruction, state and noise fixed across step counts and checkpoints. MSE covers all seven normalized action components before clipping or gripper thresholding. The six-action score uses only the first six predictions. No simulator state is advanced in this measurement.
* **Noise.** The [four-draw comparison](euler-noise.csv) reuses the 40 observations at the minimum-FM SmolVLM2 checkpoints. For each observation, average squared error over four noises equals the squared error of the mean prediction plus the mean squared deviation from that mean. We use denominator four. The increase in the latter term accounts for 80.4% of the action MSE increase for Dense AE and 73.2% for ReiVLA + FFN. These percentages do not quantify causes of simulator failures.

## Reproduction

Run `bash reproduction/run.sh verify` and `bash reproduction/run.sh euler` from the repository root to verify the export and regenerate the tables with Python and NumPy. [Analysis script](../../reproduction/euler.py) · [Prediction script](../../reproduction/endpoint.py).

To regenerate one offline measurement, prepare the [recorded inputs](../../reproduction/README.md) and supply a local base snapshot whose directory name is its revision and the matching adapter file from [tests.csv](tests.csv). The offline diagnostic ran on CPU in FP32 with Python 3.12, PyTorch 2.15.0, Transformers 4.57.6 and batch size eight. The archived simulator results use GPU mixed precision. Exact prediction values can change with the numerical backend. The script checks the adapter file hash, training configuration, step and validation fixture before inference.

```bash
bash reproduction/run.sh endpoint "$SNAPSHOT" "$CHECKPOINT" local/actions.csv --per-task 1
```

For all 200 SmolVLM2 demonstrations use `--per-task 5`. For the noise decomposition use `--per-task 1 --decompose`. Use a separate output path for each run. These commands do not update any weights.

## Same weights, same validation starts

| Backbone | Seed | Policy | Step | Val FM | N=1 | N=10 | Only 1 | Only 10 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| PaliGemma | 401 | Dense AE | 143,524 | 0.39813 | 53/80 | 42/80 | 17 | 6 |
| PaliGemma | 401 | ReiVLA + FFN | 86,114 | 0.42669 | 52/80 | 41/80 | 15 | 4 |
| PaliGemma | 503 | Dense AE | 143,524 | 0.39421 | 54/80 | 45/80 | 15 | 6 |
| PaliGemma | 503 | ReiVLA + FFN | 114,819 | 0.43799 | 53/80 | 44/80 | 15 | 6 |
| Qwen3-VL | 401 | Dense AE | 157,876 | 0.39263 | 59/80 | 44/80 | 22 | 7 |
| Qwen3-VL | 401 | ReiVLA + FFN | 86,114 | 0.40942 | 52/80 | 41/80 | 18 | 7 |
| Qwen3-VL | 503 | Dense AE | 172,228 | 0.38959 | 52/80 | 51/80 | 16 | 15 |
| Qwen3-VL | 503 | ReiVLA + FFN | 86,114 | 0.41342 | 52/80 | 43/80 | 19 | 10 |
| SmolVLM2 | 401 | Dense AE | 143,524 | 0.39792 | 53/80 | 48/80 | 12 | 7 |
| SmolVLM2 | 401 | ReiVLA + FFN | 114,819 | 0.42254 | 55/80 | 36/80 | 27 | 8 |
| SmolVLM2 | 503 | Dense AE | 157,876 | 0.39478 | 58/80 | 51/80 | 15 | 8 |
| SmolVLM2 | 503 | ReiVLA + FFN | 114,819 | 0.42275 | 57/80 | 35/80 | 24 | 2 |
| SmolVLM2 | 607 | Dense AE | 129,171 | 0.39469 | 51/80 | 38/80 | 20 | 7 |
| SmolVLM2 | 607 | ReiVLA + FFN | 114,819 | 0.41531 | 51/80 | 43/80 | 15 | 7 |

## Task-level comparison

| Policy | SR 1 | SR 10 | Difference (pp) | 95% interval | Corr(FM, SR 1 − SR 10) |
|---|---:|---:|---:|---:|---:|
| Dense AE | 67.86% | 56.96% | +10.89 | [5.36, 16.61] | -0.076 |
| ReiVLA + FFN | 66.43% | 50.54% | +15.89 | [10.89, 21.07] | -0.103 |

ReiVLA minus Dense AE difference in the one-step advantage is +5.00 pp with interval [-1.07, 11.07].

## Action error on the 40 shared validation observations

| Backbone | Policy | Selection | Step | Val FM | MSE 1 | MSE 2 | MSE 4 | MSE 10 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| PaliGemma | Dense AE | later | 200,933 | 0.41597 | 0.40174 | 0.40483 | 0.43353 | 0.46150 |
| PaliGemma | Dense AE | min | 143,524 | 0.39813 | 0.37418 | 0.39246 | 0.44356 | 0.48684 |
| PaliGemma | ReiVLA + FFN | later | 129,171 | 0.44485 | 0.43384 | 0.46264 | 0.50131 | 0.52510 |
| PaliGemma | ReiVLA + FFN | min | 86,114 | 0.42669 | 0.42476 | 0.46219 | 0.52795 | 0.57666 |
| Qwen3-VL | Dense AE | later | 229,637 | 0.41044 | 0.43831 | 0.44929 | 0.48204 | 0.52158 |
| Qwen3-VL | Dense AE | min | 157,876 | 0.39263 | 0.37311 | 0.40164 | 0.45521 | 0.50239 |
| Qwen3-VL | ReiVLA + FFN | later | 129,171 | 0.43169 | 0.42048 | 0.43761 | 0.47264 | 0.50337 |
| Qwen3-VL | ReiVLA + FFN | min | 86,114 | 0.40942 | 0.38051 | 0.43042 | 0.50749 | 0.58558 |
| SmolVLM2 | Dense AE | later | 229,637 | 0.41308 | 0.41074 | 0.42512 | 0.47251 | 0.51024 |
| SmolVLM2 | Dense AE | min | 143,524 | 0.39792 | 0.41729 | 0.45236 | 0.52356 | 0.57629 |
| SmolVLM2 | ReiVLA + FFN | later | 172,228 | 0.44313 | 0.39329 | 0.42008 | 0.46169 | 0.50166 |
| SmolVLM2 | ReiVLA + FFN | min | 114,819 | 0.42254 | 0.39932 | 0.44531 | 0.51204 | 0.58051 |

## SmolVLM2 on all 200 validation demonstrations

| Policy | Selection | Horizon | MSE 1 | MSE 2 | MSE 4 | MSE 10 |
|---|---|---:|---:|---:|---:|---:|
| Dense AE | later | 8 | 0.39719 | 0.41654 | 0.46054 | 0.49926 |
| Dense AE | later | 6 | 0.39779 | 0.41319 | 0.45395 | 0.49078 |
| Dense AE | min | 8 | 0.38558 | 0.43037 | 0.49817 | 0.55383 |
| Dense AE | min | 6 | 0.39024 | 0.42935 | 0.49545 | 0.55127 |
| ReiVLA + FFN | later | 8 | 0.38027 | 0.40528 | 0.44791 | 0.48855 |
| ReiVLA + FFN | later | 6 | 0.38557 | 0.40760 | 0.44620 | 0.48514 |
| ReiVLA + FFN | min | 8 | 0.36592 | 0.40769 | 0.47157 | 0.53433 |
| ReiVLA + FFN | min | 6 | 0.37062 | 0.40881 | 0.47079 | 0.53244 |

## Sensitivity to initial noise on SmolVLM2

| Policy | N | Mean MSE | MSE of mean prediction | Output variance |
|---|---:|---:|---:|---:|
| Dense AE | 1 | 0.41933 | 0.41522 | 0.00411 |
| Dense AE | 10 | 0.58207 | 0.44714 | 0.13493 |
| ReiVLA + FFN | 1 | 0.40019 | 0.39677 | 0.00342 |
| ReiVLA + FFN | 10 | 0.57877 | 0.44462 | 0.13415 |
