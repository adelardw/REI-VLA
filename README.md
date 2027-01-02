# REI-VLA: Turn Your VLM into a Robot Policy

REI-VLA uses one vision-language model to predict a chunk of robot actions or answer a question about an image. It freezes the pretrained weights and trains LoRA adapters, two robot input encoders and a velocity head.

[Demo](#robot-demo) · [Architecture](#architecture) · [Actions](#action-generation) · [Text](#text-generation) · [Quick start](#quick-start) · [Training](#training) · [Inference](#inference) · [Results](#joint-libero-results) · [Latency](#action-latency) · [Reproduction](#reproduction) · [License](#license)

## Robot demo

[![SmolVLM2 controls a simulated arm that puts a ramekin on a cabinet and a bowl on a stove in two episodes.](docs/assets/demo.gif)](docs/assets/demo.mp4)

[Watch both episodes in MP4](docs/assets/demo.mp4) · [Watch a failed attempt](docs/assets/trajectory.mp4)

The policy sees the left camera, the instruction and the robot state. The wrist view on the right is for the viewer. These two selected successes come from an earlier SmolVLM2 run on LangGap at update 8,192. The cabinet clip was the only success in 25 attempts on that task.

## Architecture

[`VLARei0.from_vlm`](vla_rei0.py#L297-L313) shares the pretrained parameters between actions and text. Each generation call builds its own key/value cache.

| Stage | [Action generation](#action-generation) | [Text generation](#text-generation) |
|:--|:--|:--|
| Decoder weights | Adapted $W'$ | Pretrained $W$ by default |
| Prefill | Image and instruction | Image and question |
| Decode | State and noisy actions together | One answer token at a time |
| Cache | Reuse the same prefix at each Euler step | Append each new token |
| Output | Velocity for each action | Distribution over the next token |

**Notation.** $X_P$ denotes normalized Prefill tokens and $X_D$ normalized Decode tokens. Each row is one token. The decoder normalizes the current states before attention and again before the FFN.

Each attention head has width $d$. The mask $M$ determines which keys each query can read. The formulas show the raw projections first. Attention uses queries and keys after any per-head normalization and RoPE. Cached keys are already rotated. The FFN applies the backbone activation $\phi$ and multiplies channels elementwise with $\odot$. We omit LoRA biases and dropout for clarity.

[LaTeX source](docs/equations/equations.tex) · [Masks and residuals](docs/attention.md) · [Numerical checks](tests/check_attention.py)

### Action generation

#### Weights

LoRA is active in **both Prefill and Decode**. In each decoder layer, [Q, K, V, Gate, Up and Down](vla_rei0.py#L73-L101) each have a frozen weight $W$ and their own trainable pair $A,B$. The attention output projection stays frozen. For one input vector $x$, each adapted projection computes

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/adapter-a973253d-dark.svg">
    <img src="docs/equations/adapter-43ac8ea2.svg" alt="\mathbf{y} = \mathbf{W}\mathbf{x} + \frac{\alpha}{r}\,\mathbf{B}\bigl(\mathbf{A}\mathbf{x}\bigr).">
  </picture>
</p>

The reported runs use $\alpha=r=24$, so the LoRA scale is one. The [inference example](#load-the-policy) merges each adapter into its frozen weight once, before Prefill.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/actionweights-b0b31ee9-dark.svg">
    <img src="docs/equations/actionweights-c691139a.svg" alt="W' = W + BA">
  </picture>
</p>

Prefill and Decode use the same merged weights. The simulator evaluates the two terms separately.

#### Prefill

$X_P$ contains the image and instruction tokens. Each layer saves its own $K_P,V_P$ for the action pass.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/prefillpass-1d0707dd-dark.svg">
    <img src="docs/equations/prefillpass-2b30b767.svg" alt="Q_P = X_P(W'_Q)^\top,\quad K_P=X_P(W'_K)^\top,\quad V_P=X_P(W'_V)^\top,\\[4pt] \mathrm{Attention}_P = \mathrm{softmax}\!\left(\frac{Q_P K_P^\top}{\sqrt d}+M_P\right)V_P,\\[4pt] \mathrm{FFN}(X_P) = \left[\phi\!\left(X_P(W'_{\mathrm{gate}})^\top\right)\odot X_P(W'_{\mathrm{up}})^\top\right](W'_{\mathrm{down}})^\top.">
  </picture>
</p>

#### Decode

$X_D$ contains one state token followed by the noisy action tokens. Only the action rows receive the [time embedding](vla_rei0.py#L204-L216). Each layer stacks the new keys and values below its cached prefix, written $[K_P;K_D]$ and $[V_P;V_D]$.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/decodepass-b3b33b34-dark.svg">
    <img src="docs/equations/decodepass-9a26ae24.svg" alt="Q_D = X_D(W'_Q)^\top,\quad K_D=X_D(W'_K)^\top,\quad V_D=X_D(W'_V)^\top,\\[4pt] \mathrm{Attention}_D = \mathrm{softmax}\!\left(\frac{Q_D[K_P;K_D]^\top}{\sqrt d}+M_D\right)[V_P;V_D],\\[4pt] \mathrm{FFN}(X_D) = \left[\phi\!\left(X_D(W'_{\mathrm{gate}})^\top\right)\odot X_D(W'_{\mathrm{up}})^\top\right](W'_{\mathrm{down}})^\top.">
  </picture>
</p>

Each action can read the entire valid prefix, the state and all actions. The state cannot read the actions. For multiple Euler steps, the decoder reuses the prefix and replaces the state and action rows at every step.

#### Output

The [velocity head](vla_rei0.py#L251-L258) reads the final normalized hidden vector $h_i$ at each position. The policy drops the state row and keeps the $H$ action velocities.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/velocity-c3717293-dark.svg">
    <img src="docs/equations/velocity-75a3cab0.svg" alt="\widehat v_i = W_{\mathrm{vel}}\,h_i + b_{\mathrm{vel}},\qquad i=1,\ldots,H.">
  </picture>
</p>

[Training](#training) compares these velocities with the demonstration target. [Inference](#one-step-inference) uses them to update the noisy actions.

[![One REI-VLA block during action prefill and decoding. The image and instruction supply the cached keys and values. The velocity head predicts eight velocity vectors.](docs/assets/action-decoder-e97952f1.png)](docs/assets/action-decoder-e97952f1.svg)

### Text generation

#### Weights

[`generate_text`](vla_rei0.py#L335-L345) defaults to `use_lora=False`. Both Prefill and Decode use the original Q, K, V, Gate, Up and Down projections. The language head also keeps its pretrained weights.

Before merging, `text_model` uses the pretrained weight $W$ directly. After `merged_for_inference(reverse_lora=True)`, actions and text share the merged weight. For each of the six projections, the first line gives the effective text weight. The second shows what the [code](vla_rei0.py#L315-L333) computes for each token.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/textweights-bd970042-dark.svg">
    <img src="docs/equations/textweights-873457e9.svg" alt="W_{\mathrm{text}} = W' - BA = W,\\[4pt] y_{\mathrm{text}} = W'x - B(Ax) = Wx.">
  </picture>
</p>

The code subtracts the LoRA contribution, including its bias, from the projection output. This recovers the pretrained output in exact arithmetic. [BF16 rounding can change generated tokens](#text-after-merging).

With `use_lora=True`, text uses the adapted weights directly. The formulas below show the default `use_lora=False`.

#### Prefill

$X_P$ contains the image and question. This pass starts a fresh text cache. The last prompt position predicts the **first answer token**.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/textprefill-851629a6-dark.svg">
    <img src="docs/equations/textprefill-830cbce5.svg" alt="Q_P = X_P(W_Q)^\top,\quad K_P=X_P(W_K)^\top,\quad V_P=X_P(W_V)^\top,\\[4pt] \mathrm{Attention}_P = \mathrm{softmax}\!\left(\frac{Q_P K_P^\top}{\sqrt d}+M_P\right)V_P,\\[4pt] \mathrm{FFN}(X_P) = \left[\phi\!\left(X_P(W_{\mathrm{gate}})^\top\right)\odot X_P(W_{\mathrm{up}})^\top\right](W_{\mathrm{down}})^\top.">
  </picture>
</p>

#### Decode

$X_D$ contains only the latest answer token. On the first step, $K_{\mathrm{past}},V_{\mathrm{past}}$ are the prompt keys and values. On later steps they also contain earlier answer tokens.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/textdecode-25ce0d15-dark.svg">
    <img src="docs/equations/textdecode-a424ab96.svg" alt="Q_D = X_D(W_Q)^\top,\quad K_D=X_D(W_K)^\top,\quad V_D=X_D(W_V)^\top,\\[4pt] \mathrm{Attention}_D = \mathrm{softmax}\!\left(\frac{Q_D[K_{\mathrm{past}};K_D]^\top}{\sqrt d}+M_D\right)[V_{\mathrm{past}};V_D],\\[4pt] \mathrm{FFN}(X_D) = \left[\phi\!\left(X_D(W_{\mathrm{gate}})^\top\right)\odot X_D(W_{\mathrm{up}})^\top\right](W_{\mathrm{down}})^\top.">
  </picture>
</p>

Each layer retains the appended key and value. For an eight-token prompt, the first decoding step has one query and nine keys. The next step has one query and ten keys.

#### Output

The pretrained language head maps the last hidden vector $h_{\mathrm{last}}$ to vocabulary logits $\ell$. Softmax gives the next-token probabilities.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/lmhead-be892b83-dark.svg">
    <img src="docs/equations/lmhead-331197b6.svg" alt="\ell = W_{\mathrm{LM}}\,h_{\mathrm{last}},\qquad p(y_{\mathrm{next}})=\mathrm{softmax}(\ell).">
  </picture>
</p>

[![One REI-VLA block during text prefill and decoding. The vocabulary head predicts the first token from the prompt and the next token from each new position.](docs/assets/text-decoder-4199bf9a.png)](docs/assets/text-decoder-4199bf9a.svg)

## Quick start

Install the [pinned packages](requirements.txt) with `python -m pip install -r requirements.txt`. Start with a fresh FP32 model on one device and an RGB image named `frame.jpg`. The wrapper installs the adapters in place.

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from vla_rei0 import VLARei0
from examples.policy import prepare_inputs, plan, save_adapter, load_adapter

name = 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct'
processor = AutoProcessor.from_pretrained(name)
vlm = AutoModelForImageTextToText.from_pretrained(
    name, dtype=torch.float32, attn_implementation='sdpa'
)
policy = VLARei0.from_vlm(vlm, dict(r=24, alpha=24))

image = Image.open('frame.jpg').convert('RGB')
task = 'Place the light-colored bowl on the stove.'
inputs = prepare_inputs(policy, processor, image, task)
```

The other tested backbones are `Qwen/Qwen3-VL-2B-Instruct` and `fal/paligemma-3b-mix-224`. Match the backbone revision, processor, rank and normalization statistics to your checkpoint.

| Input | Shape for one example | Contents |
|:--|:--|:--|
| `inputs` | Processor output | Image and instruction |
| `state` | `[1, 1, 8]` | Robot state at the time of the frame |
| `actions` | `[1, 8, 7]` | Next eight actions from the same demonstration, used for training |

Supply `state` and `actions` as normalized FP32 tensors on the policy device. Fit statistics on the training frames of each LIBERO suite. [Text generation](#generate-text) requires only the model, processor, image and task.

## Training

### Training loss

Given an image $I$, instruction $L$, robot state $s$ and demonstrated actions $a$, [`policy.velocity`](vla_rei0.py#L170-L182) samples Gaussian noise $\epsilon$ and a time $t\sim\mathrm{Beta}(1,1.5)$ per example. The flow matching loss is the mean squared error between the predicted and target velocities.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/training-71d28865-dark.svg">
    <img src="docs/equations/training-f2922739.svg" alt="z_t = (1-t)\epsilon + ta,\\ \mathcal L = \mathrm{MSE}\bigl(v_\theta(I,L,s,z_t,t),\,a-\epsilon\bigr).">
  </picture>
</p>

### One optimizer update

Gradients flow through the action decoder and the cached image and instruction keys and values. The optimizer updates the adapters, state and action encoders, and velocity head.

```python
# Create the optimizer once.
params = [p for p in policy.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=7e-5)

# Repeat these lines for each batch.
policy.train()
optimizer.zero_grad(set_to_none=True)
velocity, target = policy.velocity(actions, state, inputs)
loss = torch.nn.functional.mse_loss(velocity.float(), target.float())
loss.backward()
torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
optimizer.step()
```

This example uses a fixed learning rate. Save the adapter with `save_adapter(policy, 'adapter.pt')` when validation loss reaches a new minimum. The [full recipe](#train-and-evaluate-a-matched-pair) includes warmup, decay, validation and stopping checks.

## Inference

### Load the policy

Start with the model from [Quick start](#quick-start). Load a trained adapter before predicting actions. Omit the last line to reproduce the unmerged configuration used for simulator scores.

```python
load_adapter(policy, 'adapter.pt')
policy.eval()
policy = policy.merged_for_inference(reverse_lora=True)
```

The [merge](vla_rei0.py#L315-L333) returns a new policy with the adapter [weights and biases](vla_rei0.py#L54-L69) folded into the action projections. Release unused references to the original model and optimizer to reclaim memory. Keep the unmerged checkpoint for further training.

### One-step inference

The LIBERO evaluation uses a horizon of eight and one Euler step. At $t=0$ the policy starts from Gaussian noise and adds the predicted velocity.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/onestep-dd54ae1d-dark.svg">
    <img src="docs/equations/onestep-8b767aae.svg" alt="\widehat a=\epsilon+v_{\theta}(I,L,s,\epsilon,0).">
  </picture>
</p>

```python
chunk = policy.sample(state, inputs, H=8, steps=1)  # [1, 8, 7]
```

`sample` returns normalized actions. Its defaults are `H=16, steps=8`. The [LIBERO evaluator](reproduction/epochs/worker.py#L104-L113) restores action units using the [training statistics](reproduction/prepare_libero.py#L82-L85), maps gripper values at or above 0.5 to −1 and lower values to +1, clips commands to [−1, 1] and executes up to six actions.

For the next chunk, pass the new frame and instruction to `prepare_inputs` and the new state to `sample`. The weights stay fixed. The new observation needs a fresh prefix.

### Generate text

```python
answer = plan(policy, processor, image, task)
print(answer)
```

[`plan`](examples/policy.py#L33-L45) asks about the target, a visual cue and the next subgoal. It uses the default [text weights](#text-generation) and a separate prompt. Run text and action calls sequentially. To use the answer for the next chunk, include it in the next instruction.

## Joint LIBERO results

The ranking depends on **when we stop and how we select the checkpoint**. At 114,819 updates, Action Expert (AE) had lower validation flow matching loss (FM) in all nine pairs. REI-VLA completed more test episodes in eight of those pairs.

Each pair uses the same backbone and training seed. We tested each checkpoint with one Euler step on the same 2,000 official starts across 40 familiar tasks. Spatial, Object, Goal and Long each contribute 500 starts. Success rate (SR) is the fraction of episodes that met the simulator goal.

| Checkpoint rule | Action Expert | REI-VLA | REI minus AE (pp) | 95% task interval (pp) | REI wins |
|:--|--:|--:|--:|--:|--:|
| Lowest validation FM over each run (primary) | 67.14% | 61.51% | −5.64 | [−8.82, −2.58] | 2/9 |
| Lowest validation FM through four epochs | 60.62% | 61.51% | +0.88 | [−2.67, +4.39] | 7/9 |
| Highest validation SR through four epochs | 60.40% | 65.11% | +4.71 | [+1.52, +8.08] | 8/9 |
| End of four epochs (114,819 updates) | 60.62% | 65.77% | +5.14 | [+1.65, +8.68] | 8/9 |

The last three rules are retrospective. Four epochs cover 918,552 examples per policy. The two selection rules within that budget can pick earlier checkpoints. Only the last row fixes the number of updates for every selected checkpoint. AE reached its minimum FM later in all nine pairs.

The four rules reuse 34 distinct checkpoints and 68,000 test episodes. Each row weights the nine pairs equally. Differences use unrounded scores. The intervals resample paired tasks within suites for these trained policies. They do not measure variation across new training runs.

[How checkpoint selection changes the result](docs/results.md) · [All four rules](results/joint-libero/publication/README.md) · [Paired scene changes](results/joint-libero/final/README.md#scene-changes)

### REI-VLA and Action Expert

Both policies train on the same continuous velocity target. They differ in which transformer processes the state and action tokens.

| Policy | Image and instruction | State and noisy actions |
|:--|:--|:--|
| [REI-VLA](vla_rei0.py) | Adapted VLM decoder builds the prefix cache | The same decoder reads its own cache |
| [Action Expert](reproduction/recipe.py) | Frozen VLM builds the prefix cache | A separate time-conditioned transformer reads the VLM cache |

The baseline uses [`DenseAE`](alternating_reivla.py#L299), with one dense linear layer for each of Q, K, V and O in every expert block.

| Backbone | Expert width | Action Expert trainable | REI-VLA trainable |
|:--|--:|--:|--:|
| SmolVLM2-500M | 80 | 11.64 M | 12.31 M |
| Qwen3-VL-2B | 128 | 32.42 M | 24.99 M |
| PaliGemma-3B | 128 | 17.66 M | 29.39 M |

### Test success by backbone

Each row averages seeds 401, 503 and 607. Min FM selects the lowest [validation flow matching loss](#training-loss) separately for each run.

| Backbone | AE at min FM | REI at min FM | AE at 114,819 | REI at 114,819 |
|:--|--:|--:|--:|--:|
| SmolVLM2 | 70.87% | 62.23% | 64.33% | 62.23% |
| Qwen3-VL | 66.83% | 62.15% | 59.90% | 69.88% |
| PaliGemma | 63.73% | 60.13% | 57.63% | 65.18% |

<details>
<summary>Steps, training loss, validation loss and test SR for all 18 runs</summary>

The training and validation columns use fixed sets of demonstration examples. Each row reports the checkpoint with the lowest validation loss for that run.

| Backbone | Seed | Policy | Step | Train FM | Val FM | Test SR |
|:--|--:|:--|--:|--:|--:|--:|
| SmolVLM2 | 401 | AE | 143,524 | 0.33093 | 0.39792 | 70.65% |
| SmolVLM2 | 401 | REI-VLA | 114,819 | 0.34748 | 0.42254 | 69.15% |
| SmolVLM2 | 503 | AE | 157,876 | 0.32156 | 0.39478 | 74.10% |
| SmolVLM2 | 503 | REI-VLA | 114,819 | 0.34549 | 0.42275 | 63.55% |
| SmolVLM2 | 607 | AE | 129,171 | 0.34394 | 0.39469 | 67.85% |
| SmolVLM2 | 607 | REI-VLA | 114,819 | 0.34426 | 0.41531 | 54.00% |
| Qwen3-VL | 401 | AE | 157,876 | 0.30839 | 0.39263 | 75.65% |
| Qwen3-VL | 401 | REI-VLA | 86,114 | 0.35844 | 0.40942 | 62.95% |
| Qwen3-VL | 503 | AE | 172,228 | 0.30014 | 0.38959 | 67.25% |
| Qwen3-VL | 503 | REI-VLA | 86,114 | 0.35395 | 0.41342 | 61.25% |
| Qwen3-VL | 607 | AE | 129,171 | 0.33450 | 0.38941 | 57.60% |
| Qwen3-VL | 607 | REI-VLA | 86,114 | 0.35643 | 0.40455 | 62.25% |
| PaliGemma | 401 | AE | 143,524 | 0.32211 | 0.39813 | 65.95% |
| PaliGemma | 401 | REI-VLA | 86,114 | 0.36383 | 0.42669 | 60.55% |
| PaliGemma | 503 | AE | 143,524 | 0.32488 | 0.39421 | 67.90% |
| PaliGemma | 503 | REI-VLA | 114,819 | 0.30892 | 0.43799 | 61.30% |
| PaliGemma | 607 | AE | 114,819 | 0.34191 | 0.39462 | 57.35% |
| PaliGemma | 607 | REI-VLA | 100,467 | 0.33049 | 0.42517 | 58.55% |

[Full loss histories](results/joint-libero/followup/history.csv) · [Paired outcomes under both rules](results/joint-libero/followup/pairs.csv)

</details>

### Action latency

We measured the time to predict eight actions on an otherwise idle RTX 5090 using seed 503 and update 114,819. Each median covers 30 calls on ten observations at batch size one. Timing starts with prepared inputs and includes prefill and one Euler step.

The simulator tests above use **unmerged** REI-VLA. The [merged configuration](#load-the-policy) shares one set of weights for actions and text.

| Backbone | AE | REI-VLA | REI-VLA merged | AE peak | REI-VLA peak | Merged peak |
|:--|--:|--:|--:|--:|--:|--:|
| SmolVLM2 | 78.12 ms | 132.75 ms | 73.60 ms | 1.05 GiB | 1.05 GiB | 1.05 GiB |
| Qwen3-VL | 94.41 ms | 143.11 ms | 91.82 ms | 4.13 GiB | 4.12 GiB | 4.12 GiB |
| PaliGemma | 56.68 ms | 83.54 ms | 50.38 ms | 5.58 GiB | 5.64 GiB | 5.63 GiB |

In a [paired validation replay](results/joint-libero/followup/README.md#simulator-repeatability), merging changed 14 of 240 outcomes, with five gains and nine losses. Repeating the unmerged run changed none. We have no full test SR for the merged policy.

Peak memory in the table covers action prediction. The one-time merge peaked at 1.57, 6.56 and 9.33 GiB respectively.

### Text after merging

With the shared merged weights, greedy decoding reproduced **53 of 60** original token sequences exactly. Text decoding took longer in this configuration, which includes the subtraction shown in [Text generation](#text-generation).

[Prefill, cached calls and text timings](results/joint-libero/final/isolated.csv) · [Token agreement](results/joint-libero/publication/isolated_text.csv)

## Reproduction

### Recompute the published tables

Run these commands from the repository root with Python 3.11 and NumPy. They use the saved measurements and require no GPU or model weights.

```bash
bash reproduction/run.sh verify
bash reproduction/run.sh followup
bash reproduction/run.sh final_checks
bash reproduction/run.sh publication
```

[All nine pairs](results/joint-libero/followup/README.md) · [Selection analysis and offline chart](results/joint-libero/publication/README.md) · [Scene changes and timing records](results/joint-libero/final/README.md)

### Train and evaluate a matched pair

Follow the [environment and data setup](reproduction/README.md#2-install-the-training-environment) first. Each epoch covers all 229,637 valid action starts in 1,493 training demonstrations. Both policies use AdamW, eight examples per update, linear warmup and cosine decay.

| Training setting | Action Expert | REI-VLA |
|:--|--:|--:|
| Peak learning rate | 2.5e-5 | 7e-5 |
| Warmup updates | 45,927 | 34,446 |
| LoRA input dropout | No adapters | 0% for seed 401, 5% for 503 and 607 |

During training, dropout acts independently on the input to each LoRA branch. The frozen projection always sees the full input. Dropout is disabled at inference.

These differences and the trainable parameter counts limit what we can attribute to decoder choice alone. The following commands use SmolVLM2 and seed 503. Each run has its own output directory.

```bash
bash reproduction/run.sh backbone smol
bash reproduction/run.sh train libero-joint/smol/lora/503-r24-ffn24-drop05
bash reproduction/run.sh train libero-joint/smol/dense/503-pi05-state
```

At each validation, the [trainer](reproduction/train.py) measures loss and runs 80 simulator episodes. It tracks the lowest validation loss and highest validation SR separately. At the end it reloads the loss minimum for the 2,000-episode test. See the [run settings](reproduction/trials.json) and [stopping rules](reproduction/README.md#checkpoints-and-stopping).

## License

**Before publication**, you may reproduce and verify the reported experiments. Using the code or protected results to improve model performance or benchmark scores requires prior written permission.

**From publication**, non-commercial improvements and reuse are allowed automatically under the [code license](LICENSE) and [results terms](RESULTS-LICENSE.md). Credit the project and cite the paper when reusing results. Commercial use requires written permission throughout.

The trigger is the first official journal or conference proceedings publication of the project's REI-VLA and Action Expert comparison. A preprint alone does not lift the restriction.

**Author** [@adelardw](https://github.com/adelardw)
