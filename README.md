# REI-VLA: Turn Your VLM into a Robot Policy

REI-VLA uses the same vision-language decoder to predict **eight robot actions at once** or generate **one text token at a time**. It keeps the pretrained weights frozen and trains small LoRA updates, two encoders for robot inputs and a velocity head.

[Demo](#robot-demo) · [Forward pass](#action-forward-pass) · [Quick start](#quick-start) · [Training](#training) · [Inference](#inference) · [Architecture](#architecture) · [Results](#joint-libero-results) · [Latency](#action-latency) · [Reproduction](#reproduction) · [License](#license)

## Robot demo

[![SmolVLM2 controls a simulated arm that puts a ramekin on a cabinet and a bowl on a stove in two episodes.](docs/assets/demo.gif)](docs/assets/demo.mp4)

[Watch both episodes in MP4](docs/assets/demo.mp4) · [Watch a failed attempt](docs/assets/trajectory.mp4)

The policy sees the left camera, the instruction and the robot state. The wrist view on the right is for the viewer. These two selected successes come from an earlier SmolVLM2 run on LangGap at update 8,192. The cabinet clip was the only success in 25 attempts on that task.

## Action forward pass

The decoder runs twice. First it reads the image $I$ and instruction $L$ and saves the keys and values. Then it uses them to predict velocities for all actions at once, given the robot state $s$, noisy actions and time. LoRA is active in both passes.

### Training loss

Mix the demonstrated actions $a$ with Gaussian noise $\epsilon$ at a random time $t$. Train the model to predict the difference $a-\epsilon$.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/training-71d28865-dark.svg">
    <img src="docs/equations/training-f2922739.svg" alt="z_t = (1-t)\epsilon + ta,\\ \mathcal L = \mathrm{MSE}\bigl(v_\theta(I,L,s,z_t,t),\,a-\epsilon\bigr).">
  </picture>
</p>

### One-step inference

Start from noise at $t=0$. With one Euler step, add the predicted velocity to the noise to get the action chunk.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/onestep-dd54ae1d-dark.svg">
    <img src="docs/equations/onestep-8b767aae.svg" alt="\widehat a=\epsilon+v_{\theta}(I,L,s,\epsilon,0).">
  </picture>
</p>

[Inside the decoder](#action-generation) · [LaTeX source](docs/equations/equations.tex)

## Quick start

Install the [pinned packages](requirements.txt) with `python -m pip install -r requirements.txt`. Use a fresh FP32 model on one device with Transformers 4.57.6 and SDPA. The wrapper installs the adapters in place.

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

The other tested models are `Qwen/Qwen3-VL-2B-Instruct` and `fal/paligemma-3b-mix-224`. For a trained adapter, match its backbone revision, processor, rank and normalization statistics.

| Input | Shape for one example | Contents |
|:--|:--|:--|
| `inputs` | Processor output | Image and instruction |
| `state` | `[1, 1, 8]` | Robot state at the time of the frame |
| `actions` | `[1, 8, 7]` | Next eight actions from the same demonstration, used for training |

Supply `state` and `actions` as normalized FP32 tensors on the policy device. Fit the normalization statistics on training frames only, separately for each LIBERO suite. From here, either [train the policy](#training) or [load an adapter](#inference).

## Training

`policy.velocity` samples Gaussian noise and one time per example from $\mathrm{Beta}(1,1.5)$. Gradients flow through both decoder passes.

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

This example illustrates one update at a fixed learning rate. For the primary evaluation, run validation at each scheduled checkpoint and call `save_adapter(policy, 'adapter.pt')` whenever that run reaches a new low in validation loss. Keep test episodes out of checkpoint selection. The [full training commands](#reproduction) include warmup, decay and stopping checks.

## Inference

### Predict a chunk

Start from [Quick start](#quick-start) with the matching trained adapter. The example combines the weights once to speed up action prediction. Omit the `merged_for_inference` line to use the setting from the simulator tests.

```python
load_adapter(policy, 'adapter.pt')
policy.eval()
policy = policy.merged_for_inference(reverse_lora=True)  # once per model

chunk = policy.sample(state, inputs, H=8, steps=1)  # [1, 8, 7]
```

The example sets `H=8, steps=1` to match the evaluation. The method defaults to `H=16, steps=8`. The [one-step prediction](#one-step-inference) is in normalized action units.

The [LIBERO evaluator](reproduction/epochs/worker.py#L104-L113) restores action units using the [training statistics](reproduction/prepare_libero.py#L82-L85). It maps gripper values at or above 0.5 to −1 and lower values to +1, clips commands to [−1, 1] and executes up to six actions before requesting a new chunk.

For the next chunk, read a fresh frame and state. Call `prepare_inputs` again for the new observation and pass the new state to `sample`. The combined weights stay fixed. A changed image, instruction or model invalidates the prefix cache.

### Generate text

```python
answer = plan(policy, processor, image, task)
print(answer)
```

[`plan`](examples/policy.py#L33-L45) asks about the target, a visual cue and the next subgoal. It uses `policy.generate_text` with a separate prompt and cache. Run the two calls sequentially. To condition the next action on the answer, include it in the next instruction.

### How the weights combine

Each [adapted projection](vla_rei0.py#L30-L52) keeps $\mathbf{W}$ frozen and learns $\mathbf{A}$ and $\mathbf{B}$. With dropout disabled and biases omitted, the projection is

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/adapter-a973253d-dark.svg">
    <img src="docs/equations/adapter-43ac8ea2.svg" alt="\mathbf{y} = \mathbf{W}\mathbf{x} + \frac{\alpha}{r}\,\mathbf{B}\bigl(\mathbf{A}\mathbf{x}\bigr).">
  </picture>
</p>

At inference, dropout is off and the reported configuration uses $\alpha=r=24$. Merge the weights once before the first frame. Actions use the merged projection $\mathbf{y}_a$. For text, subtract the adapter contribution to recover the base output $\mathbf{y}_t$ in exact arithmetic.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/merge-dark.svg">
    <img src="docs/equations/merge.svg" alt="\mathbf{W}' = \mathbf{W} + \mathbf{B}\mathbf{A}, \\ \mathbf{y}_{a} = \mathbf{W}'\mathbf{x}, \\ \mathbf{y}_{t} = \mathbf{W}'\mathbf{x} - \mathbf{B}(\mathbf{A}\mathbf{x}) = \mathbf{W}\mathbf{x}.">
  </picture>
</p>

[The code](vla_rei0.py#L54-L69) also folds $\mathbf{B}\mathbf{b}_A+\mathbf{b}_B$ into the bias and subtracts it for text. The merge returns a new policy. Release unused references to the original VLM and optimizer to reclaim memory. Keep the unmerged checkpoint for further training.

## Architecture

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

### Action generation

[![One REI-VLA block during action prefill and decoding. The image and instruction supply the cached keys and values. The velocity head predicts eight velocity vectors.](docs/assets/rei.svg)](docs/assets/rei.svg)

Both passes use the [same decoder weights](vla_rei0.py#L73-L101). A prime marks a LoRA update $W'=W+BA$. The output projection $W_O$ stays frozen. We omit biases and dropout.

#### Prefill — image and instruction

The first layer receives the image and instruction tokens in the backbone's input order.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/prefixinput-7bdbda80-dark.svg">
    <img src="docs/equations/prefixinput-dbb01654.svg" alt="H_P^{(0)}=[E_{\mathrm{image}}(I);\,E_{\mathrm{text}}(L)]">
  </picture>
</p>

**Attention.** In each layer, $H_P$ holds the current prefix states. Normalize them once for all three projections, $X_P=\mathrm{RMSNorm}(H_P)$.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/prefixqkv-843015c5-dark.svg">
    <img src="docs/equations/prefixqkv-7a39ef4b.svg" alt="Q_P=X_P(W'_Q)^\top,\quad K_P=X_P(W'_K)^\top,\quad V_P=X_P(W'_V)^\top.">
  </picture>
</p>

Apply the backbone's query and key normalization where present, then RoPE. The prefix attends to itself using the backbone mask $M_P$. Each head has width $d$.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/prefixattention-22e697f5-dark.svg">
    <img src="docs/equations/prefixattention-3de5140a.svg" alt="\mathrm{Attention}_P=\mathrm{softmax}\!\left(\frac{Q_PK_P^\top}{\sqrt d}+M_P\right)V_P.">
  </picture>
</p>

**Cache.** Save this layer's rotated $K_P$ and unrotated $V_P$ for Decode.

**FFN.** Add the attention output to the prefix states. The normalized result $Y_P$ feeds Gate and Up. Apply the backbone activation $\phi$ to Gate, multiply by Up elementwise ($\odot$), then project back with Down.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/prefixffn-084a6625-dark.svg">
    <img src="docs/equations/prefixffn-bbbcfc54.svg" alt="R_P = H_P+\mathrm{ConcatHeads}(\mathrm{Attention}_P)\,W_O^\top,\\ Y_P = \mathrm{RMSNorm}(R_P),\\ \mathrm{FFN}_P = \left[\phi\!\left(Y_P(W'_{\mathrm{gate}})^\top\right)\odot Y_P(W'_{\mathrm{up}})^\top\right](W'_{\mathrm{down}})^\top,\\ H_P^{\mathrm{out}} = R_P+\mathrm{FFN}_P.">
  </picture>
</p>

The next layer receives $H_P^{\mathrm{out}}$ and builds its own cache.

#### Decode — state and noisy actions

The first layer receives one state token followed by the noisy action tokens. Only the actions receive the time embedding.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/suffixinput-3870b8b8-dark.svg">
    <img src="docs/equations/suffixinput-2dc6ae52.svg" alt="H_U^{(0)}=[E_s(s);\,E_a(z_t)+e(t)]">
  </picture>
</p>

**Attention.** In each layer, $H_U$ holds the current state and action tokens. Their normalized states $X_U=\mathrm{RMSNorm}(H_U)$ supply the new queries, keys and values.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/suffixqkv-f89193b9-dark.svg">
    <img src="docs/equations/suffixqkv-1cb2635a.svg" alt="Q_U=X_U(W'_Q)^\top,\quad K_U=X_U(W'_K)^\top,\quad V_U=X_U(W'_V)^\top.">
  </picture>
</p>

Apply the same normalization and RoPE to the new queries and keys. Stack the cached rows from this layer above the new rows. **Do not rotate the cached keys again.**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/suffixattention-fcb049a5-dark.svg">
    <img src="docs/equations/suffixattention-597c4358.svg" alt="\mathrm{Attention}_U=\mathrm{softmax}\!\left(\frac{Q_U[K_P;K_U]^\top}{\sqrt d}+M_U\right)[V_P;V_U].">
  </picture>
</p>

The mask $M_U$ lets the state read the prefix and itself. Each action can read the prefix, the state and all actions.

**FFN.** The normalized residual $Y_U$ feeds the same Gate, Up and Down projections used in Prefill. Only the state and action rows are updated.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/suffixffn-1fca5bb7-dark.svg">
    <img src="docs/equations/suffixffn-ec8f54f7.svg" alt="R_U = H_U+\mathrm{ConcatHeads}(\mathrm{Attention}_U)\,W_O^\top,\\ Y_U = \mathrm{RMSNorm}(R_U),\\ \mathrm{FFN}_U = \left[\phi\!\left(Y_U(W'_{\mathrm{gate}})^\top\right)\odot Y_U(W'_{\mathrm{up}})^\top\right](W'_{\mathrm{down}})^\top,\\ H_U^{\mathrm{out}} = R_U+\mathrm{FFN}_U.">
  </picture>
</p>

The next layer receives $H_U^{\mathrm{out}}$. After the final normalization, the policy uses the action rows for [velocity prediction](#action-forward-pass).

### Text generation

[![One REI-VLA block during text prefill and decoding. The vocabulary head predicts the first token from the prompt and the next token from each new position.](docs/assets/language.svg)](docs/assets/language.svg)

The image and question form a new prefix. With `use_lora=False`, the default, the decoder uses the base text projections. Prefill predicts the first token. Each subsequent pass feeds back one generated token, appends its key and value at every layer and predicts the next token.

The current query can read the valid prompt and all answer tokens so far. For an eight-slot prompt the first decoding pass has **1 query and 9 keys**. Each later pass adds one key. The robot state and action tokens are absent.

The vocabulary head maps the last hidden state to logits $\boldsymbol{\ell}$. Given the prompt $C$ and $j$ answer tokens, the probability of token $k$ in the vocabulary $\mathcal{V}$ is

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/equations/tokens-dark.svg">
    <img src="docs/equations/tokens.svg" alt="p_{\theta}\!\left(y_{j+1}=k \mid C,y_{1:j}\right) = \frac{\exp(\ell_k)} {\sum_{m\in\mathcal{V}}\exp(\ell_m)} .">
  </picture>
</p>

[Detailed masks and positions](docs/attention.md) · [Numerical check of attention and residuals](tests/check_attention.py)

## Joint LIBERO results

**Test results as of January 1, 2027.** REI-VLA had the higher overall success rate at the same training step. Action Expert (AE) led when we selected each run’s lowest validation loss. AE reached that minimum later in all nine pairs.

We tested each checkpoint on the same 2,000 official starts across 40 familiar tasks using one Euler step. Spatial, Object, Goal and Long each contribute 500 starts. Success rate (SR) is the fraction of episodes in which the simulator goal was met.

| Checkpoint rule | Action Expert | REI-VLA | REI minus AE (pp) | 95% task interval (pp) | REI wins |
|:--|--:|--:|--:|--:|--:|
| Lowest validation loss per run | 67.14% | 61.51% | −5.64 | [−8.82, −2.58] | 2/9 |
| Exactly 114,819 updates | 60.62% | 65.77% | +5.14 | [+1.65, +8.68] | 8/9 |

Each row weights the nine pairs equally. The first uses the original selection rule. We added the second comparison retrospectively at 918,552 examples per policy. The two rules share some checkpoints, giving 31 distinct checkpoints and 62,000 test episodes. The intervals resample paired tasks within suites for the trained checkpoints. Differences use unrounded scores.

### Test success by backbone

Each row averages seeds 401, 503 and 607. FM denotes the flow matching loss defined in [Training](#training).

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

**REI-VLA used merged weights for timing and separate LoRA projections for the simulator tests.** We have not measured full test SR after merging. BF16 rounding can change the outputs.

| Backbone | Action Expert | REI-VLA | AE peak memory | REI peak memory |
|:--|--:|--:|--:|--:|
| SmolVLM2 | 78.12 ms | 73.60 ms | 1.05 GiB | 1.05 GiB |
| Qwen3-VL | 94.41 ms | 91.82 ms | 4.13 GiB | 4.12 GiB |
| PaliGemma | 56.68 ms | 50.38 ms | 5.58 GiB | 5.63 GiB |

Memory covers action prediction. The one-time merge peaked at 1.57, 6.56 and 9.33 GiB respectively. After merging, text decoding took longer and 53 of 60 greedy text sequences matched the original outputs exactly.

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
