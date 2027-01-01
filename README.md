# REI-VLA: Turn Your VLM into a Robot Policy

REI-VLA uses the same vision-language decoder to predict **eight robot actions at once** or generate **one text token at a time**. It keeps the pretrained weights frozen and trains small LoRA updates, two encoders for robot inputs and a velocity head.

[Demo](#robot-demo) · [Quick start](#quick-start) · [Training](#training) · [Inference](#inference) · [Architecture](#architecture) · [Results](#joint-libero-results) · [Latency](#action-latency) · [Reproduction](#reproduction) · [License](#license)

## Robot demo

[![SmolVLM2 controls a simulated arm that puts a ramekin on a cabinet and a bowl on a stove in two episodes.](docs/assets/demo.gif)](docs/assets/demo.mp4)

[Watch both episodes in MP4](docs/assets/demo.mp4) · [Watch a failed attempt](docs/assets/trajectory.mp4)

The policy sees the left camera, the instruction and the robot state. The wrist view on the right is for the viewer. These two selected successes come from an earlier SmolVLM2 run on LangGap at update 8,192. The cabinet clip was the only success in 25 attempts on that task.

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

### What the policy learns

Let $a$ be a normalized chunk of eight consecutive actions. Draw independent standard Gaussian noise $\epsilon$ of the same shape and one time $t$ from a Beta distribution with parameters $1$ and $1.5$. The same time applies to all eight actions.

$$
z_t=(1-t)\epsilon+ta,\qquad v^*=a-\epsilon.
$$

At $t=0$ the input is pure noise. At $t=1$ it is the recorded chunk. The target $v^*$ points from the noise to that chunk. Given the image $I$, instruction $L$ and robot state $s$, the policy predicts

$$
\hat v=v_\theta(I,L,s,z_t,t).
$$

In a batch of $B$ examples, $b$ indexes the example, $i$ the action and $j$ its coordinate. There are $8\times7=56$ predictions per example. The [flow matching loss](reproduction/full/loss.py#L13-L22) gives each coordinate equal weight.

$$
\mathcal{L}_{\mathrm{FM}}=
\frac{1}{56B}
\sum_{b=1}^{B}\sum_{i=1}^{8}\sum_{j=1}^{7}
\left(\hat v_{bij}-v^*_{bij}\right)^2.
$$

### One optimizer update

[`policy.velocity`](vla_rei0.py#L170-L182) samples the noise and time internally. It returns the prediction and target in that order. Gradients flow through the cached image and instruction keys and values to the adapters.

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

The example sets `H=8, steps=1` to match the evaluation. The method defaults to `H=16, steps=8`. With one Euler step, the model starts at $t=0$ and adds the predicted velocity to the initial noise. Apply the training scale $\sigma_a$ and offset $\mu_a$ to each output coordinate to recover action units.

$$
\hat a=\epsilon+v_\theta(I,L,s,\epsilon,0),
\qquad a_{\mathrm{env}}=\sigma_a\odot\hat a+\mu_a.
$$

The LIBERO evaluator executes the first six actions, then reads a new frame and state. Call `prepare_inputs` again for the new observation and pass the new state to `sample`. The combined weights stay fixed. A changed image, instruction or model invalidates the prefix cache.

### Generate text

```python
answer = plan(policy, processor, image, task)
print(answer)
```

[`plan`](examples/policy.py#L33-L45) asks about the target, a visual cue and the next subgoal. It uses `policy.generate_text` with a separate prompt and cache. Run the two calls sequentially. To condition the next action on the answer, include it in the next instruction.

### How the weights combine

Each [adapted projection](vla_rei0.py#L30-L52) keeps $W$ frozen and learns two matrices $A$ and $B$. The rank $r$ and scale parameter $\alpha$ are both 24, so $\alpha/r=1$. During training, $\tilde{x}$ is the adapter input after dropout. The frozen projection always receives $x$. Omitting biases, the projection computes

$$
y=Wx+\frac{\alpha}{r}B(A\tilde{x}).
$$

At inference, dropout is off. Compute the product $BA$ once before the first frame.

$$
W'=W+BA,\qquad y_{\mathrm{action}}=W'x.
$$

For text, subtract the adapter contribution from the same projection. In exact arithmetic this recovers the original output without keeping a second copy of $W$.

$$
y_{\mathrm{text}}=W'x-B(Ax)=Wx.
$$

[The code](vla_rei0.py#L54-L69) also folds $B b_A+b_B$ into the bias and subtracts it for text. The merge returns a new policy. Release unused references to the original VLM and optimizer to reclaim memory. Keep the unmerged checkpoint for further training.

## Architecture

### REI-VLA and Action Expert

Both policies train on the same continuous velocity target. They differ in which transformer processes the state and action tokens.

| Policy | Image and instruction | State and noisy actions |
|:--|:--|:--|
| [REI-VLA](vla_rei0.py) | Adapted VLM decoder builds the prefix cache | The same decoder reads its own cache |
| [Action Expert](reproduction/recipe.py) | Frozen VLM builds the prefix cache | A separate time-conditioned transformer reads the VLM cache |

REI-VLA trains LoRA on Q, K, V and the three feed-forward projections Gate, Up and Down in every layer. The adapters are active during **both action prefill and action decoding**. Their output weights and biases start at zero. The baseline uses [`DenseAE`](alternating_reivla.py#L299), with one dense linear layer for each of Q, K, V and O in every expert block.

| Backbone | Expert width | Action Expert trainable | REI-VLA trainable |
|:--|--:|--:|--:|
| SmolVLM2-500M | 80 | 11.64 M | 12.31 M |
| Qwen3-VL-2B | 128 | 32.42 M | 24.99 M |
| PaliGemma-3B | 128 | 17.66 M | 29.39 M |

### Inside one decoder block

Each layer updates only the tokens supplied in the current pass. Let $h_i$ be the incoming hidden vector for token $i$ and $x_i=\mathrm{RMSNorm}(h_i)$ its normalized input. The layer projects that vector three ways. For one attention head, the result is

$$
q_i=R_i N_Q(f_Q(x_i)),\qquad
k_i=R_i N_K(f_K(x_i)),\qquad
v_i=f_V(x_i).
$$

Here $f_Q,f_K,f_V$ are the query, key and value projections for the current path. $N_Q,N_K$ apply the backbone’s optional per-head normalization. The rotary transform $R_i$ acts on queries and keys. **Cached keys already include their rotation.** Values are never rotated.

For a query $i$, let $J_i$ contain the positions it can read. A head of width $d$ assigns each visible key a weight and uses it to combine values.

$$
s_{ij}=\frac{q_i^\top k_j}{\sqrt d},\qquad
w_{ij}=\frac{e^{s_{ij}}}{\sum_{k\in J_i}e^{s_{ik}}},\qquad
o_i=\sum_{j\in J_i}w_{ij}v_j.
$$

The block concatenates the head outputs for token $i$ into $o$. The output projection $f_O$ and the gated feed-forward network each add a residual.

$$
g=h_i+f_O(o),\qquad u=\mathrm{RMSNorm}(g),
$$

$$
h'_i=g+f_{\mathrm{down}}\left(
\phi(f_{\mathrm{gate}}(u))\odot f_{\mathrm{up}}(u)\right).
$$

The activation $\phi$ comes from the backbone. The product $\odot$ multiplies corresponding channels. The next block receives $h'_i$ at each current position.

### Action generation

[![One REI-VLA block during action prefill and decoding. The image and instruction supply the cached keys and values. The velocity head predicts eight velocity vectors.](docs/assets/rei.svg)](docs/assets/rei.svg)

1. **Prefill.** Encode the image and instruction as a prefix $P$. Each layer uses its adapted projections and saves its own rotated keys $K_P$ and unrotated values $V_P$.
2. **Decode.** [`predict_velocity`](vla_rei0.py#L204-L258) receives the cache and nine new tokens. The first is the encoded robot state. The remaining eight are encoded noisy actions, each with the same time embedding $e(t)$.
3. **Read out velocities.** After the final normalization, `vel_head` maps each hidden vector to seven coordinates. The policy keeps the last eight rows and discards the state row.

The prefix supplies no new queries during decoding. Each layer projects its nine current hidden states $U$ and stacks the new keys and values below the cached rows.

$$
Q=Q_U,\qquad K=[K_P;K_U],\qquad V=[V_P;V_U].
$$

| Query | Visible keys |
|:--|:--|
| State | Valid prefix positions and the state itself |
| Any noisy action | Valid prefix positions, the state and all eight noisy actions |

With eight prefix slots, the score matrix has **9 rows and 17 columns** per head. A further Euler step reuses the same prefix and replaces all nine current tokens. The cache never accumulates old actions.

### Text generation

[![One REI-VLA block during text prefill and decoding. The vocabulary head predicts the first token from the prompt and the next token from each new position.](docs/assets/language.svg)](docs/assets/language.svg)

The image and question form a new prefix. With `use_lora=False`, the default, the decoder uses the base text projections. Prefill predicts the first token. Each subsequent pass feeds back one generated token, appends its key and value at every layer and predicts the next token.

The current query can read the valid prompt and all answer tokens so far. For an eight-slot prompt the first decoding pass has **1 query and 9 keys**. Each later pass adds one key. The robot state and action tokens are absent.

The vocabulary head maps the last hidden vector to logits $\ell$. After $j$ answer tokens, the probability of token $k$ is

$$
p(y_{j+1}=k\mid P,y_1,\ldots,y_j)
=\frac{e^{\ell_k}}{\sum_m e^{\ell_m}}.
$$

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
