# REI-VLA: Turn Your VLM into a Robot Policy

**REI-VLA uses one VLM decoder for continuous actions and text.** It adapts the attention and feed-forward projections with LoRA. A state encoder, an action encoder and a velocity head let the model predict a chunk of robot actions. The original vocabulary head remains available for text.

[Robot demo](#robot-demo) · [Results](#joint-libero-results) · [Architecture](#architecture) · [Forward pass](#a-forward-pass-through-rei-vla) · [Merged inference](#merged-inference) · [Speed and memory](#action-latency) · [Quick start](#quick-start) · [Reproduction](reproduction/README.md)

## Robot demo

[![A simulated robot places the ramekin on the cabinet, then moves a black bowl onto the stove in a second episode. The left panel shows the policy input and the right panel shows the wrist view.](docs/assets/demo.gif)](docs/assets/demo.mp4)

[Watch both episodes in MP4](docs/assets/demo.mp4) · [Watch a failed attempt](docs/assets/trajectory.mp4)

These are two selected successes from an earlier SmolVLM2 run on LangGap at update 8,192. The policy saw the scene camera on the left, the instruction and the robot state. The wrist camera on the right is for viewing only. The first clip was the only success in 25 starts on the cabinet task. The Joint LIBERO results below come from separate evaluations.

## REI-VLA and Action Expert

Both policies use a frozen vision-language backbone and learn a continuous velocity field with flow matching. The difference is where the state and action tokens are processed.

| Policy | Image and instruction | State and noisy actions |
|:--|:--|:--|
| [REI-VLA](vla_rei0.py) | LoRA on Q, K, V and the three FFN projections | The same adapted VLM decoder reads its prefix cache |
| [Action Expert](reproduction/recipe.py) | Frozen VLM produces a key/value cache for every layer | A separate time-conditioned transformer reads those keys and values |

REI-VLA uses rank 24 and alpha 24 for all six projections in every decoder layer. The Action Expert in this comparison is the **DenseAE** class with one dense projection each for Q, K, V and O. Its attention reads the prefix keys after their original rotary transform. Only newly projected queries and keys receive new rotary positions. The [training recipe](reproduction/recipe.py) verifies the dense layers and the frozen backbone.

| Backbone | Action Expert width | Action Expert trainable | REI-VLA trainable |
|:--|--:|--:|--:|
| SmolVLM2-500M | 80 | 11.64 M | 12.31 M |
| Qwen3-VL-2B | 128 | 32.42 M | 24.99 M |
| PaliGemma-3B | 128 | 17.66 M | 29.39 M |

## Joint LIBERO results

**The ranking depends on checkpoint selection.** At the same 114,819 updates, REI-VLA led by 5.14 percentage points. At each run’s minimum validation flow matching loss (FM), Action Expert led by 5.64 points. Action Expert reached its minimum later in all nine pairs.

The comparison covers 18 runs across three backbones and three seeds. Each policy faced the same 2,000 official starts on 40 familiar tasks, with 500 starts each for Spatial, Object, Goal and Long. The simulator used one Euler update, a horizon of eight and six actions per observation. Test success rate (SR) uses the **unmerged** policies.

| Checkpoint rule | Action Expert | REI-VLA | REI minus AE (pp) | 95% task interval (pp) | REI wins |
|---|---:|---:|---:|---:|---:|
| Minimum validation FM over the full run | 67.14% | 61.51% | −5.64 | [−8.82, −2.58] | 2/9 |
| Minimum validation FM through four epochs | 60.62% | 61.51% | +0.88 | [−2.67, +4.39] | 7/9 |
| Exactly 114,819 updates | 60.62% | 65.77% | +5.14 | [+1.65, +8.68] | 8/9 |
| Highest validation SR through four epochs | 60.40% | 65.11% | +4.71 | [+1.52, +8.08] | 8/9 |

The original selection rule used the minimum validation FM for each run. The other three rules revisit the same runs after the first results became available. All four use 34 distinct checkpoints and 68,000 test episodes in total. Each row weights the nine pairs equally. Intervals resample paired tasks within each suite, conditional on the trained checkpoints. Differences use unrounded scores.

### Test success by backbone

Mean SR over seeds 401, 503 and 607. Both policies saw 918,552 examples at the fixed step. The two columns on the right use each policy’s own minimum validation FM across its full run.

| Backbone | AE at 114,819 | REI at 114,819 | AE at min FM | REI at min FM |
|:--|--:|--:|--:|--:|
| SmolVLM2 | 64.33% | 62.23% | 70.87% | 62.23% |
| Qwen3-VL | 59.90% | 69.88% | 66.83% | 62.15% |
| PaliGemma | 57.63% | 65.18% | 63.73% | 60.13% |

<details>
<summary>Training loss, validation loss and test success at all 18 individual minima</summary>

The loss columns use fixed sets of training and validation examples. Each pair shares a backbone, seed and test starts. AE denotes Action Expert and REI denotes REI-VLA.

| Backbone | Seed | AE step | AE train FM | AE val FM | AE test SR | REI step | REI train FM | REI val FM | REI test SR |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| SmolVLM2 | 401 | 143,524 | 0.33093 | 0.39792 | 70.65% | 114,819 | 0.34748 | 0.42254 | 69.15% |
| SmolVLM2 | 503 | 157,876 | 0.32156 | 0.39478 | 74.10% | 114,819 | 0.34549 | 0.42275 | 63.55% |
| SmolVLM2 | 607 | 129,171 | 0.34394 | 0.39469 | 67.85% | 114,819 | 0.34426 | 0.41531 | 54.00% |
| Qwen3-VL | 401 | 157,876 | 0.30839 | 0.39263 | 75.65% | 86,114 | 0.35844 | 0.40942 | 62.95% |
| Qwen3-VL | 503 | 172,228 | 0.30014 | 0.38959 | 67.25% | 86,114 | 0.35395 | 0.41342 | 61.25% |
| Qwen3-VL | 607 | 129,171 | 0.33450 | 0.38941 | 57.60% | 86,114 | 0.35643 | 0.40455 | 62.25% |
| PaliGemma | 401 | 143,524 | 0.32211 | 0.39813 | 65.95% | 86,114 | 0.36383 | 0.42669 | 60.55% |
| PaliGemma | 503 | 143,524 | 0.32488 | 0.39421 | 67.90% | 114,819 | 0.30892 | 0.43799 | 61.30% |
| PaliGemma | 607 | 114,819 | 0.34191 | 0.39462 | 57.35% | 100,467 | 0.33049 | 0.42517 | 58.55% |

[Full loss histories](results/joint-libero/followup/history.csv) · [Per-seed test scores at both budgets](results/joint-libero/followup/pairs.csv) · [Selection by validation SR](results/joint-libero/final/best_val_sr.csv)

</details>

The training recipes differ. Action Expert used a peak learning rate of 2.5e-5 with 45,927 warmup updates. REI-VLA used 7e-5 with 34,446 warmup updates. REI-VLA used no LoRA dropout for seed 401 and 5% for 503 and 607. These results compare complete recipes. They cannot isolate the effect of decoder choice.

### Changes to the scene and instruction

A separate LIBERO-Object evaluation used 100 fresh scenes, four conditions and six policies at seed 503 and step 114,819. Each column averages three backbones. The 2,400 episodes are separate from the official tests.

| Condition | Action Expert SR | REI-VLA SR |
|:--|--:|--:|
| Fresh scene | 71.67% | 87.67% |
| Move the target by 5 cm | 4.67% | 15.67% |
| Move a distractor by 5 cm | 69.00% | 84.00% |
| Keep the first image and request another product | 6.33% | 14.00% |

Both policies were sensitive to target placement and often failed to follow a changed instruction. These tests cover familiar objects in simulation. [Paired scene protocol and first-grasp results](results/joint-libero/final/README.md#scene-changes)

## Reproduce the Joint LIBERO comparison

From the repository root, run the following with Python 3.11 and NumPy. The commands use the saved measurements and need no GPU or model weights.

```bash
bash reproduction/run.sh verify
bash reproduction/run.sh followup
bash reproduction/run.sh final_checks
bash reproduction/run.sh publication
```

[Training and replay instructions](reproduction/README.md) · [All nine pairs](results/joint-libero/followup/README.md) · [Selection analysis and offline chart](results/joint-libero/publication/README.md) · [Validation, scene and timing records](results/joint-libero/final/README.md)

## Using REI-VLA

Start with a fresh VLM and an adapter trained for that exact backbone. The example uses the merged action path with Reverse LoRA for text. The [quick start](#quick-start) shows how to prepare the inputs and train an adapter.

```python
from vla_rei0 import VLARei0
from examples.policy import load_adapter

# Start with a fresh FP32 VLM. Use the rank and alpha of the trained adapter.
# inputs and text_inputs are separate processor outputs for actions and text.
policy = VLARei0.from_vlm(vlm, dict(r=24, alpha=24))
load_adapter(policy, 'adapter.pt')
policy = policy.eval().merged_for_inference(reverse_lora=True)
# state is normalized, with shape [B, K, 8] on the model device.

actions = policy.sample(state, inputs, H=8, steps=1)

tokens = policy.generate_text(
    text_inputs,
    max_new_tokens=48,
    use_lora=False,
)
```

## Architecture

REI-VLA uses the VLM’s own decoder for actions and text. Each diagram follows the same layer through prefill and decoding, using eight prompt positions as an example. The two calls build separate caches.

**Action prefill uses LoRA on Q, K, V and the three FFN projections.** Each layer caches the rotated keys and the values for the image and instruction. Its adapted FFN then produces the residual update for the next layer. Every Euler step uses the same adapters on the state and noisy action tokens. The diagrams show the unmerged policy. Its default text path uses the original projections for both prefill and token decoding. The [merged configuration](#merged-inference) uses an inverse correction for text.

[Action generation](#action-generation) · [Text generation](#text-generation) · Click either diagram to open it at full size.

### Action generation

[![The decoder applies low-rank updates to the prompt queries, keys and values. At each Euler step, each layer reads its own rotated prompt keys and unrotated values. The velocity head updates all eight actions together.](docs/assets/rei.svg)](docs/assets/rei.svg)

### Text generation

[![Text generation using the base projections or their Reverse LoRA approximation. Prefill produces the first token. Each decoding step extends the cache by one position.](docs/assets/language.svg)](docs/assets/language.svg)

## A forward pass through REI-VLA

One **decoder pass** sends a batch of new positions through all $L$ transformer layers. The wrapper calls the same decoder with different inputs, masks and output heads. The action and text calls run sequentially. They share model weights and build separate caches.

| Call | First pass | Later passes | Head |
|:--|:--|:--|:--|
| `sample(..., steps=N)` | Encode image + instruction, save K/V | $N$ passes over state + noisy actions | Velocity for all 8 actions |
| `generate_text(..., use_lora=False)` | Encode image + question, predict token 1 | One new token per pass with cached history | Vocabulary logits |

### Actions · one prefix pass and N updates

[`predict_velocity()`](vla_rei0.py#L201-L255) passes **two separate inputs** to the decoder. `inputs_embeds` contains the state and noisy actions. `past_key_values` carries the image and instruction. Each layer projects its nine current hidden states into Q, K and V. Only K and V get extra rows from the cache. An action query can therefore read the instruction without running the image or text tokens through that layer again.

1. **Read the scene once.** `prefix()` calls the multimodal VLM with attention and FFN adapters enabled. The vision encoder and text embeddings form prefix $P$. Every decoder layer saves its own keys and values for $P$. The language head is idle.
2. **Form nine new positions.** The state MLP projects one robot state. The action MLP projects eight noisy actions. Add the time embedding only to the actions. Stack the state first, then the eight action tokens.
3. **Run the decoder on those nine positions.** In layer $\ell$, their queries read the saved prefix K/V from layer $\ell$ and the nine current K/V. Only the nine updated hidden states go to layer $\ell+1$. The adapted FFN processes each of these positions.
4. **Update the chunk.** After the final norm, `vel_head` projects all nine positions. Only the last eight outputs are kept. One Euler step updates all eight actions together. The next step discards the previous suffix K/V and starts from the same prefix cache.

For `H=8, steps=1` this costs **one multimodal pass and one nine-position decoder pass**. The first call does not produce text. A generated plan is never inserted into `sample()` automatically.

### Text · one token at a time

With `use_lora=False`, the unmerged model uses the original projections. Reverse LoRA approximates those projections throughout text generation. The last hidden state of the input predicts the first answer token. To get the second token, the decoder processes only the first token with the cached input. The image is encoded once for this call. No robot state, action noise, time vector or velocity head enters language generation.

For ordinary cached greedy decoding, three output tokens take three decoder passes. Asking for an action chunk with one Euler step **and** three text tokens takes five decoder passes in this implementation. Two include vision encoding.

### Inside the transformer block

The block is the same in all passes. What changes is the set of current tokens, which saved K/V are available, the attention mask and whether LoRA is enabled.

#### Queries, keys and values

Take the second action in the chunk. Its hidden vector $h_i$ has width $D$. That layer computes $x_i = \mathrm{RMSNorm}(h_i)$ and sends the **same vector** through three different projections. The state and the other seven actions use the same projections. Stacking the nine normalized rows gives U in the diagram. In later layers these rows already carry information from the prompt.

```python
normalized = layer.input_layernorm(h)
attn = layer.self_attn
q = attn.q_proj(normalized)
k = attn.k_proj(normalized)
v = attn.v_proj(normalized)
```

These are the projections before splitting into heads and applying rotary positions. Each projection already includes its own LoRA branch when enabled.

**Which tokens supply the rows?** During action decoding the state supplies one query and the eight actions supply eight more. The prefix supplies only cached keys and values. With eight prefix slots the score matrix has nine rows and seventeen columns per head. The first text decoding step uses just the first answer token to predict the second, giving one row and nine columns.

| Tensor | What it does | Meaning for a noisy action token |
|:--|:--|:--|
| $Q$ · queries | One query per token being updated | Which context is relevant to this action? |
| $K$ · keys | One key per visible or masked position | How well does each position match the query? |
| $V$ · values | One value per key | What information does that position contribute? |

The projections Q, K, V, Gate, Up and Down each have their own weights. For a projection $F$, the [LoRA layer](vla_rei0.py) computes

$$
f_F(x) = W_F x + b_F + \lambda\frac{\alpha}{r}\left[B_F(A_F x+b_{A,F})+b_{B,F}\right].
$$

The base weights are frozen. The LoRA matrices have inner dimension $r=24$ and $\alpha=24$ in the main example. For the unmerged policy, $\lambda=1$ for the action prefix and every suffix evaluation. For text, $\lambda=0$ by default. In the diagrams, W, A and B denote linear layers including their biases. A missing base bias is zero. Both LoRA layers in `LoRAE` have their own biases even when the base projection has none.

For one query head and its corresponding key/value head of width $d$, let $N_Q,N_K$ be the backbone's query and key norms, or the identity when absent. $R_i$ is the rotary transform at the token's native position. For clarity, $q_i,k_i,v_i$ below are column vectors and the rows of $Q,K,V$ are their transposes.

$$
q_i=R_i N_Q(f_Q(x_i)),\qquad k_i=R_i N_K(f_K(x_i)),\qquad v_i=f_V(x_i).
$$

For query $i$, attention scores each key $j$ and forms a weighted average of its values.

$$
w_{ij}=\mathrm{softmax}_j\left(\frac{q_i^\top k_j}{\sqrt d}+M_{ij}\right),\qquad o_i=\sum_j w_{ij} v_j.
$$

The scale sometimes written $\gamma$ is **$1/\sqrt d$**, with $d$ the width of one head. For $d=64$ the dot product is divided by 8. This keeps the logits from growing with head width. The mask $M$ adds 0 for an allowed key and $-\infty$ for a blocked key. For example, two equal scores on allowed keys and one blocked score give weights $(0.5,0.5,0)$.

#### From attention to the next layer

Concatenate the head outputs along the feature axis and apply the original output projection. With $X$ the input to this block, the two residual additions are

$$
G=X+\mathrm{OutProj}(\mathrm{ConcatHeads}(Y)),\quad R=\mathrm{RMSNorm}(G).
$$

$$
X_{\mathrm{next}}=G+\mathrm{Down}\left(\phi(\mathrm{Gate}(R))\odot\mathrm{Up}(R)\right).
$$

Here $\phi$ is the backbone's activation and $\odot$ multiplies matching channels. Gate, Up and Down each use the same adapter equation with separate learned weights. The gated FFN acts on each position separately. $X_{\mathrm{next}}$ goes into the next block. After the last block, the action path projects all normalized suffix states and keeps the last eight outputs. The text path feeds the last language state to the LM head.

### Action attention and flow integration

The image and instruction form prefix $P$. `prefix()` runs the VLM once and stores each layer's $K_P,V_P$. Prefix keys have already been rotated. The state $s$ and noisy actions $z_t$ enter as **continuous embeddings**. The first suffix layer receives

$$
S=f_s(s),\qquad Z_t=f_a(z_t)+e(t),\qquad U_t=[S;Z_t].
$$

The two encoders are separate MLPs. The same sinusoidal time embedding $e(t)$ is added to each action. With one state and eight actions, $U_t$ has nine tokens. Semicolons stack tokens in sequence order. At every layer the new queries read that layer's prefix and the current suffix together.

$$
Y_U=\mathrm{softmax}\left(\frac{Q_U[K_P;K_U]^\top}{\sqrt d}+M_U\right)[V_P;V_U].
$$

If the prefix has $p$ slots, each head computes a $9\times(p+9)$ score matrix. The decoder applies its usual output projection, residuals and FFN. Let $h_Z$ denote the **last eight** final hidden states. The policy keeps the velocity predictions for these action positions. With $N$ Euler steps and $t_n=n/N$,

$$
z_0\sim\mathcal N(0,I),\qquad v_n=\mathrm{Linear}(h_Z),\qquad z_{n+1}=z_n+\frac{v_n}{N}.
$$

The result $z_N$ is a normalized $8\times7$ action chunk in this example. Each iteration starts from the same prefix cache. Keys and values of the previous noisy chunk are discarded.

### Text attention and the vocabulary head

Let $C$ be the image and processor-formatted question. After $j$ answer tokens the visible history is $T_j=[C;y_1;\ldots;y_j]$. For the unmerged model with `use_lora=False`, both the initial pass over $C$ and every decoding step use the original attention and FFN projections. This call has its **own** $K,V$. Write $Q_{\mathrm{last}}$ for the final query row of shape $1\times d$.

$$
Y_{\mathrm{last}}=\mathrm{softmax}\left(\frac{Q_{\mathrm{last}} K_{T_j}^\top}{\sqrt d}+m_{\mathrm{last}}\right)V_{T_j}.
$$

This is the last row of one head's attention. After the decoder's remaining operations, the vocabulary head converts the last final hidden state $h_{\mathrm{last}}$ into next-token probabilities.

$$
p(y_{j+1}\mid C,y_{1:j})=\mathrm{softmax}\left(\mathrm{LMHead}(h_{\mathrm{last}})\right).
$$

The first prediction comes from the last input position. Each new token extends the cache by one position. Attention softmax runs over **positions**. The final softmax runs over **vocabulary entries**. No state or noisy action tokens enter this call.

### A measured example

These are per-head score shapes from [the CPU test](tests/check_attention.py), with eight input slots, including padding. Each row of the table is a separate call. The dimensions are query count × key count.

| Call | Decoder pass 1 | Decoder pass 2 | Decoder pass 3 |
|:--|:--|:--|:--|
| Two Euler steps | 8 × 8 · save prefix | 9 × 17 · update chunk | 9 × 17 · update again |
| Three text tokens | 8 × 8 · predict first | 1 × 9 · predict second | 1 × 10 · predict third |

The action cache returns to eight prefix slots before every update. The text cache grows by one slot when a generated token is fed back.

### Which tokens can read each other?

| Query | Valid image and instruction | State tokens | Noisy actions | Generated text |
|:--|:--|:--|:--|:--|
| State $S$ | All | All | Blocked | Absent |
| Noisy action $Z_i$ | All | All | **All**, including later indices | Absent |
| Answer token $y_i$ | All | Absent | Absent | $y_1$ through $y_i$ |

Padding is always hidden as a key. The prefix is computed before the suffix, so it cannot read the suffix. SmolVLM2 and Qwen3-VL use causal prefix attention in these tests. PaliGemma allows input tokens to read one another during inference. Generated text remains autoregressive.

[Full masks, shapes, positions and flow training](docs/attention.md) · [Numerical check of both formulas](tests/check_attention.py)

## Merged inference

Load the trained adapter first. Merge **once**, before the first prefill. Keep the unmerged policy for further training. For deployment, release unused references to the original policy and VLM to avoid retaining their weights.

| Configuration | Actions | Text with `use_lora=False` |
|---|---|---|
| `policy.eval()` | Separate LoRA branches | Original projections |
| `policy.eval().merged_for_inference()` | Merged projections | Retains original projections separately |
| `policy.eval().merged_for_inference(reverse_lora=True)` | Merged projections | Subtracts the LoRA update from merged projections |

For each attention and FFN projection, let $s=\alpha/r$. The merge computes $W'=W+sBA$ and $b'=b+s(Bb_A+b_B)$. Reverse LoRA subtracts the adapter contribution on the text path. BF16 rounding can change generated text.

The following example starts with an **already merged** policy and reuses an unchanged observation.

```python
prefix = policy.prepare_prefix(inputs)
actions = policy.sample_from_prefix(state, prefix, H=8, steps=1)
```

Recompute the prefix whenever the image or instruction changes. Reuse it only for unchanged inputs.

### Action latency

We measured both policies on an otherwise idle RTX 5090 at seed 503 and step 114,819. Each row uses a fresh process, batch size one and 30 timed calls on ten observations. The full median includes prefill and one Euler update with prepared inputs. Prefill and cached decoding were timed separately. Peak memory covers action prediction.

| Backbone | Policy | Full (ms) | Prefill (ms) | Cached (ms) | Peak (GiB) | Next text token (ms) |
| :-- | :-- | --: | --: | --: | --: | --: |
| SmolVLM2 | Action Expert | 78.12 | 41.06 | 34.30 | 1.05 | 24.80 |
| SmolVLM2 | REI-VLA | 132.75 | 70.19 | 59.96 | 1.05 | 25.62 |
| SmolVLM2 | REI-VLA · Reverse LoRA | 73.60 | 40.64 | 30.01 | 1.05 | 51.61 |
| Qwen3-VL | Action Expert | 94.41 | 58.89 | 33.51 | 4.13 | 29.60 |
| Qwen3-VL | REI-VLA | 143.11 | 83.35 | 58.40 | 4.12 | 29.70 |
| Qwen3-VL | REI-VLA · Reverse LoRA | 91.82 | 57.15 | 32.69 | 4.12 | 51.59 |
| PaliGemma | Action Expert | 56.68 | 34.22 | 21.15 | 5.58 | 18.00 |
| PaliGemma | REI-VLA | 83.54 | 48.13 | 34.63 | 5.64 | 17.05 |
| PaliGemma | REI-VLA · Reverse LoRA | 50.38 | 31.56 | 18.06 | 5.63 | 31.76 |

Reverse LoRA reduced action latency relative to unmerged REI-VLA on all three backbones. Text decoding took longer. The one-time merge peaked at 1.57, 6.56 and 9.33 GiB respectively. The [complete profiles](results/joint-libero/final/isolated.csv) include p95 latency and the option that retains the original projections.

With Reverse LoRA, 53 of 60 [greedy text sequences](results/joint-libero/publication/isolated_text.csv) matched the unmerged model exactly. This measures token agreement. Assessing answer quality requires a separate evaluation. BF16 rounding also changed some action outputs. The rollout scores above apply to the unmerged models only.

## Quick start

Use Python 3.11–3.13 and the pinned Transformers version. The tests use random, small multimodal configurations on CPU and need no pretrained weights.

```bash
python -m pip install -r requirements.txt
python -m tests.check_models
python -m tests.check_attention
PYTHONPATH=. python tests/check_merge.py
python -m tests.check_schedule
```

The text demo loads a pretrained model from the Hugging Face Hub on first use. Supply your own RGB observation.

```bash
python -m examples.plan frame.jpg "Place the light-colored bowl on the stove."
```

### Adapt a model

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from vla_rei0 import VLARei0
from examples.policy import prepare_inputs, plan, train_step, save_adapter, load_adapter

name = 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct'
processor = AutoProcessor.from_pretrained(name)
vlm = AutoModelForImageTextToText.from_pretrained(name, attn_implementation='sdpa')
policy = VLARei0.from_vlm(vlm, dict(r=24, alpha=24), state_dim=8, action_dim=7)
image = Image.open('frame.jpg').convert('RGB')
task = 'Place the light-colored bowl on the stove.'
inputs = prepare_inputs(policy, processor, image, task)
print(plan(policy, processor, image, task))
```

The other experiment IDs are `Qwen/Qwen3-VL-2B-Instruct` and `fal/paligemma-3b-mix-224`. Use a fresh full conditional-generation model per policy. The wrapper modifies its attention and FFN projections in place. Move the VLM to the target device before construction. For actions alone the original constructor accepts the inner VLM, its decoder name and hidden size. For a new backbone check decoder access, projections, hidden width, image formatting, KV layout, mask support and position handling first.

### Train or load the adapter

The example below uses FP32. For mixed precision, load the backbone with `dtype=torch.bfloat16` before constructing the policy and use BF16 autocast during the forward pass. SmolVLM2 needs matching image and text embedding dtypes when it combines the inputs. Loading the base in FP32 and switching only the autocast dtype caused a mismatch in CPU tests.

```python
from examples.schedule import learning_rate

# Seed-401 REI-VLA learning-rate schedule. One batch per update.
total_steps = 229_637
warmup_steps = 34_446
optimizer = torch.optim.AdamW(
    [p for p in policy.parameters() if p.requires_grad], lr=0.0
)
# Each batch supplies model inputs and normalized demonstrations.
# state is [B, 8] or [B, K, 8]. actions is [B, 8, 7].
for step, (inputs, state, actions) in enumerate(train_loader, start=1):
    lr = learning_rate(step, total_steps, warmup_steps, 7e-5, 1e-6)
    for group in optimizer.param_groups:
        group['lr'] = lr
    loss = train_step(policy, optimizer, inputs, state, actions)
    if step == total_steps:
        break
save_adapter(policy, 'adapter.pt')
```

The generic `train_loader` example expects batches across epochs. For the Joint LIBERO study, use the [complete loader](reproduction/full/batches.py) and [training commands](reproduction/README.md). Fit normalization statistics on the training split and keep the same units, state order, action convention, base revision, LoRA scale and processor settings at inference. The adapter file contains trainable tensors only.

This minimal loop illustrates the learning-rate schedule and saves the last adapter. The schedule spans 229,637 updates, with 15% linear warmup followed by cosine decay. The reported experiments used separate validation and stopping logic. To follow the primary selection rule, save the adapter whenever validation FM reaches a new minimum for that run and evaluate that checkpoint on the test set. Keep test episodes out of selection. With gradient accumulation, set the rate once per optimizer update. To resume, restore the model, AdamW state and completed update count, then compute the rate for the next update.

```python
load_adapter(policy, 'adapter.pt')
policy = policy.eval().merged_for_inference(reverse_lora=True)
inputs = prepare_inputs(policy, processor, image, task)
chunk = policy.sample(normalized_state[:, None], inputs, H=8, steps=1)  # [B, 8, 7]
```

The output is normalized. Apply the training action scale and mean for offline evaluation. This research code contains no robot control loop.

### Ask the VLM for a plan

`policy.generate_text(inputs, max_new_tokens=48, do_sample=False)` accepts a processor-formatted **text** prompt and returns only new token IDs. [The example](examples/policy.py) uses the appropriate chat template or PaliGemma task format and decodes the answer. It asks for the target, a visible cue and the next subgoal.

Before merging, the default text path shares the frozen weights with the action path. It has its own module structure and cache, so generation never toggles action adapters. Use `use_lora=True` to test the adapted language path. Calls on one instance must be serialized. A plan is an optional language output. To condition actions on it, include the plan explicitly in the instruction, rebuild the image–instruction inputs and evaluate that format separately.

## Scope of this release

- The LoRA output layer starts with zero weights and bias. Loading trained tensors replaces both.
- The examples set `H=8, steps=1` explicitly. The original `sample` defaults are `H=16, steps=8`.
- The action code targets Transformers 4.57.6 with SDPA on one device. Use the [pinned environment](reproduction/README.md).
- [Tests](tests/check_models.py) cover masking, prefix reuse, native attention agreement, gradients and independent text generation.

**Author** [@adelardw](https://github.com/adelardw)
