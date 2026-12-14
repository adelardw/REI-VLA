# REI-VLA: Turn Your VLM into a Robot Policy

**One decoder for language and continuous actions.** REI-VLA adapts the vision-language model you already have. A robot state and a noisy action chunk become extra tokens. The VLM's own decoder turns them into a velocity field. Its original language head stays available for questions and short plans.

[Demo](#demo) · [Architecture](#architecture) · [Forward pass](#a-forward-pass-through-rei-vla) · [Equations](docs/attention.md) · [Results](docs/results.md) · [More measurements](docs/supplement.md) · [Data](results/README.md) · [Failure replay](docs/assets/trajectory.mp4) · [По-русски](docs/ru.md)

```python
policy = VLARei0(vlm, dict(r=8, alpha=8))

actions = policy.sample(state, inputs, H=8, steps=1)

tokens = policy.generate_text(
    text_inputs,
    max_new_tokens=48,
    use_lora=False,
)
```

The wrapper adds **1.70M–3.48M trainable parameters** in the three eight-state configurations below. It needs action training or a compatible checkpoint before it can predict useful actions. This repository ships code and measurements. Weights and datasets are separate.

## Demo

[![SmolVLM2 puts the ramekin on the cabinet, then moves a black bowl onto the stove in a second episode. The scene and wrist cameras are shown side by side.](docs/assets/demo.gif)](docs/assets/demo.mp4)

[Watch both episodes in MP4](docs/assets/demo.mp4) · [Test scores](docs/results.md#ramekin-on-the-cabinet) · [Failure replay](#what-went-wrong)

Two **selected successful rollouts** from the LangGap object-control test, replayed with SmolVLM2-500M at update 8,192. The policy saw the scene camera on the left, the instruction and robot state. The wrist camera on the right is for viewing only.

| Instruction | Task / start | Steps to success |
|:--|:--|--:|
| Place the ramekin on the cabinet. | 47 / 46 · held-out combination | 61 |
| Place the black bowl between the plate and the ramekin on the stove. | 43 / 26 · familiar task | 41 |

The cabinet episode was the **only success in 25 starts** for this policy on that task. Both replays reached the simulator goal at the same step as the original test. We rendered both cameras from the recorded simulator states at 20 Hz and held each final frame for 0.8 seconds. These are the same two starts already counted in the results.

## Architecture

REI-VLA uses the VLM’s own decoder for actions and text. Each diagram follows the same layer through prefill and decoding, using eight prompt positions as an example. The two calls build separate caches.

**Action prefill uses LoRA on Q, K and V.** The decoder applies those adapters to the image and instruction before it saves each layer’s keys and values. Every Euler step uses the same adapters on the state and noisy action tokens. By default, `generate_text()` disables LoRA before its own prefill and keeps it off through token decoding.

[Action generation](#action-generation) · [Text generation](#text-generation) · Click either diagram to open it at full size.

### Action generation

[![The decoder applies low-rank updates to the prompt queries, keys and values. At each Euler step, each layer reads its own rotated prompt keys and unrotated values. The velocity head updates all eight actions together.](docs/assets/rei.svg)](docs/assets/rei.svg)

### Text generation

[![Text generation with LoRA off during prefill and decoding. Prefill produces the first token. Each decoding step extends the cache by one position.](docs/assets/language.svg)](docs/assets/language.svg)

## A forward pass through REI-VLA

One **decoder pass** sends a batch of new positions through all $L$ transformer layers. The wrapper calls the same decoder with different inputs, masks and output heads. The two Python calls above run sequentially. They share model weights and build separate caches.

| Call | First pass | Later passes | Head |
|:--|:--|:--|:--|
| `sample(..., steps=N)` | Encode image + instruction, save K/V | $N$ passes over state + noisy actions | Velocity for all 8 actions |
| `generate_text(..., use_lora=False)` | Encode image + question, predict token 1 | One new token per pass with cached history | Vocabulary logits |

### Actions · one prefix pass and N updates

[`predict_velocity()`](vla_rei0.py#L100-L120) passes **two separate inputs** to the decoder. `inputs_embeds` contains the state and noisy actions. `past_key_values` carries the image and instruction. Each layer projects its nine current hidden states into Q, K and V. Only K and V get extra rows from the cache. An action query can therefore read the instruction without running the image or text tokens through that layer again.

1. **Read the scene once.** `prefix()` calls the multimodal VLM with QKV LoRA enabled. The vision encoder and text embeddings form prefix $P$. Every decoder layer saves its own keys and values for $P$. The language head is idle.
2. **Form nine new positions.** The state MLP projects one robot state. The action MLP projects eight noisy actions. Add the time embedding only to the actions. Stack the state first, then the eight action tokens.
3. **Run the decoder on those nine positions.** In layer $\ell$, their queries read the saved prefix K/V from layer $\ell$ and the nine current K/V. Only the nine updated hidden states go to layer $\ell+1$. The original FFN processes them too.
4. **Update the chunk.** After the final norm, `vel_head` reads the eight action positions. One Euler step updates all eight actions together. The next step discards the previous suffix K/V and starts from the same prefix cache.

For `H=8, steps=1` this costs **one multimodal pass and one nine-position decoder pass**. The first call does not produce text. A generated plan is never inserted into `sample()` automatically.

### Text · one token at a time

`generate_text()` turns off action LoRA **before** the multimodal pass by default. The last hidden state of the input predicts the first answer token. To get the second token, the decoder processes only the first token with the cached input. The image is encoded once for this call. No robot state, action noise, time vector or velocity head enters language generation.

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

The projections $Q,K,V$ each have their own weights. For a projection $F$, the [LoRA layer](vla_rei0.py) computes

$$
f_F(x) = W_F x + b_F + \lambda\frac{\alpha}{r}\left[B_F(A_F x+b_{A,F})+b_{B,F}\right].
$$

The base weights are frozen. The LoRA matrices have inner dimension $r=8$ and $\alpha=8$ here. The switch $\lambda=1$ for the action prefix and every suffix evaluation. For text, $\lambda=0$ by default. In the diagrams, W, A and B denote linear layers including their biases. A missing base bias is zero. Both LoRA layers in `LoRAE` have their own biases even when the base projection has none.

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

Here $\phi$ is the backbone's activation and $\odot$ multiplies matching channels. The original gated FFN acts on each position separately. $X_{\mathrm{next}}$ goes into the next block. After the last block, a final norm feeds either the eight action states to the velocity head or the last language state to the LM head.

### Action attention and flow integration

The image and instruction form prefix $P$. `prefix()` runs the VLM once and stores each layer's $K_P,V_P$. Prefix keys have already been rotated. The state $s$ and noisy actions $z_t$ enter as **continuous embeddings**. The first suffix layer receives

$$
S=f_s(s),\qquad Z_t=f_a(z_t)+e(t),\qquad U_t=[S;Z_t].
$$

The two encoders are separate MLPs. The same sinusoidal time embedding $e(t)$ is added to each action. With one state and eight actions, $U_t$ has nine tokens. Semicolons stack tokens in sequence order. At every layer the new queries read that layer's prefix and the current suffix together.

$$
Y_U=\mathrm{softmax}\left(\frac{Q_U[K_P;K_U]^\top}{\sqrt d}+M_U\right)[V_P;V_U].
$$

If the prefix has $p$ slots, each head computes a $9\times(p+9)$ score matrix. The decoder applies its usual output projection, residuals and FFN. The velocity head reads only the **last eight** final hidden states $h_Z$. With $N$ Euler steps and $t_n=n/N$,

$$
z_0\sim\mathcal N(0,I),\qquad v_n=\mathrm{Linear}(h_Z),\qquad z_{n+1}=z_n+\frac{v_n}{N}.
$$

The result $z_N$ is a normalized $8\times7$ action chunk in this example. Each iteration starts from the same prefix cache. Keys and values of the previous noisy chunk are discarded.

### Text attention and the vocabulary head

Let $C$ be the image and processor-formatted question. After $j$ answer tokens the visible history is $T_j=[C;y_1;\ldots;y_j]$. With `use_lora=False`, both the initial pass over $C$ and every decoding step use the original QKV projections. This call has its **own** $K,V$. Write $Q_{\mathrm{last}}$ for the final query row of shape $1\times d$.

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

[Full masks, shapes, positions and flow training](docs/attention.md) · [Numerical check of both formulas](tests/check_attention.py) · [Interactive diagrams](docs/index.html) (open locally after cloning)

## Why use the VLM itself?

A separate action expert learns its own transformer blocks. REI-VLA reuses the attention and FFN weights in the VLM. Rank-8 LoRA updates Q, K and V for the image–instruction prefix and the continuous suffix. One prefill produces the layer-wise cache. Each Euler step runs only state and action tokens through the decoder.

| Method | Prefix | Action computation | Evidence |
|:--|:--|:--|:--|
| [REI-VLA](vla_rei0.py) | QKV LoRA | Same VLM decoder | Paired rollouts |
| [ProjectedAE](projected_ae.py) | Frozen | Separate decoder with projected K/V | Paired rollouts |
| [ActionExpert](docs/assets/native.svg) | Frozen | Native K/V and head layout | Implementation checks |
| [AlternatingReiVLA](docs/assets/lele.svg) | LoRA at L layers | Expert at E layers | Implementation checks |

[Actions as Language (VLM2VLA)](https://vlm2vla.github.io/) represents movements in natural language. REI-VLA predicts continuous chunks using flow matching. The [π₀](https://arxiv.org/abs/2410.24164) action expert motivates the comparison. ProjectedAE is our own matched-budget baseline. [Attention equations and RoPE details →](docs/attention.md)

## What worked

At one Euler step on familiar tasks, REI-VLA completed **292/606 (48.2%)** paired starts versus **220/606 (36.3%)** for ProjectedAE. It led in four of six backbone–suite comparisons. At this setting the median relative increase in chunk latency across the six comparisons was **6.6%**.

![Success across the six one-step comparisons. REI-VLA leads on both Qwen3-VL suites, SmolVLM2 LIBERO-Goal and PaliGemma LangGap](docs/assets/success.svg)

| Backbone | Trainable per method | LIBERO-Goal · REI / AE | LangGap · REI / AE |
|:--|--:|--:|--:|
| SmolVLM2-500M | 1,703,367 | **52%** / 40% | 27.5% / **52.9%** |
| Qwen3-VL-2B | 3,480,487 | **58%** / 32% | **60.8%** / 7.8% |
| PaliGemma-3B | 2,371,255 | 26% / **41%** | **64.7%** / 44.1% |

**The result depends on the backbone.** Without Qwen3-VL the totals are 172/404 vs 180/404. Both methods scored 0/150 on the novel test cohorts of a separate transfer experiment. No full CALVIN chain succeeded in the partial sweep. Starts repeat across models and Euler settings. These are exploratory measurements, with no independent retraining seeds.

[All 79 paired groups](results/summary.csv) · [Euler steps and latency](docs/results.md#quality-and-latency) · [Transfer](docs/results.md#transfer) · [Training curves](docs/results.md#training-and-validation) · [Earlier GPU runs](docs/results.md#earlier-gpu-campaign)

## What went wrong

In a separate cabinet experiment, the SmolVLM2 expert lifted the requested ramekin first in 22/25 episodes. REI-VLA did so in 8/25. Only one placement succeeded, by REI-VLA. Picking the correct object and finishing the task need separate measurements.

[![LangGap stove failure. The black bowl moves while the requested ramekin stays still](docs/assets/trajectory.png)](docs/assets/trajectory.mp4)

[Watch the 12-second telemetry replay](docs/assets/trajectory.mp4) · [Inspect the coordinates](results/trajectory.csv)

This separate Qwen3-VL episode asked for a ramekin on the stove. The black bowl rose about 22 cm. The target stayed put. The video reconstructs recorded simulator positions.

## Quick start

Use Python 3.11–3.13 and the pinned Transformers version. The tests use random, small multimodal configurations on CPU and need no pretrained weights.

```bash
python -m pip install -r requirements.txt
python -m tests.check_models
python -m tests.check_attention
python results/summarize.py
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
policy = VLARei0(vlm, dict(r=8, alpha=8), state_dim=8, action_dim=7)
image = Image.open('frame.jpg').convert('RGB')
task = 'Place the light-colored bowl on the stove.'
inputs = prepare_inputs(policy, processor, image, task)
print(plan(policy, processor, image, task))
```

The other experiment IDs are `Qwen/Qwen3-VL-2B-Instruct` and `fal/paligemma-3b-mix-224`. Use a fresh full conditional-generation model per policy. The wrapper modifies its attention projections in place. Pass the inner VLM only for action-only use. For a new backbone check decoder access, projections, hidden width, image formatting, KV layout, mask support and position handling first.

### Train or load the adapter

```python
optimizer = torch.optim.AdamW(
    [p for p in policy.parameters() if p.requires_grad], lr=3e-4
)
# Each batch supplies model inputs and normalized demonstrations.
# state is [B, 8] or [B, K, 8]. actions is [B, 8, 7].
for inputs, state, actions in train_loader:
    loss = train_step(policy, optimizer, inputs, state, actions)
save_adapter(policy, 'adapter.pt')
```

`train_loader` is dataset-specific. Fit normalization statistics on the training split and keep the same units, state order, action convention, base revision, LoRA scale and processor settings at inference. The adapter file contains trainable tensors only.

```python
load_adapter(policy, 'adapter.pt')
policy.eval()
inputs = prepare_inputs(policy, processor, image, task)
chunk = policy.sample(normalized_state, inputs, H=8, steps=1)  # [B, 8, 7]
```

The output is normalized. Apply the training action scale and mean for offline evaluation. This research code contains no robot control loop.

### Compare equally sized policies

Here are three alternative constructors for SmolVLM2-500M. Choose one line per **fresh** VLM instance. For other widths and budgets see [parameter counts](docs/supplement.md#parameter-counts).

```python
from projected_ae import ProjectedAE
from alternating_reivla import ActionExpert, AlternatingReiVLA

budget = 1_703_367
policy = ProjectedAE(vlm, budget, width=80)
# policy = ActionExpert(vlm, ae_dim=80, attention_rank=8, budget=budget)
# policy = AlternatingReiVLA(vlm, pattern='LELE', ae_dim=80, attention_rank=8, budget=budget)
```

All support `velocity`, `sample` and `generate_text`. ProjectedAE takes one state and an 8 × 7 action chunk. Original expert-only weight files load into `policy.expert` with `load_adapter`. New files saved from the wrapper load into the wrapper.

### Ask the VLM for a plan

`policy.generate_text(inputs, max_new_tokens=48, do_sample=False)` accepts a processor-formatted **text** prompt and returns only new token IDs. [The example](examples/policy.py) uses the appropriate chat template or PaliGemma task format and decodes the answer. It asks for the target, a visible cue and the next subgoal.

The text call disables action LoRA by default, uses a fresh cache, and restores adapter flags, mode and Qwen rotary offsets even if generation fails. Use `use_lora=True` to test the adapted language path. Calls on one instance must be serialized. A plan is an optional language output. To condition actions on it, include the plan explicitly in the instruction, rebuild the image–instruction inputs and evaluate that format separately.

A real SmolVLM2-500M CPU check with the trained object-control adapter matched all 10 generated tokens of the frozen model on one prompt, then produced a finite 8 × 7 chunk. A separate planning request on that frame returned just “A bowl of food.” Preserving language generation does not establish reliable visual planning.

## Scope of this release

- The original `VLARei0` methods remain available. The release initializes both the LoRA output weight and bias to zero. Historical training zeroed only the weight. Loading trained tensors replaces both.
- The one-step, eight-action defaults match the headline comparison. Set `H=16, steps=8` for the longer sampling call from the original prototype.
- The action code targets Transformers 4.57.6 with SDPA on one device. An additional 5.19.0 test hit an incompatible cache indexing API. Use the pinned environment.
- [Tests](tests/check_models.py) cover masking, prefix reuse, native attention agreement, gradients and text restoration. [The supplement](docs/supplement.md) separates earlier prototypes and engineering timings from the trained policy comparisons.
