# REI-VLA: Turn Your VLM into a Robot Policy

**One decoder for language and continuous actions.** REI-VLA adapts the vision-language model you already have. A robot state and a noisy action chunk become extra tokens. The VLM's own decoder turns them into a velocity field. Its original language head stays available for questions and short plans.

[Reproduce Joint LIBERO](reproduction/README.md) · [Equal training exposure and inference](results/joint-libero/followup/README.md) · [Inference and speed](#merged-inference) · [Demo](#demo) · [Architecture](#architecture) · [Forward pass](#a-forward-pass-through-rei-vla) · [Equations](docs/attention.md) · [LIBERO tests](#test-success-at-each-runs-minimum-validation-loss) · [Repeat validation](#repeat-validation) · [Rank-8 archive](#joint-libero-results) · [Quick start](#quick-start) · [Results](docs/results.md) · [More measurements](docs/supplement.md) · [Data](results/README.md) · [Failure replay](docs/assets/trajectory.mp4) · [По-русски](docs/ru.md)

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

**REI-VLA adapts attention and the FFN.** Each decoder layer uses LoRA on `q_proj`, `k_proj`, `v_proj`, `gate_proj`, `up_proj` and `down_proj`. The example merges these updates once for action inference. Reverse LoRA keeps text generation available without a second full set of projection weights. Use the same dtype and autocast settings as during training.

The rank-24 configuration adds 12.31M, 24.99M and 29.39M trainable parameters on SmolVLM2, Qwen3-VL and PaliGemma respectively. Historical tables label this configuration **ReiVLA + FFN**. For older attention-only checkpoints, set `ffn_name=None` and use their original rank and alpha. Weights and datasets are separate.

**Which results apply?** The [LIBERO tests](#test-success-at-each-runs-minimum-validation-loss) report rollout success for trained checkpoints before merging. The [inference benchmark](#action-latency) measures latency. Eight [merged validation checks](results/joint-libero/merge-validation.csv) cover 80 episodes each. The 2,000-episode tests use unmerged policies. The [rank-8 archive](#joint-libero-results) uses an [earlier implementation](legacy/vla_rei0.py) with different position handling and mixed-precision casts.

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

[Full masks, shapes, positions and flow training](docs/attention.md) · [Numerical check of both formulas](tests/check_attention.py) · [Interactive diagrams](docs/index.html) (open locally after cloning)

## Why use the VLM itself?

A separate action expert learns its own transformer blocks. REI-VLA reuses the attention and FFN weights in the VLM. LoRA updates Q, K, V, Gate, Up and Down for the image–instruction prefix and the continuous suffix. One prefill produces the layer-wise cache. Each Euler step runs only state and action tokens through the decoder.

| Method | Prefix | Action computation | Evidence |
|:--|:--|:--|:--|
| [REI-VLA](vla_rei0.py) | QKV and FFN LoRA | Same VLM decoder | Joint LIBERO |
| [ProjectedAE](projected_ae.py) | Frozen | Separate decoder with projected K/V | Archived paired rollouts |
| [DenseAE](alternating_reivla.py) | Frozen | Dense projections and time-conditioned normalization | Joint LIBERO |
| [ActionExpert](docs/assets/native.svg) | Frozen | Native K/V and head layout | Implementation checks |
| [AlternatingReiVLA](docs/assets/lele.svg) | LoRA at L layers | Expert at E layers | Joint LIBERO |

[Actions as Language (VLM2VLA)](https://vlm2vla.github.io/) represents movements in natural language. REI-VLA predicts continuous chunks using flow matching. The [π₀](https://arxiv.org/abs/2410.24164) action expert motivates the comparison. ProjectedAE is our own matched-budget baseline. [Attention equations and RoPE details →](docs/attention.md)

## Merged inference

Load the trained adapter first. Merge **once**, before the first prefill. Keep the unmerged policy for further training. For deployment, release unused references to the original policy and VLM to avoid retaining their weights.

| Configuration | Actions | Text with `use_lora=False` |
|---|---|---|
| `policy.eval()` | Separate LoRA branches | Original projections |
| `policy.eval().merged_for_inference()` | Merged projections | Retains original projections separately |
| `policy.eval().merged_for_inference(reverse_lora=True)` | Merged projections | Subtracts the LoRA update from merged projections |

For each attention and FFN projection, let $s=\alpha/r$. The merge computes $W'=W+sBA$ and $b'=b+s(Bb_A+b_B)$. Reverse LoRA subtracts the adapter contribution on the text path. BF16 rounding can change generated text. In the [Qwen3-VL check](results/inference/), 15 of 20 greedy sequences matched the original text path exactly.

The following example starts with an **already merged** policy and reuses an unchanged observation.

```python
prefix = policy.prepare_prefix(inputs)
actions = policy.sample_from_prefix(state, prefix, H=8, steps=1)
```

Recompute the prefix whenever the image or instruction changes. Reuse it only for unchanged inputs.

### Action latency

SmolVLM2-500M on a shared RTX 4090, BF16, batch 1, eight actions and one Euler step. Each call includes a fresh prefill. The benchmark rotates the four methods over the same ten LIBERO scenes and measures 40 calls per method after warmup. Lower is faster.

[![SmolVLM2 action latency for 160 calls. Merging reduces median REI-VLA latency from 125.15 to 79.72 ms.](docs/assets/smol-latency.svg)](docs/assets/smol-latency.svg)

| Policy | Median ms per chunk | Middle 50% (ms) |
|---|---:|---:|
| Dense AE | 80.82 | 78.38–85.91 |
| LELE | **71.73** | 68.25–79.22 |
| REI-VLA with separate LoRA | 125.15 | 123.25–129.54 |
| REI-VLA merged with reverse LoRA | **79.72** | 73.56–89.18 |

Merging reduced median latency by 36.3%. The 1.10 ms gap between merged REI-VLA and Dense AE is small relative to the spread. These measurements exclude preprocessing and the one-time merge. [Raw measurements](results/inference/smol.csv) · [Benchmark](examples/benchmark.py) · [Qwen3-VL timings and memory](results/inference/)

<a id="joint-libero--repeat-validation"></a>

## Reproduce the Joint LIBERO comparison

Run `bash reproduction/run.sh verify` from the repository root with Python 3.11+ to recalculate the tables offline. The [training and evaluation guide](reproduction/README.md) covers the pinned data, 24 trial configurations, model revisions, early stopping, checkpoint selection, simulator and text replay.

**Results through 2026-12-31 08:27 UTC.** There are 27 complete tests from 21 runs. Each test uses 2,000 initial states. Each run contributes its own minimum validation FM checkpoint to the rows below. The six additional checkpoints are reported separately in the [full export](results/joint-libero/tests.csv).

| Backbone | Seed | Dense AE | ReiVLA + FFN | Difference (pp) |
|---|---:|---:|---:|---:|
| SmolVLM2 | 401 | 70.65% | 69.15% | −1.50 |
| SmolVLM2 | 503 | 74.10% | 63.55% | −10.55 |
| SmolVLM2 | 607 | 67.85% | 54.00% | −13.85 |
| Qwen3-VL | 401 | 75.65% | 62.95% | −12.70 |
| Qwen3-VL | 503 | 67.25% | 61.25% | −6.00 |
| PaliGemma | 401 | 65.95% | 60.55% | −5.40 |
| PaliGemma | 503 | 67.90% | 61.30% | −6.60 |
| PaliGemma | 607 | 57.35% | — | — |

The difference is ReiVLA + FFN minus Dense AE. Dense AE scored higher in all seven complete comparisons. Seed 401 used no LoRA dropout. Seeds 503 and 607 used 5%. The export lacks both Qwen3-VL tests and the PaliGemma ReiVLA test for seed 607. Parameter counts, schedules and stopping times differ. These results compare complete training recipes.

[Equal steps, loss history and overfitting](results/joint-libero/paired.md) · [Paired outcomes and units](results/joint-libero/README.md) · [Train FM, validation FM and SR at 343 checkpoints](results/joint-libero/curves.csv) · [Text generation comparisons](results/inference/README.md)

## Repeat validation

Earlier snapshot from 2026-12-29 UTC. Each row uses the last completed validation for one run. Steps differ across runs. Each SR uses 80 validation episodes, 20 per suite. The [seed 401 test data](results/libero-401/) remain separate.

Dense means Dense Action Expert. Drop05 means ReiVLA with rank 24 on Q, K, V and all three FFN projections, with 5% dropout on the adapter input during training. The last number in each run is the training seed.

| Run | Last step | Train FM | Val FM | Val SR | Min FM step | Min Val FM | SR at min | Peak Val SR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| smol-dense-503 | 114,819 | 0.35529 | 0.39682 | 58.75% | 114,819 | 0.39682 | 58.75% | 58.75% |
| smol-dense-607 | 114,819 | 0.35366 | 0.39587 | 66.25% | 114,819 | 0.39587 | 66.25% | 66.25% |
| smol-drop05-503 | 57,410 | 0.42468 | 0.44710 | 48.75% | 57,410 | 0.44710 | 48.75% | 48.75% |
| smol-drop05-607 | 57,410 | 0.42482 | 0.45066 | 20.00% | 57,410 | 0.45066 | 20.00% | 20.00% |
| qwen-dense-503 | 114,819 | 0.34916 | 0.39475 | 55.00% | 114,819 | 0.39475 | 55.00% | 56.25% |
| qwen-drop05-503 | 57,410 | 0.40616 | 0.43027 | 60.00% | 57,410 | 0.43027 | 60.00% | 60.00% |
| pali-dense-503 | 129,171 | 0.33790 | 0.39723 | 65.00% | 114,819 | 0.39714 | 65.00% | 65.00% |
| pali-drop05-503 | 43,057 | 0.44787 | 0.47566 | 25.00% | 43,057 | 0.47566 | 25.00% | 25.00% |

[Validation history by suite](results/libero-repeat/validation.csv) · [Training loss](results/libero-repeat/training.csv) · [Episode outcomes](results/libero-repeat/episodes.csv) · [Loss pairs](results/libero-repeat/losses.csv) · [Checkpoint selection](results/libero-repeat/selection.csv) · [Run settings](results/libero-repeat/configs.json)

## Joint LIBERO · Dense AE and LoRA comparisons

Each policy used seed 401, a batch of 8 and 229,637 training examples per epoch. Each test used the same 2,000 initial states across 40 tasks, with 50 episodes per task. The action horizon was 8, with one Euler step and six actions executed before replanning.

### Test success at each run's minimum validation loss

We selected each checkpoint by its lowest recorded validation flow matching loss. Validation SR covers 80 episodes. Test columns show percentages over 500 episodes per suite and 2,000 overall.

| Backbone | Policy | Step | Val FM | Val SR | Spatial | Object | Goal | Long | Test SR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolVLM2 | Dense AE | 143,524 | 0.39792 | 66.25% | 75.40% | 85.80% | 82.80% | 38.60% | 70.65% |
| SmolVLM2 | ReiVLA r64 | 287,047 | 0.48723 | 45.00% | 37.80% | 55.60% | 63.60% | 17.80% | 43.70% |
| SmolVLM2 | LELE | 215,285 | 0.42902 | 62.50% | 60.40% | 74.20% | 78.20% | 21.20% | 58.50% |
| SmolVLM2 | ReiVLA + FFN | 114,819 | 0.42254 | 68.75% | 70.80% | 91.60% | 88.80% | 25.40% | 69.15% |
| Qwen3-VL | Dense AE | 157,876 | 0.39263 | 73.75% | 82.60% | 90.80% | 86.20% | 43.00% | 75.65% |
| Qwen3-VL | ReiVLA r64 | 229,637 | 0.44501 | 63.75% | 76.80% | 77.00% | 81.80% | 21.80% | 64.35% |
| Qwen3-VL | LELE | 129,171 | 0.43514 | 46.25% | 72.80% | 23.60% | 67.40% | 23.60% | 46.85% |
| Qwen3-VL | ReiVLA + FFN | 86,114 | 0.40942 | 65.00% | 52.20% | 92.40% | 79.00% | 28.20% | 62.95% |
| PaliGemma | Dense AE | 143,524 | 0.39813 | 66.25% | 72.40% | 74.00% | 78.00% | 39.40% | 65.95% |
| PaliGemma | ReiVLA r64 | 287,047 | 0.46873 | 60.00% | 44.40% | 70.00% | 59.60% | 25.60% | 49.90% |
| PaliGemma | LELE | 287,047 | 0.41123 | 42.50% | 55.80% | 58.20% | 44.60% | 26.40% | 46.25% |
| PaliGemma | ReiVLA + FFN | 86,114 | 0.42669 | 65.00% | 72.60% | 74.40% | 77.40% | 17.80% | 60.55% |

### Later checkpoints

These six additional tests use available checkpoints after the minimum, targeting a 4.5% relative increase in validation loss. They use the same test starts. The primary comparison above keeps the original selection rule.

| Backbone | Policy | Step | Val FM | Val SR | Spatial | Object | Goal | Long | Test SR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolVLM2 | Dense AE | 229,637 | 0.41308 | 75.00% | 79.80% | 86.40% | 89.80% | 41.80% | 74.45% |
| SmolVLM2 | ReiVLA + FFN | 172,228 | 0.44313 | 75.00% | 76.20% | 76.40% | 89.80% | 43.00% | 71.35% |
| Qwen3-VL | Dense AE | 229,637 | 0.41044 | 71.25% | 86.40% | 85.60% | 87.40% | 51.00% | 77.60% |
| Qwen3-VL | ReiVLA + FFN | 129,171 | 0.43169 | 70.00% | 78.00% | 64.60% | 83.20% | 40.00% | 66.45% |
| PaliGemma | Dense AE | 200,933 | 0.41597 | 72.50% | 77.40% | 77.80% | 83.20% | 45.80% | 71.05% |
| PaliGemma | ReiVLA + FFN | 129,171 | 0.44485 | 58.75% | 69.20% | 45.80% | 72.00% | 43.00% | 57.50% |

### Training conditions and limitations

| Policy | Peak LR | Warmup steps | SmolVLM2 params | Qwen3-VL params | PaliGemma params |
|---|---:|---:|---:|---:|---:|
| Dense AE | 2.5e-5 | 45,927 | 11.64M | 32.42M | 17.66M |
| ReiVLA r64 | 1e-5 | 45,927 | 9.74M | 19.54M | 11.15M |
| LELE | 1e-5 | 45,927 | 9.76M | 19.56M | 11.17M |
| ReiVLA + FFN | 7e-5 | 34,446 | 12.31M | 24.99M | 29.39M |

Dense AE achieved the highest primary test SR on all three backbones in this series. The runs used one seed and differed in trainable parameter counts, optimization schedules and stopping times. The FFN runs also changed LoRA rank from 64 to 24 and zeroed the output bias. These comparisons cannot isolate the effect of FFN adaptation or architecture alone. The trainer left convergence unresolved for Qwen3-VL ReiVLA r64 and SmolVLM2 LELE.

[All 18 tests and weight hashes](results/libero-401/tests.csv) · [Training and validation losses by checkpoint](results/libero-401/history.csv) · [Stopping and validation summaries](results/libero-401/runs.csv) · [36,000 episode outcomes](results/libero-401/episodes.csv)

CSV success rates are fractions. Suite columns in the loss history count successes out of 20 validation episodes each. The 10-step Euler diagnostic in the run summaries applies to validation only.

## Joint LIBERO results

Historical attention-only ReiVLA and factorized AE. The [main comparison](#test-success-at-each-runs-minimum-validation-loss) includes the FFN adapters and Dense AE.

**Rank 8 · Seed 401 · 18,000 test episodes**

**Author** [@adelardw](https://github.com/adelardw)

### Test success rates

Each policy was evaluated on 40 tasks with 50 starts per task. Each suite contains 500 episodes. Average covers all 2,000 episodes per policy.

| Backbone | Policy | Tested step | Spatial | Object | Goal | Long | Successes | Average |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|
| SmolVLM2-500M | Factorized AE | 196,806* | 64.20% | 73.40% | 72.60% | 24.00% | 1,171 / 2,000 | 58.55% |
| SmolVLM2-500M | ReiVLA | 190,578 | 72.60% | 70.20% | 60.00% | 21.00% | 1,119 / 2,000 | 55.95% |
| SmolVLM2-500M | LELE | 168,101 | 65.20% | 70.20% | 74.40% | 10.00% | 1,099 / 2,000 | 54.95% |
| Qwen3-VL-2B | Factorized AE | 168,101 | 69.60% | 75.60% | 64.00% | 20.00% | 1,146 / 2,000 | 57.30% |
| Qwen3-VL-2B | ReiVLA | 138,264 | 55.40% | 54.40% | 52.40% | 13.60% | 879 / 2,000 | 43.95% |
| Qwen3-VL-2B | LELE | 168,101 | 71.20% | 63.80% | 78.60% | 14.60% | 1,141 / 2,000 | 57.05% |
| PaliGemma-3B | Factorized AE | 196,806 | 59.20% | 59.00% | 61.20% | 26.40% | 1,029 / 2,000 | 51.45% |
| PaliGemma-3B | ReiVLA | 196,806 | 55.60% | 67.80% | 51.60% | 13.40% | 942 / 2,000 | 47.10% |
| PaliGemma-3B | LELE | 168,101 | 61.00% | 67.40% | 65.20% | 23.80% | 1,087 / 2,000 | 54.35% |

\* SmolVLM2 Factorized AE reached its lowest recorded validation loss at step 168,101. Those weights were unavailable. Its test uses step 196,806, the lowest validation loss among retained checkpoints. The other eight policies use their own lowest recorded validation loss.

### Checkpoint selection

Train and validation losses below are flow matching MSE on 200 fixed pairs. Each pair shares the same noise and time. Validation SR uses 80 simulator episodes. Best validation SR is reported separately from the SR of the tested checkpoint.

| Backbone | Policy | Steps with loss | Min val step | Min val FM | Tested step | Train FM | Val FM | Val SR at tested step | Best val SR | Best SR step |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| SmolVLM2-500M | Factorized AE | 9 | 168,101 | 0.387862 | 196,806 | 0.345973 | 0.403698 | 66.25% | 66.25% | 196,806 |
| SmolVLM2-500M | ReiVLA | 15 | 190,578 | 0.400815 | 190,578 | 0.369738 | 0.400815 | 58.75% | 71.25% | 196,806 |
| SmolVLM2-500M | LELE | 10 | 168,101 | 0.398606 | 168,101 | 0.334678 | 0.398606 | 57.50% | 61.25% | 225,511 |
| Qwen3-VL-2B | Factorized AE | 11 | 168,101 | 0.384427 | 168,101 | 0.361500 | 0.384427 | 60.00% | 65.00% | 225,511 |
| Qwen3-VL-2B | ReiVLA | 15 | 138,264 | 0.402106 | 138,264 | 0.374316 | 0.402106 | 47.50% | 66.25% | 196,806 |
| Qwen3-VL-2B | LELE | 12 | 168,101 | 0.394616 | 168,101 | 0.350859 | 0.394616 | 62.50% | 71.25% | 196,806 |
| PaliGemma-3B | Factorized AE | 11 | 196,806 | 0.400386 | 196,806 | 0.340474 | 0.400386 | 55.00% | 55.00% | 196,806 |
| PaliGemma-3B | ReiVLA | 12 | 196,806 | 0.448072 | 196,806 | 0.451005 | 0.448072 | 53.75% | 53.75% | 196,806 |
| PaliGemma-3B | LELE | 8 | 168,101 | 0.378299 | 168,101 | 0.350534 | 0.378299 | 55.00% | 58.75% | 196,806 |

### Run settings

| Backbone | Trainable parameters per policy | Batch | Learning rate | Last step | Test episodes per policy |
|:--|--:|--:|--:|--:|--:|
| SmolVLM2-500M | 1,703,367 | 8 | 3e-4 | 225,511 | 2,000 |
| Qwen3-VL-2B | 3,480,487 | 8 | 3e-4 | 225,511 | 2,000 |
| PaliGemma-3B | 2,371,255 | 8 | 3e-4 | 225,511 | 2,000 |

This completed series used the factorized Action Expert. LELE denotes AlternatingReiVLA. All runs used one Euler step and an action horizon of eight.

### Loss and validation history

A dash marks an unrecorded measurement. Online FM averages the logged training interval. Train FM and Val FM use the fixed pairs. Each validation suite has 20 episodes. The two additional SR evaluations at steps 190,578 and 138,264 used the selected ReiVLA weights.
<details>
<summary>SmolVLM2-500M · Loss and validation SR</summary>

#### Factorized AE

| Step | Online FM | Train FM | Val FM | Spatial | Object | Goal | Long | Successes | Val SR |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 24,576 | — | 0.462458 | 0.450082 | 15.00% | 70.00% | 50.00% | 10.00% | 29 / 80 | 36.25% |
| 53,281 | — | — | — | 45.00% | 55.00% | 55.00% | 20.00% | 35 / 80 | 43.75% |
| 81,986 | — | — | — | 35.00% | 60.00% | 40.00% | 10.00% | 29 / 80 | 36.25% |
| 110,691 | — | — | — | 40.00% | 30.00% | 55.00% | 25.00% | 30 / 80 | 37.50% |
| 139,396 | — | — | — | 75.00% | 65.00% | 50.00% | 20.00% | 42 / 80 | 52.50% |
| 168,101 | — | 0.352909 | 0.387862 | 70.00% | 80.00% | 75.00% | 10.00% | 47 / 80 | 58.75% |
| 180,535 | — | 0.354248 | 0.405384 | — | — | — | — | — | — |
| 192,384 | — | 0.349932 | 0.409496 | — | — | — | — | — | — |
| 196,806 | 0.340413 | 0.345973 | 0.403698 | 70.00% | 90.00% | 80.00% | 25.00% | 53 / 80 | 66.25% |
| 217,213 | — | 0.341592 | 0.410300 | — | — | — | — | — | — |
| 221,210 | — | 0.332260 | 0.423454 | — | — | — | — | — | — |
| 221,313 | — | 0.326592 | 0.412133 | — | — | — | — | — | — |
| 225,511 | 0.333305 | 0.339148 | 0.414275 | 60.00% | 90.00% | 75.00% | 25.00% | 50 / 80 | 62.50% |

#### ReiVLA

| Step | Online FM | Train FM | Val FM | Spatial | Object | Goal | Long | Successes | Val SR |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 24,576 | — | 0.477760 | 0.463657 | 20.00% | 50.00% | 20.00% | 0.00% | 18 / 80 | 22.50% |
| 53,281 | — | — | — | 60.00% | 60.00% | 60.00% | 10.00% | 38 / 80 | 47.50% |
| 81,986 | — | — | — | 50.00% | 60.00% | 60.00% | 10.00% | 36 / 80 | 45.00% |
| 110,691 | — | 0.409445 | 0.425196 | 75.00% | 85.00% | 80.00% | 15.00% | 51 / 80 | 63.75% |
| 125,188 | — | 0.395280 | 0.415093 | — | — | — | — | — | — |
| 132,096 | — | 0.386552 | 0.407980 | — | — | — | — | — | — |
| 139,396 | 0.380635 | 0.394768 | 0.412403 | 60.00% | 65.00% | 65.00% | 10.00% | 40 / 80 | 50.00% |
| 147,005 | — | 0.384623 | 0.400976 | — | — | — | — | — | — |
| 149,353 | — | 0.375337 | 0.413706 | — | — | — | — | — | — |
| 149,425 | — | 0.384035 | 0.413872 | — | — | — | — | — | — |
| 168,101 | 0.372644 | 0.376542 | 0.405296 | 50.00% | 85.00% | 75.00% | 20.00% | 46 / 80 | 57.50% |
| 185,853 | — | 0.374027 | 0.409340 | — | — | — | — | — | — |
| 186,413 | — | 0.376183 | 0.410549 | — | — | — | — | — | — |
| 190,578 | — | 0.369738 | 0.400815 | 70.00% | 85.00% | 55.00% | 25.00% | 47 / 80 | 58.75% |
| 194,040 | — | 0.367781 | 0.405527 | — | — | — | — | — | — |
| 196,806 | 0.362553 | 0.373764 | 0.407541 | 80.00% | 90.00% | 85.00% | 30.00% | 57 / 80 | 71.25% |
| 225,511 | 0.354330 | 0.372142 | 0.417315 | 40.00% | 80.00% | 85.00% | 20.00% | 45 / 80 | 56.25% |

#### LELE

| Step | Online FM | Train FM | Val FM | Spatial | Object | Goal | Long | Successes | Val SR |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 20,480 | — | 0.461424 | 0.451720 | — | — | — | — | — | — |
| 24,576 | — | 0.434859 | 0.440218 | 50.00% | 25.00% | 45.00% | 5.00% | 25 / 80 | 31.25% |
| 53,281 | — | 0.408109 | 0.405355 | 35.00% | 90.00% | 80.00% | 25.00% | 46 / 80 | 57.50% |
| 81,986 | — | — | — | 60.00% | 65.00% | 60.00% | 10.00% | 39 / 80 | 48.75% |
| 110,691 | — | — | — | 25.00% | 25.00% | 60.00% | 15.00% | 25 / 80 | 31.25% |
| 139,396 | — | — | — | 45.00% | 65.00% | 45.00% | 25.00% | 36 / 80 | 45.00% |
| 143,432 | — | 0.345643 | 0.404036 | — | — | — | — | — | — |
| 153,472 | — | 0.343904 | 0.404220 | — | — | — | — | — | — |
| 165,517 | — | 0.338138 | 0.401478 | — | — | — | — | — | — |
| 168,101 | 0.333093 | 0.334678 | 0.398606 | 55.00% | 85.00% | 80.00% | 10.00% | 46 / 80 | 57.50% |
| 173,071 | — | 0.334770 | 0.417989 | — | — | — | — | — | — |
| 196,806 | 0.320177 | 0.328258 | 0.419783 | 75.00% | 70.00% | 60.00% | 15.00% | 44 / 80 | 55.00% |
| 225,511 | 0.310204 | 0.311129 | 0.426081 | 65.00% | 70.00% | 90.00% | 20.00% | 49 / 80 | 61.25% |
</details>

<details>
<summary>Qwen3-VL-2B · Loss and validation SR</summary>

#### Factorized AE

| Step | Online FM | Train FM | Val FM | Spatial | Object | Goal | Long | Successes | Val SR |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 24,576 | — | 0.469415 | 0.463035 | 20.00% | 40.00% | 10.00% | 5.00% | 15 / 80 | 18.75% |
| 53,281 | — | — | — | 55.00% | 65.00% | 40.00% | 15.00% | 35 / 80 | 43.75% |
| 81,986 | — | — | — | 50.00% | 75.00% | 35.00% | 10.00% | 34 / 80 | 42.50% |
| 110,691 | — | 0.399048 | 0.404843 | 65.00% | 55.00% | 60.00% | 25.00% | 41 / 80 | 51.25% |
| 120,518 | — | 0.385083 | 0.397897 | — | — | — | — | — | — |
| 139,396 | 0.363750 | 0.380399 | 0.412754 | 50.00% | 90.00% | 70.00% | 15.00% | 45 / 80 | 56.25% |
| 159,007 | — | 0.371237 | 0.396918 | — | — | — | — | — | — |
| 163,008 | — | 0.366817 | 0.391428 | — | — | — | — | — | — |
| 163,133 | — | 0.382530 | 0.401888 | — | — | — | — | — | — |
| 168,101 | 0.354081 | 0.361500 | 0.384427 | 55.00% | 80.00% | 80.00% | 25.00% | 48 / 80 | 60.00% |
| 196,806 | 0.343024 | 0.354522 | 0.399884 | 70.00% | 75.00% | 65.00% | 15.00% | 45 / 80 | 56.25% |
| 220,448 | — | 0.351848 | 0.402774 | — | — | — | — | — | — |
| 225,511 | 0.334026 | 0.352653 | 0.419276 | 60.00% | 80.00% | 85.00% | 35.00% | 52 / 80 | 65.00% |

#### ReiVLA

| Step | Online FM | Train FM | Val FM | Spatial | Object | Goal | Long | Successes | Val SR |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 20,480 | — | 0.466713 | 0.451394 | — | — | — | — | — | — |
| 24,576 | — | 0.451535 | 0.447203 | 40.00% | 70.00% | 55.00% | 10.00% | 35 / 80 | 43.75% |
| 53,281 | — | 0.420984 | 0.421448 | 35.00% | 85.00% | 60.00% | 0.00% | 36 / 80 | 45.00% |
| 80,347 | — | 0.417173 | 0.414143 | — | — | — | — | — | — |
| 81,986 | 0.398277 | 0.404062 | 0.415045 | 40.00% | 75.00% | 60.00% | 5.00% | 36 / 80 | 45.00% |
| 102,553 | — | 0.391157 | 0.416328 | — | — | — | — | — | — |
| 104,850 | — | 0.407597 | 0.411396 | — | — | — | — | — | — |
| 104,916 | — | 0.403927 | 0.422294 | — | — | — | — | — | — |
| 110,691 | 0.388668 | 0.405228 | 0.427939 | 75.00% | 70.00% | 55.00% | 15.00% | 43 / 80 | 53.75% |
| 138,264 | — | 0.374316 | 0.402106 | 60.00% | 40.00% | 55.00% | 35.00% | 38 / 80 | 47.50% |
| 139,396 | 0.375132 | 0.384990 | 0.409483 | 60.00% | 85.00% | 80.00% | 10.00% | 47 / 80 | 58.75% |
| 141,517 | — | 0.381240 | 0.402710 | — | — | — | — | — | — |
| 168,101 | 0.364991 | 0.377417 | 0.407091 | 55.00% | 40.00% | 65.00% | 10.00% | 34 / 80 | 42.50% |
| 196,806 | 0.354787 | 0.368156 | 0.412881 | 65.00% | 95.00% | 80.00% | 25.00% | 53 / 80 | 66.25% |
| 225,511 | 0.346694 | 0.368950 | 0.435061 | 65.00% | 60.00% | 65.00% | 10.00% | 40 / 80 | 50.00% |

#### LELE

| Step | Online FM | Train FM | Val FM | Spatial | Object | Goal | Long | Successes | Val SR |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 24,576 | — | 0.454689 | 0.452911 | 25.00% | 80.00% | 30.00% | 0.00% | 27 / 80 | 33.75% |
| 53,281 | — | — | — | 55.00% | 65.00% | 50.00% | 20.00% | 38 / 80 | 47.50% |
| 81,986 | — | 0.389391 | 0.406413 | 55.00% | 75.00% | 55.00% | 20.00% | 41 / 80 | 51.25% |
| 104,278 | — | 0.366247 | 0.414685 | — | — | — | — | — | — |
| 110,691 | 0.366030 | 0.386037 | 0.411170 | 70.00% | 60.00% | 65.00% | 25.00% | 44 / 80 | 55.00% |
| 136,030 | — | 0.372965 | 0.408582 | — | — | — | — | — | — |
| 139,354 | — | 0.369684 | 0.412592 | — | — | — | — | — | — |
| 139,396 | 0.356508 | 0.376034 | 0.419873 | 75.00% | 85.00% | 60.00% | 20.00% | 48 / 80 | 60.00% |
| 168,101 | 0.343371 | 0.350859 | 0.394616 | 75.00% | 70.00% | 90.00% | 15.00% | 50 / 80 | 62.50% |
| 186,547 | — | 0.349773 | 0.410107 | — | — | — | — | — | — |
| 192,462 | — | 0.339872 | 0.413760 | — | — | — | — | — | — |
| 196,806 | 0.330070 | 0.342171 | 0.425920 | 70.00% | 90.00% | 80.00% | 45.00% | 57 / 80 | 71.25% |
| 225,511 | 0.319597 | 0.334799 | 0.427804 | 70.00% | 95.00% | 95.00% | 15.00% | 55 / 80 | 68.75% |
</details>

<details>
<summary>PaliGemma-3B · Loss and validation SR</summary>

#### Factorized AE

| Step | Online FM | Train FM | Val FM | Spatial | Object | Goal | Long | Successes | Val SR |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 24,576 | — | 0.449273 | 0.460097 | 25.00% | 25.00% | 45.00% | 10.00% | 21 / 80 | 26.25% |
| 35,735 | — | 0.431925 | 0.445537 | — | — | — | — | — | — |
| 53,281 | 0.425319 | 0.407822 | 0.412173 | 35.00% | 55.00% | 60.00% | 20.00% | 34 / 80 | 42.50% |
| 81,986 | 0.392400 | 0.382515 | 0.401765 | 45.00% | 60.00% | 45.00% | 15.00% | 33 / 80 | 41.25% |
| 110,691 | 0.372592 | 0.385442 | 0.412919 | 35.00% | 40.00% | 25.00% | 25.00% | 25 / 80 | 31.25% |
| 139,396 | 0.355408 | 0.362744 | 0.415312 | 60.00% | 60.00% | 40.00% | 15.00% | 35 / 80 | 43.75% |
| 168,101 | 0.341888 | 0.339464 | 0.407119 | 35.00% | 65.00% | 65.00% | 20.00% | 37 / 80 | 46.25% |
| 196,806 | 0.328379 | 0.340474 | 0.400386 | 45.00% | 65.00% | 80.00% | 30.00% | 44 / 80 | 55.00% |
| 215,866 | — | 0.337687 | 0.406062 | — | — | — | — | — | — |
| 222,923 | — | 0.339098 | 0.406771 | — | — | — | — | — | — |
| 225,511 | 0.317785 | 0.337735 | 0.418009 | 50.00% | 30.00% | 65.00% | 40.00% | 37 / 80 | 46.25% |

#### ReiVLA

| Step | Online FM | Train FM | Val FM | Spatial | Object | Goal | Long | Successes | Val SR |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 24,576 | — | 0.531113 | 0.525052 | 40.00% | 55.00% | 55.00% | 5.00% | 31 / 80 | 38.75% |
| 53,281 | 0.490148 | 0.479009 | 0.482222 | 70.00% | 50.00% | 60.00% | 10.00% | 38 / 80 | 47.50% |
| 81,986 | 0.462780 | 0.467455 | 0.476701 | 50.00% | 60.00% | 35.00% | 20.00% | 33 / 80 | 41.25% |
| 89,200 | — | 0.469946 | 0.462688 | — | — | — | — | — | — |
| 90,238 | — | 0.478297 | 0.474050 | — | — | — | — | — | — |
| 97,780 | — | 0.462572 | 0.458306 | — | — | — | — | — | — |
| 104,090 | — | 0.467137 | 0.478555 | — | — | — | — | — | — |
| 110,691 | 0.448345 | 0.468407 | 0.462888 | 40.00% | 5.00% | 35.00% | 20.00% | 20 / 80 | 25.00% |
| 139,396 | 0.437548 | 0.455878 | 0.466118 | 60.00% | 45.00% | 60.00% | 0.00% | 33 / 80 | 41.25% |
| 168,101 | 0.432438 | 0.453561 | 0.448586 | 45.00% | 45.00% | 40.00% | 5.00% | 27 / 80 | 33.75% |
| 196,806 | 0.425603 | 0.451005 | 0.448072 | 60.00% | 80.00% | 65.00% | 10.00% | 43 / 80 | 53.75% |
| 225,511 | 0.421237 | 0.440259 | 0.451531 | 55.00% | 75.00% | 75.00% | 10.00% | 43 / 80 | 53.75% |

#### LELE

| Step | Online FM | Train FM | Val FM | Spatial | Object | Goal | Long | Successes | Val SR |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 24,576 | — | 0.435992 | 0.433422 | 20.00% | 35.00% | 40.00% | 5.00% | 20 / 80 | 25.00% |
| 53,281 | 0.421495 | 0.419023 | 0.408901 | 45.00% | 75.00% | 40.00% | 15.00% | 35 / 80 | 43.75% |
| 81,986 | 0.392417 | 0.391473 | 0.399552 | 45.00% | 85.00% | 35.00% | 5.00% | 34 / 80 | 42.50% |
| 110,691 | 0.375236 | 0.384284 | 0.409289 | 50.00% | 60.00% | 65.00% | 15.00% | 38 / 80 | 47.50% |
| 139,396 | 0.361399 | 0.367440 | 0.404317 | 70.00% | 75.00% | 55.00% | 20.00% | 44 / 80 | 55.00% |
| 168,101 | 0.349805 | 0.350534 | 0.378299 | 55.00% | 70.00% | 75.00% | 20.00% | 44 / 80 | 55.00% |
| 196,806 | 0.338791 | 0.345326 | 0.404387 | 70.00% | 65.00% | 65.00% | 35.00% | 47 / 80 | 58.75% |
| 225,511 | 0.329795 | 0.337004 | 0.418144 | 50.00% | 65.00% | 65.00% | 25.00% | 41 / 80 | 51.25% |

</details>

### Test successes by task

<details>
<summary>All 40 tasks across Spatial, Object, Goal and Long</summary>

Columns 0–9 give successful episodes out of 50 for each LIBERO task ID. Each row covers 500 starts.

#### Spatial

| Backbone | Policy | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Total |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| SmolVLM2-500M | Factorized AE | 28 | 22 | 19 | 45 | 34 | 24 | 48 | 41 | 22 | 38 | 321 / 500 |
| SmolVLM2-500M | ReiVLA | 40 | 26 | 45 | 39 | 40 | 19 | 45 | 45 | 25 | 39 | 363 / 500 |
| SmolVLM2-500M | LELE | 36 | 46 | 45 | 38 | 18 | 25 | 42 | 12 | 35 | 29 | 326 / 500 |
| Qwen3-VL-2B | Factorized AE | 43 | 40 | 30 | 33 | 29 | 22 | 44 | 34 | 31 | 42 | 348 / 500 |
| Qwen3-VL-2B | ReiVLA | 30 | 8 | 47 | 47 | 12 | 23 | 38 | 42 | 4 | 26 | 277 / 500 |
| Qwen3-VL-2B | LELE | 45 | 24 | 34 | 43 | 22 | 40 | 46 | 38 | 37 | 27 | 356 / 500 |
| PaliGemma-3B | Factorized AE | 42 | 27 | 45 | 27 | 30 | 18 | 38 | 11 | 28 | 30 | 296 / 500 |
| PaliGemma-3B | ReiVLA | 9 | 15 | 27 | 18 | 30 | 24 | 45 | 35 | 38 | 37 | 278 / 500 |
| PaliGemma-3B | LELE | 41 | 23 | 41 | 43 | 10 | 26 | 44 | 33 | 28 | 16 | 305 / 500 |

#### Object

| Backbone | Policy | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Total |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| SmolVLM2-500M | Factorized AE | 47 | 38 | 48 | 18 | 48 | 33 | 29 | 41 | 28 | 37 | 367 / 500 |
| SmolVLM2-500M | ReiVLA | 37 | 28 | 48 | 32 | 43 | 10 | 47 | 33 | 46 | 27 | 351 / 500 |
| SmolVLM2-500M | LELE | 38 | 38 | 43 | 17 | 48 | 26 | 43 | 25 | 49 | 24 | 351 / 500 |
| Qwen3-VL-2B | Factorized AE | 47 | 19 | 42 | 16 | 44 | 40 | 48 | 46 | 48 | 28 | 378 / 500 |
| Qwen3-VL-2B | ReiVLA | 41 | 11 | 43 | 8 | 28 | 12 | 30 | 37 | 27 | 35 | 272 / 500 |
| Qwen3-VL-2B | LELE | 29 | 5 | 46 | 20 | 18 | 40 | 32 | 40 | 45 | 44 | 319 / 500 |
| PaliGemma-3B | Factorized AE | 41 | 8 | 33 | 35 | 23 | 24 | 46 | 33 | 3 | 49 | 295 / 500 |
| PaliGemma-3B | ReiVLA | 24 | 17 | 46 | 39 | 50 | 22 | 43 | 45 | 28 | 25 | 339 / 500 |
| PaliGemma-3B | LELE | 34 | 18 | 40 | 6 | 35 | 31 | 48 | 43 | 49 | 33 | 337 / 500 |

#### Goal

| Backbone | Policy | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Total |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| SmolVLM2-500M | Factorized AE | 12 | 49 | 42 | 46 | 47 | 44 | 22 | 50 | 49 | 2 | 363 / 500 |
| SmolVLM2-500M | ReiVLA | 42 | 44 | 31 | 8 | 47 | 24 | 2 | 50 | 27 | 25 | 300 / 500 |
| SmolVLM2-500M | LELE | 11 | 45 | 39 | 43 | 50 | 33 | 25 | 50 | 46 | 30 | 372 / 500 |
| Qwen3-VL-2B | Factorized AE | 43 | 50 | 42 | 6 | 46 | 49 | 8 | 28 | 42 | 6 | 320 / 500 |
| Qwen3-VL-2B | ReiVLA | 49 | 49 | 40 | 3 | 50 | 8 | 13 | 0 | 49 | 1 | 262 / 500 |
| Qwen3-VL-2B | LELE | 41 | 49 | 43 | 40 | 46 | 32 | 15 | 50 | 48 | 29 | 393 / 500 |
| PaliGemma-3B | Factorized AE | 3 | 44 | 26 | 29 | 40 | 7 | 27 | 50 | 47 | 33 | 306 / 500 |
| PaliGemma-3B | ReiVLA | 2 | 47 | 42 | 0 | 46 | 1 | 16 | 50 | 27 | 27 | 258 / 500 |
| PaliGemma-3B | LELE | 6 | 47 | 30 | 14 | 42 | 40 | 29 | 32 | 44 | 42 | 326 / 500 |

#### Long (LIBERO-10)

| Backbone | Policy | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | Total |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| SmolVLM2-500M | Factorized AE | 9 | 30 | 32 | 4 | 0 | 39 | 0 | 2 | 1 | 3 | 120 / 500 |
| SmolVLM2-500M | ReiVLA | 11 | 4 | 28 | 32 | 5 | 10 | 0 | 11 | 0 | 4 | 105 / 500 |
| SmolVLM2-500M | LELE | 6 | 3 | 6 | 3 | 1 | 15 | 12 | 2 | 0 | 2 | 50 / 500 |
| Qwen3-VL-2B | Factorized AE | 5 | 6 | 33 | 18 | 4 | 25 | 0 | 6 | 0 | 3 | 100 / 500 |
| Qwen3-VL-2B | ReiVLA | 0 | 9 | 11 | 17 | 10 | 1 | 5 | 3 | 0 | 12 | 68 / 500 |
| Qwen3-VL-2B | LELE | 1 | 2 | 11 | 19 | 8 | 25 | 0 | 7 | 0 | 0 | 73 / 500 |
| PaliGemma-3B | Factorized AE | 2 | 18 | 21 | 26 | 1 | 38 | 0 | 7 | 0 | 19 | 132 / 500 |
| PaliGemma-3B | ReiVLA | 2 | 12 | 28 | 0 | 0 | 15 | 0 | 6 | 1 | 3 | 67 / 500 |
| PaliGemma-3B | LELE | 5 | 13 | 23 | 9 | 7 | 37 | 7 | 2 | 0 | 16 | 119 / 500 |

</details>

## What worked

At one Euler step on familiar tasks, REI-VLA completed **292/606 (48.2%)** paired starts versus **220/606 (36.3%)** for ProjectedAE. It led in four of six backbone–suite comparisons. At this setting the median relative increase in chunk latency across the six comparisons was **6.6%**.

![Archived REI-VLA versus ProjectedAE success across the six one-step comparisons. REI-VLA leads on both Qwen3-VL suites, SmolVLM2 LIBERO-Goal and PaliGemma LangGap](docs/assets/success.svg)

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
PYTHONPATH=. python tests/check_merge.py
python -m tests.check_schedule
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

# Seed-401 REI-VLA + FFN learning-rate schedule. One batch per update.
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

### Choose an action policy

For the time-conditioned Dense AE checkpoint used in the latency comparison, use `from alternating_reivla import DenseAE` and `policy = DenseAE(vlm)`. The older `ActionExpert` has a different time embedding and normalization.

For the historical matched-budget comparison, choose one policy per fresh backbone. This helper constructs the attention-only ReiVLA variant.

```python
from examples.matched import matched_policy

policy = matched_policy(vlm, 'ReiVLA')  # or 'LELE' or 'ActionExpert'
```

For standard LELE, use a fresh backbone and call
```python
from alternating_reivla import AlternatingReiVLA

policy = AlternatingReiVLA.from_vlm(vlm, dict(r=8, alpha=8), ae_dim=80)
```

The optional `matched_policy` setup uses [one rank per backbone](docs/supplement.md#matched-ranks) for all Q/K/V adapters in ReiVLA and LELE and for the expert projections in LELE. Dense AE uses full linear projections. The original constructors retain their standard settings. Checkpoints require the same ranks they were trained with.

Here are three alternative constructors for SmolVLM2-500M. Choose one line per **fresh** VLM instance. For other widths and budgets see [parameter counts](docs/supplement.md#parameter-counts).

```python
from projected_ae import ProjectedAE
from alternating_reivla import ActionExpert, AlternatingReiVLA

budget = 1_703_367
policy = ProjectedAE(vlm, budget, width=80)
# policy = ActionExpert(vlm)
# policy = AlternatingReiVLA.from_vlm(vlm, dict(r=8, alpha=8), ae_dim=80, attention_rank=8, budget=budget)
```

`ActionExpert(vlm)` uses one bias-free `nn.Linear` for each of Q, K, V and O at every layer. It reads the frozen VLM's cached K/V directly and applies RoPE only to new queries and keys. The expert keeps the SwiGLU widths from the rank-64 runs. The example budget applies only to the other two constructors. Earlier factorized AE checkpoints cannot be loaded directly into this dense expert. To construct the archived LIBERO rank-8 expert for those adapters, use `matched_policy(vlm, "FactorizedActionExpert")` from `examples.matched` with a fresh backbone.

All support `velocity`, `sample` and `generate_text`. ProjectedAE takes one state and an 8 × 7 action chunk. Original expert-only weight files load into `policy.expert` with `load_adapter`. New files saved from the wrapper load into the wrapper.

### Ask the VLM for a plan

`policy.generate_text(inputs, max_new_tokens=48, do_sample=False)` accepts a processor-formatted **text** prompt and returns only new token IDs. [The example](examples/policy.py) uses the appropriate chat template or PaliGemma task format and decodes the answer. It asks for the target, a visible cue and the next subgoal.

Before merging, the default text path shares the frozen weights with the action path. It has its own module structure and cache, so generation never toggles action adapters. Use `use_lora=True` to test the adapted language path. Calls on one instance must be serialized. A plan is an optional language output. To condition actions on it, include the plan explicitly in the instruction, rebuild the image–instruction inputs and evaluate that format separately.

A real SmolVLM2-500M CPU check with the trained object-control adapter matched all 10 generated tokens of the frozen model on one prompt, then produced a finite 8 × 7 chunk. A separate planning request on that frame returned just “A bowl of food.” Preserving language generation does not establish reliable visual planning.

## Scope of this release

- The original `VLARei0` methods remain available. The current `LoRAE` initializes both `B.weight` and `B.bias` to zero, so the adapter initially contributes zero. Loading trained tensors replaces both.
- The original `sample` defaults are `H=16, steps=8`. Examples explicitly choose `H=8, steps=1`. Both ReiVLA and LELE take state tensors shaped `[B, K, state_dim]`.
- The action code targets Transformers 4.57.6 with SDPA on one device. An additional 5.19.0 test hit an incompatible cache indexing API. Use the pinned environment.
- [Tests](tests/check_models.py) cover masking, prefix reuse, native attention agreement, gradients and independent text generation. [The supplement](docs/supplement.md) separates earlier prototypes and engineering timings from the trained policy comparisons.
