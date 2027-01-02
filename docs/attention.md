# REI-VLA attention, layer by layer

[Overview](../README.md) · [Results](results.md) · [Policy implementation](../vla_rei0.py) · [Equation checks](../tests/check_attention.py)

[Action passes](#action-generation) · [Text passes](#text-generation) · [Inside the block](#a-complete-decoder-block) · [Mask matrices](#how-the-masks-are-built)

## Symbols and dimensions

The example uses a batch of $B$ observations, one robot state and a horizon of eight. Each formula below describes a single layer unless stated otherwise. Brackets with a semicolon concatenate positions. Batch and head indices are suppressed in the equations.

| Symbol | Meaning | Example shape |
|:--|:--|:--|
| $P$ | Image features and instruction embeddings in the native VLM order | $B\times p\times D$ |
| $s$ | Normalized robot state, before encoding | $B\times 1\times 8$ |
| $z_t$ | Current noisy actions at flow time $t$ | $B\times 8\times 7$ |
| $S,Z_t$ | Encoded state and action tokens | $B\times 1\times D$ and $B\times 8\times D$ |
| $H_{D,t}$ | Continuous suffix $[S;Z_t]$ | $B\times 9\times D$ |
| $D,d$ | Decoder width and width of one attention head | From the backbone |
| $h_q,h_{kv}$ | Number of query heads and number of key/value heads | From the backbone |
| $C$ | Image and processor-formatted input to the language call | $B\times c\times D$ |
| $y_j$ | The $j$-th output token ID from the language call | One ID per sequence |
| $T_j$ | The $c+j$ positions in the language history, including $C$ | $B\times(c+j)\times D$ at the embedding layer |

The image passes through the backbone's native vision encoder and multimodal projector. The VLM handles placement of image features and language embeddings. The prefix length $p$ includes any padding. The language input can use a different template and length $c$.

## What changes in Q, K and V?

The decoder first applies its usual input normalization. For a normalized hidden vector $x_i$ at position $i$, projection $F$ denotes one of $Q,K,V$. The base projection and the learned change in `LoRAE.forward` are

$$
f_F^0(x_i)=W_Fx_i+b_F,\qquad
\Delta_F(x_i)=\frac{\alpha}{r}\left[B_F(A_Fx_i+b_{A,F})+b_{B,F}\right].
$$

Here $A_F$ maps $D$ inputs to $r$ features, and $B_F$ maps those features to $h_q d$ outputs for queries or $h_{kv}d$ for keys and values. The main configuration uses $r=\alpha=24$. Archived attention-only experiments include rank 8. A base bias is zero if absent. Each layer and projection has separate parameters.

| Call | Prefix projections | New token projections | What is retained |
|:--|:--|:--|:--|
| `sample()` | $f_F^0+\Delta_F$ | $f_F^0+\Delta_F$ | Prefix K/V only |
| `generate_text(use_lora=False)` | $f_F^0$ | $f_F^0$ | Input and generated text K/V |
| `generate_text(use_lora=True)` | $f_F^0+\Delta_F$ | $f_F^0+\Delta_F$ | Fresh input and generated text K/V |

A query specifies what information a position seeks. A key determines how well another position matches that query. The value carries the information to average. Head $a$ uses KV head $b=\lfloor a/(h_q/h_{kv})\rfloor$ with zero-based numbering. This is grouped-query attention. After head splitting and the query/key norms, the per-head vectors are

$$
q_i^a=R_i N_Q(f_Q(x_i)^a),\qquad k_i^b=R_i N_K(f_K(x_i)^b),\qquad v_i^b=f_V(x_i)^b.
$$

$N_Q,N_K$ are per-head RMS norms in Qwen3-VL and identities in the other two tested backbones. $R_i$ is the native rotary embedding. The query and key receive a rotation. The value does not. Stack the transposed vectors as rows of $Q,K,V$.

$$
L_{ij}=\frac{(q_i^a)^\top k_j^b}{\sqrt d}+M_{ij},\quad
w_{ij}=\frac{\exp L_{ij}}{\sum_u\exp L_{iu}},\quad
o_i^a=\sum_j w_{ij}v_j^b.
$$

The scale $\gamma=1/\sqrt d$ uses the **per-head** width. If the dot products are $[16,8,24]$ and $d=64$, the scaled logits are $[2,1,3]$. Blocking the last position adds $[0,0,-\infty]$. The resulting weights are about $[0.731,0.269,0]$, so the largest raw score contributes nothing in this example.

## A complete decoder block

Let $X^\ell$ be the hidden states of just the new positions entering layer $\ell$. On prefill this is the whole prefix. On an action update it is the state followed by the current noisy actions. On a cached text step it is one token. The projection input is $x=\mathrm{RMSNorm}_1(X^\ell)$. For clarity the equations below omit batch indices.

### A layer reads exactly one cache entry

For each layer, build K and V by stacking the previous keys and values with the freshly projected ones. Q covers only the new positions. Prefix keys already contain their positional rotations.

| Pass | Queries | Previously stored K/V | New K/V | Keep after the pass |
|:--|:--|:--|:--|:--|
| Action prefill | $P$ | Empty | $P$ | $P$ |
| Euler step $n$ | $U_n$ | $P$ | $U_n$ | $P$ |
| Text prefill | $C$ | Empty | $C$ | $C$ |
| Predict $y_{j+1}$ for $j\ge1$ | $y_j$ | $C,y_1,\ldots,y_{j-1}$ | $y_j$ | $C,y_1,\ldots,y_j$ |

The entries here denote token positions. The cache stores projected tensors for those positions, separately at each layer. It never contains queries. Two neighboring layers have distinct projections and distinct cache entries.

### From per-head attention to a new hidden state

Let $Y^a$ be the weighted sum of values at every current position in head $a$. The feature width after head concatenation is $h_q d$. The output projection restores width $D$. The first residual adds the **unnormalized input** to that projection.

$$
O^\ell=\mathrm{OutProj}^\ell([Y^1,\ldots,Y^{h_q}]),\qquad G^\ell=X^\ell+O^\ell.
$$

The second RMSNorm is applied to $G^\ell$ before the original gated MLP. The gate and up projections widen the feature axis, $\phi$ applies the configured activation, and $\odot$ is an elementwise product. The down projection restores decoder width. The second residual adds this result to $G^\ell$.

$$
R^\ell=\mathrm{RMSNorm}_2^\ell(G^\ell),\quad F^\ell=\phi(\mathrm{Gate}^\ell(R^\ell))\odot\mathrm{Up}^\ell(R^\ell).
$$

$$
X^{\ell+1}=G^\ell+\mathrm{Down}^\ell(F^\ell).
$$

Gate, Up and Down use the same LoRA formula as Q, K and V, each with its own input and output dimensions. For merged action inference every projection uses $W_F^\prime=W_F+(\alpha/r) B_F A_F$ and $b_F^\prime=b_F+(\alpha/r)(B_F b_{A,F}+b_{B,F})$. For text, each projection subtracts its adapter update, including the bias terms. Rounding can affect the result.

Attention mixes positions. The FFN processes each position independently. During the prefix pass these updated states feed the next layer, which creates its own K/V. During a suffix pass only the new hidden states continue through the decoder. Native model-specific operations stay active, including Gemma input scaling and Qwen3-VL's extra visual features at selected image-input layers.

After all $L$ blocks, apply the backbone's final decoder norm. The next sections show how each path uses that output.

## Action generation

![The decoder applies low-rank updates to the prompt queries, keys and values. At each Euler step, each layer reads its own rotated prompt keys and unrotated values. The velocity head updates all eight actions together.](assets/action-decoder-e97952f1.svg)

Two arguments carry the diagram’s inputs into the decoder in [`predict_velocity()`](../vla_rei0.py#L204-L258). `inputs_embeds` supplies nine positions to the decoder. `past_key_values` supplies a different pair of prompt tensors to each layer. In the diagram, $X_D$ denotes that layer’s normalized state and action rows. The first layer starts from encoded inputs. Later layers receive the previous layer’s updated rows, which already carry information from the prompt.

### Build the prefix once

Follow the blue arrow in the action diagram. For example, layer 3 saves the keys it rotated and the values it projected **before** its attention operation. At every Euler step, layer 3 takes those same keys and values from its cache. Its new queries come from the state and action positions output by layer 2 for that step.

`prefix()` runs the image and task instruction through the VLM with LoRA active. At layer $\ell$, cache $K_P^\ell,V_P^\ell$ from that layer's normalized input. Prefix queries matter because their attention updates the hidden states used to construct later layers' caches. A prefix key in the cache already contains its rotation. The same layer's cache is read at every Euler step.

### Encode the suffix

`state_encoder` and `action_encoder` are distinct Linear → SiLU → Linear networks with intermediate width 256. For $k$ state tokens and $H$ action positions,

$$
S=f_s(s),\qquad Z_t=f_a(z_t)+e(t),\qquad H_{D,t}=[S;Z_t]\in\mathbb R^{B\times(k+H)\times D}.
$$

The time vector $e(t)$ has alternating sine and cosine components of $2\pi t/p_i$, with periods $p_i$ logarithmically spaced from 0.004 to 4. It is broadcast across actions only. The first suffix hidden state is $H_{D,t}$. Subsequent layers use their own incoming hidden states.

### Attend to the matching prefix layer

$$
Y_D^\ell=\mathrm{softmax}\left(
\frac{Q_D^\ell[K_P^\ell;K_D^\ell]^\top}{\sqrt d}+M_D
\right)[V_P^\ell;V_D^\ell].
$$

| Tensor | Shape before broadcasting |
|:--|:--|
| Suffix queries $Q_D$ | $[B,h_q,k+H,d]$ |
| Cached $K_P$ and $V_P$ | $[B,h_{kv},p,d]$ each |
| New $K_D$ and $V_D$ | $[B,h_{kv},k+H,d]$ each |
| Attention scores | $[B,h_q,k+H,p+k+H]$ |
| Additive mask $M_D$ | $[B,1,k+H,p+k+H]$ |

The physical cache slot of suffix token $j$ is $p+j$ for zero-based $j$. Under the tested Transformers version the logical position is $p+j$ on SmolVLM2, $p+j+1$ on PaliGemma and $p+j+\Delta_b$ on Qwen3-VL. Here $\Delta_b$ is the per-sample multimodal offset saved at prefill. Cached keys are never rotated a second time.

For a single rotary plane at aligned positions, $(R_i q)^\top R_j k=q^\top R_{j-i} k$. This identity alone does not guarantee that a trained query identifies the intended object.

### From attention to actions

After the final normalization let $h_Z$ be the last $H$ hidden states. The learned velocity head returns $v_n=h_Z W_v^\top+b_v$ at $t_n=n/N$. Here $W_v$ belongs to the velocity head, distinct from the attention value matrix $W_V$. See [Flow matching](#flow-matching) for the Euler loop and training target.

## Text generation

![Text generation with LoRA off during prefill and decoding. Prefill produces the first token. Each decoding step extends the cache by one position.](assets/text-decoder-4199bf9a.svg)

`generate_text` calls the full model's native `generate` with its own image and language inputs. The first pass computes $C$. At $j=0$ the last position of $C$ predicts $y_1$. For $j\ge 1$, the newly supplied $y_j$ adds one key and one value per layer to the text cache. With $T_j=[C;y_1;\ldots;y_j]$,

$$
K_{T_j}=[K_C;K_{y_1};\ldots;K_{y_j}],\qquad V_{T_j}=[V_C;V_{y_1};\ldots;V_{y_j}].
$$

Let $Q_{\mathrm{last}}$ be a single $1\times d$ query row. Only the last output position is needed for next-token prediction.

$$
Y_{\mathrm{last}}^\ell=\mathrm{softmax}\left(
\frac{Q_{\mathrm{last}}^\ell(K_{T_j}^\ell)^\top}{\sqrt d}+m_{\mathrm{last}}
\right)V_{T_j}^\ell.
$$

For that row, one head computes $1\times(c+j)$ scores. After the full decoder and final normalization, the original language head produces vocabulary logits from $h_{\mathrm{last}}$.

$$
p(y_{j+1}\mid C,y_{1:j})=\mathrm{softmax}_{\mathrm{vocab}}\left(\mathrm{LMHead}(h_{\mathrm{last}})\right).
$$

The example uses greedy decoding. Explicit generation settings may further constrain or sample from the logits. The wrapper returns only new token IDs. By default, the text model shares the backbone parameters and uses its own unadapted projections and cache. With different projection weights the text cache cannot be assumed equal to the action cache, even when the image and wording match.

## How the masks are built

Each row identifies a query and each column a group of keys. A zero leaves a score unchanged. A blocked score receives $-\infty$ in the equations. In code, `attention_mask` uses the lowest finite value of the attention dtype.

**Action mask** $M_D$. Let $B_n$ be $n$ copies of the prefix padding row, zero on valid input and $-\infty$ on padding. The first $k$ rows update state and the next $H$ rows update actions.

| Query ↓ / key → | Image + instruction | State | Noisy actions |
|:--|:--|:--|:--|
| State | $B_k$ | $0_{k\times k}$ | $-\infty_{k\times H}$ |
| Noisy actions | $B_H$ | $0_{H\times k}$ | $0_{H\times H}$ |

State cannot see any action. Actions can read one another in both directions because the whole input chunk is noisy. The prefix was computed separately and cannot read either suffix block.

**Text mask** $M_{\mathrm{text}}$. For a history of $j$ answer tokens, let $B^C_j$ repeat the padding row for $C$. In the answer block $L$, query $i$ sees key $u$ when $u\le i$. Entries above the diagonal are blocked.

| Query ↓ / key → | Image + question | Answer |
|:--|:--|:--|
| Image + question | $M_C$ | $-\infty_{c\times j}$ |
| Answer | $B^C_j$ | $L_{j\times j}$ |

$M_C$ is the native multimodal prefix mask. In our inference checks it is causal on SmolVLM2 and Qwen3-VL. PaliGemma input positions can read all valid input positions. Generated answer rows are causal in all three. With a KV cache, future text keys have not yet been created. The decoder only needs the current row after prefill. The token $y_i$ is allowed to see itself because its hidden state predicts $y_{i+1}$.

## Numerical verification

[Run the independent calculation](../tests/check_attention.py) with `python -m tests.check_attention`. The test reconstructs projections, rotary coordinates, K/V concatenation, visible rows, softmax and the output projection. It uses the backbone's own normalization and rotary angles. It checks every valid query row against the corresponding decoder layer with nonzero adapter weights, including left padding and two different cache lifetimes.

After verifying attention, the test recomputes both residual additions and the gated MLP. It checks which output head ran and records the number of query and key positions in the first layer. These are maximum absolute errors over valid positions in four layers, measured in float32.

| Tiny CPU configuration | Actions · attention | Actions · full block | Text · attention | Text · full block |
|:--|--:|--:|--:|--:|
| SmolVLM2 | 3.35e−8 | 2.38e−7 | 9.31e−9 | 2.98e−8 |
| Qwen3-VL | 5.22e−8 | 1.19e−7 | 1.12e−8 | 1.49e−8 |
| PaliGemma | 3.73e−8 | 9.54e−7 | 1.12e−8 | 4.47e−8 |

The three implementations produced the same per-head shapes with eight input slots, including padding. Two Euler steps gave 8 × 8 → 9 × 17 → 9 × 17. Three generated text tokens gave 8 × 8 → 1 × 9 → 1 × 10. The action call ran the velocity head twice. The language call ran the LM head three times. These checks measure numerical agreement. Rollout performance is reported separately.

## Three ways to use the cache

### ProjectedAE

![Historical projected action expert](assets/projected.svg)

The [historical baseline](../projected_ae.py) learns one context map shared across the decoder layers. At each position it concatenates each KV head's cached key and value, flattens the heads and projects the result into eight expert heads. The stored key $k_{j,h}$ already includes RoPE.

$$
[\tilde k_j,\tilde v_j] = W_{\mathrm{ctx}}\mathrm{vec}_{h}([k_{j,h},v_{j,h}])+b_{\mathrm{ctx}}.
$$

The expert uses learned positions on the suffix. This is a legitimate learned representation. The projection can mix values, frequencies and heads. Even a key-only map $C_K$ would need $C_K R_j=R'_j C_K$ to preserve a specified rotation exactly. The baseline does not impose that constraint. No rollout here isolates the effect of this projection.

### ActionExpert

![Native-key reference expert](assets/native.svg)

The [native expert](../alternating_reivla.py) emits queries and suffix keys in the VLM head layout, uses the native angular positions, and reads cached K/V directly. It also changes the FFN, time embedding and suffix projections. A comparison with ProjectedAE therefore changes several factors at once.

### AlternatingReiVLA

![Alternating LoRA and expert layers](assets/lele.svg)

LELE inherits the ReiVLA encoders, additive time embedding, mask, noise sampler and Euler loop. The encoder outputs and velocity head use the expert width. The VLM still computes every prefix layer. For a repeating `LELE` pattern, the odd layers (1-based) adapt QKV on the prefix and the even layers expose K/V to an expert block. The suffix traverses only the expert blocks. The last layer must be E so that every earlier L can influence the action loss. The pattern is an architectural hypothesis. The archived trials do not establish its success rate.

## Flow matching

With $\epsilon \sim \mathcal N(0,I)$ and $t \sim \mathrm{Beta}(1,1.5)$,

$$
z_t=(1-t)\epsilon+t a,\qquad u_t=a-\epsilon.
$$

$$
\mathcal L=\mathbb E\left[\Vert v_\theta(z_t,s,p,t)-u_t\Vert_2^2/(H d_a)\right].
$$

ReiVLA and LELE apply the velocity head to the suffix and keep the last $H$ outputs. At inference, Euler integration starts at noise. For $n=0,\ldots,N-1$,

$$
z_{n+1}=z_n+\frac{1}{N} v_\theta(z_n,s,p,n/N).
$$

Each step appends suffix keys only to a temporary cache. Reusing the previous noisy suffix would change both the positions and visible keys. The action cost is one multimodal prefill plus $N$ suffix evaluations. Text planning costs a separate prefill and autoregressive decoding. The integration loop shares weights over time. It does not recursively apply a transformer layer within one evaluation.

## Related designs

[π₀](https://arxiv.org/abs/2410.24164) motivates flow matching and a separate action expert. [OpenPI's implementation](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/gemma.py) illustrates joint attention across streams. The experts in this repository are local comparators. [VLM2VLA](https://vlm2vla.github.io/) represents actions in natural language. REI-VLA keeps action chunks continuous and reserves the original token head for language. No head-to-head result against either published system is reported here.
