# How an action reads a VLM

[Overview](../README.md) · [Results](results.md) · [Code](../vla_rei0.py)

## One prefix, many noisy suffixes

An image and instruction form a prefix of length $P$. The native VLM builds one key/value pair per layer. Its usual multimodal mask governs this pass. The entire prefix can be cached because it never reads the state or actions. Each velocity evaluation receives $K$ state tokens and $H$ action tokens, usually 1 and 8.

Let $s$ be normalized proprioception, $a$ a demonstrated action chunk, and $z_t$ a noisy chunk. Two MLPs project them to decoder width $D$. The suffix input is

$$
X_t = [f_s(s)\,;\,f_a(z_t)+e(t)] \in \mathbb R^{B\times(K+H)\times D}.
$$

Concatenation is along the token axis. Both MLPs are Linear → SiLU → Linear with a 256-wide intermediate layer in the reported REI-VLA experiments. Each sine/cosine pair in $e(t)$ has period $p_i$ logarithmically spaced from 0.004 to 4.

## Shared projections

After the decoder's usual pre-attention normalization, each query, key or value projection acts on a token $x$ as

$$
y = W x + b + \frac{\alpha}{r}\left[B(Ax+b_A)+b_B\right].
$$

$W,b$ are frozen in the standard setup. $A,B$ and the adapter biases are trained. The **same** low-rank updates operate on both prefix and suffix. The original output projection, residuals and FFN stay in the decoder. A frozen weight still propagates gradients to its inputs. Detaching the prefix during training would remove a path into LoRA.

## Attention and rotary positions

At layer $\ell$, write $K_p,V_p$ for the cached prefix and $Q_s,K_s,V_s$ for the current suffix after native projections and any per-head norms. Let $R$ be the backbone's rotary transform at the suffix positions. Suppressing batch and head indices,

$$
Q=R Q_s,\quad K_{\mathrm{all}}=[K_p\,;\,R K_s],\quad V_{\mathrm{all}}=[V_p\,;\,V_s].
$$

$$
Y=\operatorname{softmax}\left(\gamma Q K_{\mathrm{all}}^\top+M\right)V_{\mathrm{all}}.
$$

$\gamma$ is the native attention scale, typically $1/\sqrt{d_h}$. With grouped-query attention each query head reads its assigned KV head. **The cache already contains rotated prefix keys.** Only new queries and keys receive RoPE. The physical slots for suffix tokens are $P+j$. In the tested Transformers version the logical position for token $j$ is $P+j$ for SmolVLM2, $P+j+1$ for PaliGemma and $P+j+\Delta_b$ for Qwen3-VL. The latter uses the per-sample multimodal offset captured at prefill. The cache length includes padded slots. The mask hides padding.

For a single rotary plane and aligned positions, $(R_i q)^\top R_j k=q^\top R_{j-i} k$. This is a geometric property of the rotation. It says nothing about whether a newly trained query is semantically aligned with its key.

![Suffix visibility for two states and four actions](assets/attention.svg)

The additive mask has shape $[B,1,K+H,P+K+H]$. Visible entries are zero. Blocked entries use the most negative finite value of the attention dtype. The native expert uses the equivalent Boolean mask with true for visible.

| Query | Valid prefix | Padded prefix | All state | All noisy actions |
|---|---|---|---|---|
| State | Yes | No | Yes | No |
| Action | Yes | No | Yes | Yes |

This bidirectional action block predicts one whole chunk. The text path retains the VLM's native generation mask.

## Three ways to use the cache

### ProjectedAE

![Historical projected action expert](assets/projected.svg)

The [historical baseline](../projected_ae.py) learns one context map shared across the decoder layers. At each position it concatenates each KV head's key and value, flattens the heads and projects the result into eight expert heads.

$$
[\tilde k_j,\tilde v_j] = C\,\operatorname{vec}_{h}([R_j k_{j,h},v_{j,h}])+b_C.
$$

The expert uses learned positions on the suffix. This is a legitimate learned representation. An arbitrary $C$ can mix values, frequencies and heads. Even a key-only map $C_K$ would need $C_K R_j=R'_j C_K$ to preserve a specified rotation exactly. The baseline does not impose that constraint. No rollout here isolates the effect of this projection.

### ActionExpert

![Native-key reference expert](assets/native.svg)

The [native expert](../alternating_reivla.py) emits queries and suffix keys in the VLM head layout, uses the native angular positions, and reads cached K/V directly. It also changes the FFN, time embedding and suffix projections. A comparison with ProjectedAE therefore changes several factors at once.

### AlternatingReiVLA

![Alternating LoRA and expert layers](assets/lele.svg)

The VLM still computes every prefix layer. For a repeating `LELE` pattern, the odd layers (1-based) adapt QKV on the prefix and the even layers expose K/V to an expert block. The suffix traverses only the expert blocks. The last layer must be E so that every earlier L can influence the action loss. The pattern is an architectural hypothesis. The archived trials do not establish its success rate.

## Flow matching

With $\epsilon \sim \mathcal N(0,I)$ and $t \sim \mathrm{Beta}(1,1.5)$,

$$
z_t=(1-t)\epsilon+t a,\qquad u_t=a-\epsilon.
$$

$$
\mathcal L=\mathbb E\left[\Vert v_\theta(z_t,s,p,t)-u_t\Vert_2^2/(H d_a)\right].
$$

The velocity head reads the final $H$ suffix states. At inference, Euler integration starts at noise. For $n=0,\ldots,N-1$,

$$
z_{n+1}=z_n+\frac{1}{N} v_\theta(z_n,s,p,n/N).
$$

Each step appends suffix keys only to a temporary cache. Reusing the previous noisy suffix would change both the positions and visible keys. The action cost is one multimodal prefill plus $N$ suffix evaluations. Text planning costs a separate prefill and autoregressive decoding. The integration loop shares weights over time. It does not recursively apply a transformer layer within one evaluation.

## Related designs

[π₀](https://arxiv.org/abs/2410.24164) motivates flow matching and a separate action expert. [OpenPI's implementation](https://github.com/Physical-Intelligence/openpi/blob/main/src/openpi/models/gemma.py) illustrates joint attention across streams. The experts in this repository are local comparators. [VLM2VLA](https://vlm2vla.github.io/) represents actions in natural language. REI-VLA keeps action chunks continuous and reserves the original token head for language. No head-to-head result against either published system is reported here.
