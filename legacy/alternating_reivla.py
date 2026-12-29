"""ReiVLA-style adapters for Qwen3-VL, SmolVLM2 and PaliGemma (Transformers 4.57)."""
import torch
from torch import nn
from torch.nn import functional as F
from .vla_rei0 import LoRAE, TimePosEncoder, VLARei0


def trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def projection(d_in, d_out, rank):
    if rank is None:
        return nn.Linear(d_in, d_out, bias=False)
    return nn.Sequential(nn.Linear(d_in, rank, bias=False),
                         nn.Linear(rank, d_out, bias=False))


def rotate(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


class ActionBlock(nn.Module):
    def __init__(self, attn, width, rank):
        super().__init__()
        self.head_dim = attn.head_dim
        self.groups = attn.num_key_value_groups
        self.scale = attn.scaling
        q_dim = attn.q_proj.out_features
        kv_dim = attn.k_proj.out_features

        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.q_proj = projection(width, q_dim, rank)
        self.k_proj = projection(width, kv_dim, rank)
        self.v_proj = projection(width, kv_dim, rank)
        self.o_proj = projection(q_dim, width, rank)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6) if hasattr(attn, 'q_norm') else nn.Identity()
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6) if hasattr(attn, 'k_norm') else nn.Identity()
        self.ffn_norm = nn.RMSNorm(width, eps=1e-6)

    def init_ffn(self, width, hidden, bias_count):
        self.w = nn.Linear(width, hidden, bias=False)
        self.u = nn.Linear(width, hidden, bias=False)
        self.v = nn.Linear(hidden, width, bias=False)
        # Как в контрольном AE, остаток бюджета — активные смещения FFN.
        self.bias = nn.Parameter(torch.zeros(bias_count)) if bias_count else None

    def forward(self, x, kv, mask, cos, sin):
        B, T, D = x.shape
        y = self.norm(x)
        shape = (B, T, -1, self.head_dim)
        q = self.q_norm(self.q_proj(y).view(shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(y).view(shape)).transpose(1, 2)
        v = self.v_proj(y).view(shape).transpose(1, 2)

        # K префикса уже повёрнут. RoPE нужен только для новых Q и K.
        prefix_k, prefix_v = kv
        q = rotate(q, cos, sin).to(prefix_k.dtype)
        k = rotate(k, cos, sin).to(prefix_k.dtype)
        k = torch.cat((prefix_k, k), dim=2)
        v = torch.cat((prefix_v, v.to(prefix_v.dtype)), dim=2)

        # GQA. Каждая KV-голова обслуживает свою группу query-голов.
        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)
        x = x + self.o_proj(h.transpose(1, 2).flatten(2).to(x.dtype))

        y = self.ffn_norm(x)
        gate = self.w(y)
        if self.bias is not None:
            gate = gate + F.pad(self.bias, (0, gate.shape[-1] - self.bias.numel()))
        return x + self.v(F.silu(gate) * self.u(y))


class AlternatingReiVLA(nn.Module):
    def __init__(self, vlm_model, pattern='LELE', lora_cfg=None,
                 state_dim=8, action_dim=7, ae_dim=128,
                 attention_rank=None, budget=None):
        super().__init__()
        vlm = getattr(vlm_model, 'model', vlm_model)
        self.kind = vlm.config.model_type
        if self.kind not in ('qwen3_vl', 'smolvlm', 'paligemma'):
            raise ValueError(f'Unsupported backbone: {self.kind}')
        self.decoder_name = 'text_model' if self.kind == 'smolvlm' else 'language_model'
        layers = getattr(vlm, self.decoder_name).layers
        if not pattern or set(pattern) - {'L', 'E'} or ae_dim % 2:
            raise ValueError('Use an L/E pattern and even ae_dim')
        self.pattern = (pattern * len(layers))[:len(layers)]
        if self.pattern[-1] != 'E':
            raise ValueError('The last layer must be E so every LoRA can affect the actions')
        if any(isinstance(m, LoRAE) for m in vlm.modules()):
            raise ValueError('Pass a fresh VLM instance for each policy')
        if attention_rank is not None and attention_rank < 1:
            raise ValueError('attention_rank must be positive or None')
        self.vlm = vlm.requires_grad_(False).eval()
        self.text_model = vlm_model.requires_grad_(False).eval()
        self.ae_layers = []
        self.blocks = nn.ModuleList()
        lora_cfg = lora_cfg or dict(r=8, alpha=8)
        for i, layer in enumerate(layers):
            attn = layer.self_attn
            if self.pattern[i] == 'L':
                for name in ('q_proj', 'k_proj', 'v_proj'):
                    setattr(attn, name, LoRAE(getattr(attn, name), **lora_cfg))
            else:
                self.ae_layers.append(i)
                self.blocks.append(ActionBlock(attn, ae_dim, attention_rank))

        self.state_encoder = nn.Linear(state_dim, ae_dim)
        self.action_encoder = nn.Linear(action_dim, ae_dim)
        self.t_pe = TimePosEncoder(ae_dim)
        self.time_mlp = nn.Sequential(nn.Linear(2 * ae_dim, ae_dim), nn.SiLU(),
                                      nn.Linear(ae_dim, ae_dim))
        self.norm = nn.RMSNorm(ae_dim, eps=1e-6)
        self.vel_head = nn.Linear(ae_dim, action_dim)
        self.tau_sampler = torch.distributions.Beta(1, 1.5)

        # SwiGLU: один скрытый канал стоит 3 * ae_dim весов.
        depth = len(self.blocks)
        hidden, extra, bias = 4 * ae_dim, 0, 0
        if budget is not None:
            units, bias = divmod(budget - trainable(self), 3 * ae_dim)
            hidden, extra = divmod(units, depth)
            if hidden < 1 or bias > units:
                raise ValueError('Insufficient budget. Reduce ae_dim or specify attention_rank.')
        for i, block in enumerate(self.blocks):
            size = hidden + int(i < extra)
            block.init_ffn(ae_dim, size, min(size, bias))
            bias -= min(size, bias)
        if budget is not None:
            assert trainable(self) == budget
        self.to(device=next(vlm.parameters()).device)

    apply_noise = VLARei0.apply_noise
    generate_text = VLARei0.generate_text

    def prefix(self, inputs, state, H):
        self.vlm.eval()
        if state.ndim == 2:
            state = state[:, None]
        B, K, _ = state.shape
        out = self.vlm(**inputs, use_cache=True, return_dict=True)
        cache = out.past_key_values
        kv = [cache[i] for i in self.ae_layers]
        del out
        P = cache.get_seq_length()
        mask = inputs['attention_mask'].bool()[:, None, :].expand(B, K + H, P)
        suffix = torch.ones(K + H, K + H, device=state.device, dtype=torch.bool)
        suffix[:K, K:] = False   # состояние не читает действия
        mask = torch.cat((mask, suffix.expand(B, -1, -1)), dim=-1)[:, None]

        pos = P + torch.arange(K + H, device=state.device)[None, :]
        if self.kind == 'qwen3_vl':
            pos = pos + self.vlm.rope_deltas  # своё смещение M-RoPE у каждого кадра
        elif self.kind == 'paligemma':
            pos = pos + 1
        decoder = getattr(self.vlm, self.decoder_name)
        cos, sin = decoder.rotary_emb(kv[0][0], pos)
        return self.state_encoder(state), kv, mask, cos[:, None], sin[:, None]

    def predict_velocity(self, noise_chunk, tau, context):
        state, kv, mask, cos, sin = context
        H = noise_chunk.shape[1]
        z = self.action_encoder(noise_chunk)
        t = self.t_pe(tau).expand(-1, H, -1)
        actions = self.time_mlp(torch.cat((z, t.to(z.dtype)), dim=-1))
        x = torch.cat((state, actions), dim=1)
        for block, pair in zip(self.blocks, kv, strict=True):
            x = block(x, pair, mask, cos, sin)
        return self.vel_head(self.norm(x[:, -H:]))  # [B, H, action_dim]

    def forward(self, inputs, state, noise_chunk, tau):
        context = self.prefix(inputs, state, noise_chunk.shape[1])
        return self.predict_velocity(noise_chunk, tau, context)

    def velocity(self, actionChunk, state, vlm_context):
        z, tau, target = self.apply_noise(actionChunk)
        return self(vlm_context, state, z, tau), target

    @torch.no_grad()
    def sample(self, state, vlm_context, H=8, steps=1):
        if steps < 1:
            raise ValueError('steps must be positive')
        context = self.prefix(vlm_context, state, H)
        z = state.new_empty(state.shape[0], H, self.vel_head.out_features).normal_()
        for step in range(steps):
            tau = z.new_full((z.shape[0],), step / steps)
            z = z + self.predict_velocity(z, tau, context) / steps
        return z


class ActionExpert(AlternatingReiVLA):
    def __init__(self, vlm_model, **kwargs):
        super().__init__(vlm_model, pattern='E', **kwargs)
