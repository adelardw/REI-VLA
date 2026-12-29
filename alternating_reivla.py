"""ReiVLA-style adapters for Qwen3-VL, SmolVLM2 and PaliGemma (Transformers 4.57)."""
import torch
from torch import nn
from torch.nn import functional as F
from vla_rei0 import LoRAE, TimePosEncoder, VLARei0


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

    def attention(self, y, kv, mask, cos, sin):
        B, T, _ = y.shape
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
        return self.o_proj(h.transpose(1, 2).flatten(2).to(y.dtype))

    def feed_forward(self, y):
        gate = self.w(y)
        if self.bias is not None:
            gate = gate + F.pad(self.bias, (0, gate.shape[-1] - self.bias.numel()))
        return self.v(F.silu(gate) * self.u(y))

    def forward(self, x, kv, mask, cos, sin):
        x = x + self.attention(self.norm(x), kv, mask, cos, sin)
        return x + self.feed_forward(self.ffn_norm(x))


class AdaptiveRMSNorm(nn.Module):
    def __init__(self, width, gated=True):
        super().__init__()
        self.parts = 3 if gated else 2
        self.modulation = nn.Linear(width, self.parts * width)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x, condition):
        parts = self.modulation(condition).chunk(self.parts, dim=-1)
        y = F.rms_norm(x.float(), (x.shape[-1],), eps=1e-6)
        normalized = (y * (1 + parts[0].float()) + parts[1].float()).to(x.dtype)
        return normalized, parts[2] if self.parts == 3 else None


class AdaptiveActionBlock(ActionBlock):
    def __init__(self, attn, width):
        super().__init__(attn, width, rank=None)
        self.norm = AdaptiveRMSNorm(width)
        self.ffn_norm = AdaptiveRMSNorm(width)

    def forward(self, x, kv, mask, cos, sin, condition):
        y, gate = self.norm(x, condition)
        x = x + gate * self.attention(y, kv, mask, cos, sin)
        y, gate = self.ffn_norm(x, condition)
        return x + gate * self.feed_forward(y)



class AlternatingReiVLA(VLARei0):
    """L adapts the prefix. E reads the corresponding VLM cache for actions."""

    def __init__(self, vlm_model, lora_cfg, decoder_name=None, vlm_dim=None,
                 state_dim=8, action_dim=7, ae_dim=128, pattern='LELE',
                 attention_rank=None, budget=None):
        vlm = getattr(vlm_model, 'model', vlm_model)
        kind = vlm.config.model_type
        decoder_name = decoder_name or ('text_model' if kind == 'smolvlm' else 'language_model')
        layers = getattr(vlm, decoder_name).layers
        if pattern != 'LELE' or len(layers) % 2:
            raise ValueError('LELE needs an even number of layers')
        if ae_dim < 2 or ae_dim % 2:
            raise ValueError('Use a positive even expert width')
        if any(isinstance(m, LoRAE) for m in vlm.modules()):
            raise ValueError('Pass a fresh VLM without LoRA')

        # Входы и голова из ReiVLA работают в ширине эксперта.
        super().__init__(vlm, lora_cfg, decoder_name=decoder_name, vlm_dim=ae_dim, ffn_name=None,
                         state_dim=state_dim, action_dim=action_dim)
        self.kind = kind
        self.decoder_name = decoder_name
        self.pattern = 'LE' * (len(layers) // 2)
        self.ae_layers = list(range(1, len(layers), 2))
        self.blocks = nn.ModuleList()
        for i in self.ae_layers:
            attn = layers[i].self_attn
            # В E оставляем исходные проекции префикса. LoRA остаётся только в L.
            for name in ('q_proj', 'k_proj', 'v_proj'):
                setattr(attn, name, getattr(attn, name).layer)
            self.blocks.append(ActionBlock(attn, ae_dim, attention_rank))

        self.norm = nn.RMSNorm(ae_dim, eps=1e-6)
        hidden, extra, bias = 4 * ae_dim, 0, 0
        if budget is not None:
            units, bias = divmod(budget - trainable(self), 3 * ae_dim)
            hidden, extra = divmod(units, len(self.blocks))
            if hidden < 1 or bias > units:
                raise ValueError('Insufficient budget for LELE')
        for i, block in enumerate(self.blocks):
            size = hidden + int(i < extra)
            block.init_ffn(ae_dim, size, min(size, bias))
            bias -= min(size, bias)
        self.to(self.device)

    def predict_velocity(self, noise_chunk, state, tau, cache, attention_mask):
        t = self.t_pe(tau.to(self.device))
        H = noise_chunk.shape[1]
        state_embed = self.state_encoder(state.to(self.device))
        action_embed = self.action_encoder(noise_chunk.to(self.device)) + t
        x = torch.cat([state_embed, action_embed], dim=1)

        pos = cache.get_seq_length() + torch.arange(x.shape[1], device=x.device)[None, :]
        if self.kind == 'qwen3_vl':
            pos = pos + self.vlm.rope_deltas
        elif self.kind == 'paligemma':
            pos = pos + 1
        cos, sin = self.decoder.rotary_emb(cache[0][0], pos)
        for i, block in zip(self.ae_layers, self.blocks, strict=True):
            x = block(x, cache[i], attention_mask, cos[:, None], sin[:, None])
        return self.vel_head(self.norm(x))[:, -H:, :]

    def forward(self, inputs, state, noise_chunk, tau):
        if state.ndim == 2:
            state = state[:, None]
        cache = self.prefix(inputs)
        mask = self.attention_mask(inputs['attention_mask'], state.shape[1],
                                   noise_chunk.shape[1], cache[0][0].dtype)
        return self.predict_velocity(noise_chunk, state, tau, cache, mask)


class ActionExpert(nn.Module):
    """Dense action attention at every VLM layer, with the original SwiGLU FFNs."""

    adaptive = False

    def __init__(self, vlm_model, state_dim=8, action_dim=7, ae_dim=None):
        super().__init__()
        vlm = getattr(vlm_model, 'model', vlm_model)
        self.kind = vlm.config.model_type
        if self.kind not in ('qwen3_vl', 'smolvlm', 'paligemma'):
            raise ValueError(f'Unsupported backbone: {self.kind}')
        if any(isinstance(m, LoRAE) for m in vlm.modules()):
            raise ValueError('Pass a fresh VLM instance for ActionExpert')
        self.decoder_name = 'text_model' if self.kind == 'smolvlm' else 'language_model'
        layers = getattr(vlm, self.decoder_name).layers
        if ae_dim is None:
            ae_dim = 80 if self.kind == 'smolvlm' else 128
        if ae_dim <= 0 or ae_dim % 2:
            raise ValueError('ae_dim must be positive and even')

        # Сохраняем FFN из экспериментов r=64, независимо от размера новых Q/K/V/O.
        # (модель, число слоёв, ширина AE) -> (ширина FFN, слоёв с +1 каналом, смещения)
        hidden, extra, bias = {
            ('smolvlm', 32, 80): (496, 12, 16),
            ('qwen3_vl', 28, 128): (701, 25, 256),
            ('paligemma', 18, 128): (751, 4, 0),
        }.get((self.kind, len(layers), ae_dim), (4 * ae_dim, 0, 0))

        self.vlm = vlm
        self.text_model = vlm_model.requires_grad_(False).eval()
        self.adapted_model = self.text_model
        self.pattern = 'E' * len(layers)
        self.ae_layers = list(range(len(layers)))
        self.blocks = nn.ModuleList()
        for i, layer in enumerate(layers):
            # Каждая проекция — один nn.Linear без промежуточного слоя.
            if self.adaptive:
                block = AdaptiveActionBlock(layer.self_attn, ae_dim)
            else:
                block = ActionBlock(layer.self_attn, ae_dim, rank=None)
            block.init_ffn(ae_dim, hidden + int(i < extra), bias if i == 0 else 0)
            self.blocks.append(block)

        self.state_encoder = nn.Linear(state_dim, ae_dim)
        self.action_encoder = nn.Linear(action_dim, ae_dim)
        if self.adaptive:
            periods = 0.004 * 1000 ** torch.linspace(0, 1, ae_dim // 2)
            self.register_buffer('time_periods', periods)
            self.time_mlp = nn.Sequential(nn.Linear(ae_dim, ae_dim), nn.SiLU(),
                                          nn.Linear(ae_dim, ae_dim), nn.SiLU())
            self.norm = AdaptiveRMSNorm(ae_dim, gated=False)
        else:
            self.t_pe = TimePosEncoder(ae_dim)
            self.time_mlp = nn.Sequential(nn.Linear(2 * ae_dim, ae_dim), nn.SiLU(),
                                          nn.Linear(ae_dim, ae_dim))
            self.norm = nn.RMSNorm(ae_dim, eps=1e-6)
        self.vel_head = nn.Linear(ae_dim, action_dim)
        self.tau_sampler = torch.distributions.Beta(1, 1.5)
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


class DenseAE(ActionExpert):
    """Time-conditioned dense expert used for LIBERO pi05-state checkpoints."""
    adaptive = True

    def predict_velocity(self, noise_chunk, tau, context):
        state, kv, mask, cos, sin = context
        H = noise_chunk.shape[1]
        # The local flow runs noise -> actions; OpenPI conditions on the remaining noise time.
        phase = (1 - tau.reshape(-1, 1).float()) * (2 * torch.pi / self.time_periods)
        condition = self.time_mlp(torch.cat([phase.sin(), phase.cos()], dim=-1))[:, None, :]
        x = torch.cat((state, self.action_encoder(noise_chunk)), dim=1)
        for block, pair in zip(self.blocks, kv, strict=True):
            x = block(x, pair, mask, cos, sin, condition)
        x, _ = self.norm(x[:, -H:], condition)
        return self.vel_head(x)
