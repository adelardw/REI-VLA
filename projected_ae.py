"""Historical comparator. The VLM is frozen and all prefix LoRA layers are off."""
import torch
from torch import nn
from torch.nn import functional as F
from legacy.vla_rei0 import LoRAE, TimePosEncoder, VLARei0

HORIZON = 8


def n_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class FlowBlock(nn.Module):
    def __init__(self, width, hidden, extra_bias=0):
        super().__init__()
        self.norm = nn.RMSNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ffn_norm = nn.RMSNorm(width)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)
        self.bias = nn.Parameter(torch.zeros(extra_bias)) if extra_bias else None

    def forward(self, x, prefix, mask):
        b, length, width = x.shape
        q, k, v = (t.reshape(b, length, 8, width // 8).transpose(1, 2)
                   for t in self.qkv(self.norm(x)).chunk(3, dim=-1))
        keys, values = prefix
        h = F.scaled_dot_product_attention(q, torch.cat((keys, k), dim=2),
                                           torch.cat((values, v), dim=2), attn_mask=mask)
        x = x + self.out(h.transpose(1, 2).reshape(b, length, width))
        h = self.up(self.ffn_norm(x))
        if self.bias is not None:
            h = h + F.pad(self.bias, (0, h.shape[-1] - self.bias.numel()))
        return x + self.down(F.silu(h))


class FlowActionExpert(nn.Module):
    def __init__(self, kv_width, budget, depth, width=256, state_dim=8):
        super().__init__()
        self.state_encoder = nn.Linear(state_dim, width)
        self.action_encoder = nn.Linear(7, width)
        self.time = TimePosEncoder(width)
        self.positions = nn.Parameter(torch.empty(HORIZON + 1, width))
        nn.init.normal_(self.positions, std=0.02)
        self.context = nn.Linear(2 * kv_width, 2 * width)
        self.norm = nn.RMSNorm(width)
        self.head = nn.Linear(width, 7)
        fixed = n_params(self) + depth * (4 * width * width + 2 * width)
        hidden_sum, bias = divmod(budget - fixed, 2 * width)
        hidden, wider_layers = divmod(hidden_sum, depth)
        assert hidden > 0, (budget, fixed, hidden)
        blocks = []
        for index in range(depth):
            units = hidden + int(index < wider_layers)
            bias_count = min(bias, units)
            blocks.append(FlowBlock(width, units, bias_count))
            bias -= bias_count
        assert bias == 0
        self.blocks = nn.ModuleList(blocks)
        assert n_params(self) == budget

    def prepare(self, state, cache, mask):
        if len(cache) != len(self.blocks):
            raise ValueError("Expected one VLM cache entry per action expert block")
        prefix = []
        for k, v in cache:
            h = torch.cat((k, v), dim=-1).transpose(1, 2).flatten(2).float()
            batch, length, _ = h.shape
            keys, values = (t.reshape(batch, length, 8, -1).transpose(1, 2)
                            for t in self.context(h).chunk(2, dim=-1))
            prefix.append((keys, values))
        return self.state_encoder(state), prefix, mask == 0

    def velocity(self, z, tau, context):
        state, prefix, mask = context
        x = torch.cat((state[:, None], self.action_encoder(z) + self.time(tau)), dim=1)
        x = x + self.positions[:x.shape[1]]
        for block, layer_prefix in zip(self.blocks, prefix, strict=True):
            x = block(x, layer_prefix, mask)
        return self.head(self.norm(x)[:, 1:])


class ProjectedAE(nn.Module):
    """Attach the historical 8 × 7 expert to a fresh, unmodified VLM."""
    def __init__(self, vlm_model, budget, width=128, state_dim=8):
        super().__init__()
        if any(isinstance(m, LoRAE) for m in vlm_model.modules()):
            raise ValueError('ProjectedAE needs a fresh VLM without LoRA')
        self.text_model = vlm_model.requires_grad_(False).eval()
        self.vlm = getattr(vlm_model, 'model', vlm_model)
        self.kind = self.vlm.config.model_type
        cfg = self.vlm.config.text_config
        head_dim = getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads
        self.expert = FlowActionExpert(cfg.num_key_value_heads * head_dim, budget,
                                       cfg.num_hidden_layers, width, state_dim)
        self.expert.to(device=next(self.vlm.parameters()).device)
        self.tau_sampler = torch.distributions.Beta(1, 1.5)

    apply_noise = VLARei0.apply_noise
    generate_text = VLARei0.generate_text

    @property
    def vel_head(self):
        return self.expert.head

    def prefix(self, inputs, state):
        self.vlm.eval()
        if state.ndim == 3 and state.shape[1] == 1:
            state = state[:, 0]
        if state.ndim != 2:
            raise ValueError('ProjectedAE expects one state token')
        cache = self.vlm(**inputs, use_cache=True, return_dict=True).past_key_values
        mask = VLARei0.attention_mask(inputs['attention_mask'], 1, HORIZON, cache[0][0].dtype)
        return self.expert.prepare(state, tuple(cache), mask)

    def velocity(self, actionChunk, state, vlm_context):
        if actionChunk.shape[1:] != (HORIZON, 7):
            raise ValueError('ProjectedAE expects [B, 8, 7] actions')
        context = self.prefix(vlm_context, state)
        z, tau, target = self.apply_noise(actionChunk)
        return self.expert.velocity(z, tau, context), target

    @torch.no_grad()
    def sample(self, state, vlm_context, H=8, steps=1):
        if H != HORIZON or steps < 1:
            raise ValueError('Use H=8 and positive steps')
        context = self.prefix(vlm_context, state)
        z = self.vel_head.weight.new_empty(state.shape[0], H, 7).normal_()
        for step in range(steps):
            tau = z.new_full((z.shape[0],), step / steps)
            z = z + self.expert.velocity(z, tau, context) / steps
        return z
