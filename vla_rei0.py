"""REI-VLA. One vision-language decoder for text and continuous actions."""
import torch
from torch import nn
from transformers.cache_utils import DynamicCache


class TimePosEncoder(nn.Module):
    def __init__(self, ae_dim, p_min=0.004, p_max=4.0):
        super().__init__()
        periods = p_min * (p_max / p_min) ** torch.linspace(0, 1, ae_dim // 2)
        self.register_buffer('pi', periods)

    def forward(self, tau):
        angles = 2 * torch.pi * tau.reshape(-1, 1) / self.pi
        return torch.stack([angles.sin(), angles.cos()], dim=-1).flatten(1).unsqueeze(1)


class LoRAE(nn.Module):
    def __init__(self, layer: nn.Linear, r=8, alpha=8):
        super().__init__()
        self.B = nn.Linear(r, layer.out_features)
        self.A = nn.Linear(layer.in_features, r)
        self.scale = alpha / r
        self.layer = layer
        self.enabled = True
        nn.init.zeros_(self.B.weight)
        nn.init.zeros_(self.B.bias)

    def forward(self, x):
        out = self.layer(x)
        if self.enabled:
            update = self.B(self.A(x.to(self.A.weight.dtype)))
            out = out + self.scale * update.to(out.dtype)
        return out


class VLARei0(nn.Module):
    def __init__(self, vlm_model, lora_cfg=None,
                 decoder_name=None, attn_name='self_attn', ffn_name='mlp',
                 target_modules=('q_proj', 'k_proj', 'v_proj'),
                 cotrain=False, vlm_dim=None, state_dim=8, action_dim=7, ae_dim=256):
        super().__init__()
        vlm = getattr(vlm_model, 'model', vlm_model)
        self.kind = vlm.config.model_type
        if decoder_name is None:
            if self.kind not in ('smolvlm', 'paligemma', 'qwen3_vl'):
                raise ValueError('Specify decoder_name and verify suffix positions for this backbone')
            decoder_name = 'text_model' if self.kind == 'smolvlm' else 'language_model'
        if any(isinstance(m, LoRAE) for m in vlm.modules()):
            raise ValueError('Pass a fresh VLM instance for each policy')
        if not cotrain:
            vlm_model.requires_grad_(False).eval()

        self.decoder = getattr(vlm, decoder_name)
        vlm_dim = vlm_dim or self.decoder.config.hidden_size
        lora_cfg = lora_cfg or dict(r=8, alpha=8)
        for layer in self.decoder.layers:
            attn = getattr(layer, attn_name)
            for name in target_modules:
                setattr(attn, name, LoRAE(getattr(attn, name), **lora_cfg))

        self.vlm = vlm
        self.text_model = vlm_model
        self.cotrain = cotrain
        self.ffn_name = ffn_name
        self.t_pe = TimePosEncoder(vlm_dim)
        self.state_encoder = nn.Sequential(nn.Linear(state_dim, ae_dim),
                                           nn.SiLU(), nn.Linear(ae_dim, vlm_dim))
        self.action_encoder = nn.Sequential(nn.Linear(action_dim, ae_dim),
                                            nn.SiLU(), nn.Linear(ae_dim, vlm_dim))
        self.tau_sampler = torch.distributions.Beta(1, 1.5)
        self.vel_head = nn.Linear(vlm_dim, action_dim)
        self.to(device=next(vlm.parameters()).device)

    def apply_noise(self, actionChunk):
        noise = torch.randn_like(actionChunk)  # [B, H, action_dim]
        tau = self.tau_sampler.sample((actionChunk.shape[0],)).to(actionChunk)
        t = tau[:, None, None]
        return (1 - t) * noise + t * actionChunk, tau, actionChunk - noise

    def prefix(self, inputs):
        if not self.cotrain:
            self.vlm.eval()
        # LoRA stays on here. Gradients also reach the prefix projections.
        cache = self.vlm(**inputs, use_cache=True, return_dict=True).past_key_values
        if self.kind == 'qwen3_vl':
            cache.position_offset = self.vlm.rope_deltas.clone()
        return cache

    @staticmethod
    def attention_mask(prefix_mask, K, H, dtype):
        # Rows are queries. State sees valid prefix + state, actions see all valid keys.
        B = prefix_mask.shape[0]
        prefix = prefix_mask.bool()[:, None].expand(-1, K + H, -1)
        suffix = torch.ones(K + H, K + H, device=prefix.device, dtype=torch.bool)
        suffix[:K, K:] = False
        visible = torch.cat((prefix, suffix.expand(B, -1, -1)), dim=-1)[:, None]
        return torch.zeros_like(visible, dtype=dtype).masked_fill(~visible, torch.finfo(dtype).min)

    def predict_velocity(self, noise_chunk, state, tau, cache, attention_mask):
        H = noise_chunk.shape[1]
        state_embed = self.state_encoder(state.to(self.state_encoder[0].weight))
        action_embed = self.action_encoder(noise_chunk.to(self.action_encoder[0].weight))
        action_embed = action_embed + self.t_pe(tau).to(action_embed)
        x = torch.cat((state_embed, action_embed), dim=1)  # [B, K + H, D]

        # Cache slots and RoPE coordinates can differ for image prompts.
        slots = cache.get_seq_length() + torch.arange(x.shape[1], device=x.device)
        pos = slots[None, :]
        if self.kind == 'qwen3_vl':
            pos = pos + cache.position_offset
        elif self.kind == 'paligemma':
            pos = pos + 1

        # Append to a temporary cache. Never rotate prefix K a second time.
        out = self.decoder(inputs_embeds=x.to(cache[0][0].dtype),
                           attention_mask=attention_mask, cache_position=slots,
                           position_ids=pos, past_key_values=DynamicCache(tuple(cache)),
                           use_cache=True, return_dict=True)
        return self.vel_head(out.last_hidden_state[:, -H:].to(self.vel_head.weight))

    def velocity(self, actionChunk, state, vlm_context):
        if state.ndim == 2:
            state = state[:, None]
        cache = self.prefix(vlm_context)
        z, tau, target = self.apply_noise(actionChunk)
        mask = self.attention_mask(vlm_context['attention_mask'], state.shape[1],
                                   z.shape[1], cache[0][0].dtype)
        return self.predict_velocity(z, state, tau, cache, mask), target

    @torch.no_grad()
    def sample(self, state, vlm_context, H=8, steps=1):
        if steps < 1 or H < 1:
            raise ValueError('H and steps must be positive')
        if state.ndim == 2:
            state = state[:, None]
        B, K, _ = state.shape
        cache = self.prefix(vlm_context)
        mask = self.attention_mask(vlm_context['attention_mask'], K, H, cache[0][0].dtype)
        z = self.vel_head.weight.new_empty(B, H, self.vel_head.out_features).normal_()
        for step in range(steps):
            tau = z.new_full((B,), step / steps)
            z = z + self.predict_velocity(z, state, tau, cache, mask) / steps
        return z

    @torch.no_grad()
    def generate_text(self, inputs, *, use_lora=False, **generation):
        """Generate only new token IDs with the original multimodal LM head."""
        if not hasattr(self.text_model, 'generate'):
            raise ValueError('Pass the full conditional generation model, including its LM head')
        if 'past_key_values' in inputs or 'past_key_values' in generation:
            raise ValueError('Text generation needs a fresh multimodal prompt')
        adapters = [m for m in self.vlm.modules() if isinstance(m, LoRAE)]
        enabled = [m.enabled for m in adapters]
        modes = [(m, m.training) for m in self.text_model.modules()]
        delta = getattr(self.vlm, 'rope_deltas', None)
        try:
            self.text_model.eval()
            for m in adapters:
                m.enabled = use_lora
            ids = self.text_model.generate(**inputs, **generation)
            if hasattr(ids, 'sequences'):
                ids = ids.sequences
            return ids[:, inputs['input_ids'].shape[1]:]
        finally:
            for m, flag in zip(adapters, enabled):
                m.enabled = flag
            for m, mode in modes:
                m.training = mode
            if self.kind == 'qwen3_vl':
                self.vlm.rope_deltas = delta
