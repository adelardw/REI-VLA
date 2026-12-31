from copy import deepcopy

import torch
from torch import nn
from transformers.cache_utils import DynamicCache


class TimePosEncoder(nn.Module):
    def __init__(self, ae_dim: int,
                 p_min: float = 0.004,
                 p_max:float = 4.0):
        super().__init__()

        pi = p_min * (p_max / p_min) ** ( (torch.linspace(0, 1, ae_dim // 2)) )
                # [ shared_dim // 2]
        self.register_buffer('pi', pi)

    def forward(self, tau: torch.Tensor):
        # tau.shape ---> [B]
        if tau.ndim == 1:
            angles = (2*torch.pi * tau[:, None] / self.pi[None, :]) # [B, shared_dim // 2]
        elif tau.ndim == 2:
            angles = (2*torch.pi * tau / self.pi[None, :]) # [B, shared_dim // 2]
        else:
            angles = (2*torch.pi * tau.squeeze(1) / self.pi[None, :]) # [B, shared_dim // 2]

        return torch.stack([angles.sin(), angles.cos()], dim=-1).\
                    flatten(1,2).unsqueeze(1)

class LoRAE(nn.Module):
    def __init__(self, layer: nn.Linear,
                       r:int = 16,
                       alpha: int = 32,
                       zero_b_bias: bool = True):
        super().__init__()

        self.B = nn.Linear(r, layer.out_features, bias=True)
        self.A = nn.Linear(layer.in_features, r, bias=True)
        self.scale = alpha / r
        self.layer = layer
        self.enabled = True
        self.dropout = nn.Dropout(0.0)
        nn.init.kaiming_uniform_(self.A.weight, a=5**0.5)
        nn.init.zeros_(self.B.weight)
        if zero_b_bias:
            nn.init.zeros_(self.B.bias)

    def forward(self, x):
        if self.enabled:
            return self.layer(x) + self.scale * self.B(self.A(self.dropout(x)))
        else:
            return self.layer(x)

    @torch.no_grad()
    def merged_linear(self):
        if not self.enabled:
            return self.layer
        base = self.layer
        dtype = torch.float64 if base.weight.dtype == torch.float64 else torch.float32
        with torch.autocast(base.weight.device.type, enabled=False):
            B = self.B.weight.to(dtype)
            weight = torch.addmm(base.weight.to(dtype), B, self.A.weight.to(dtype), alpha=self.scale)
            bias = self.scale * (B @ self.A.bias.to(dtype) + self.B.bias.to(dtype))
            if base.bias is not None:
                bias = bias + base.bias.to(dtype)
        linear = nn.Linear(base.in_features, base.out_features, device='meta')
        linear.weight = nn.Parameter(weight.to(base.weight), requires_grad=False)
        linear.bias = nn.Parameter(bias.to(base.weight), requires_grad=False)
        return linear.eval()


class VLARei0(nn.Module):
    def __init__(self, vlm_model,
                       lora_cfg: dict,
                       decoder_name: str = 'text_model',
                       attn_name: str = 'self_attn',
                       ffn_name: str | None = 'mlp',
                       target_modules: list | tuple = ('q_proj', 'k_proj', 'v_proj',
                                                       'gate_proj', 'up_proj', 'down_proj'),
                       cotrain: bool = False,
                       vlm_dim: int = 1024,
                       state_dim: int = 8,
                       action_dim: int = 7,
                       ae_dim: int = 256):

        super().__init__()

        if not cotrain:
            vlm_model.requires_grad_(False).eval()

        self.decoder = getattr(vlm_model, decoder_name)
        projs = ("q_proj", "k_proj") if not target_modules else target_modules
        for layer in self.decoder.layers:
            attn = getattr(layer, attn_name)
            ffn = getattr(layer, ffn_name, None) if ffn_name else None
            for name in projs:
                module = attn if hasattr(attn, name) else ffn
                if module is not None and hasattr(module, name):
                    setattr(module, name, LoRAE(getattr(module, name), **lora_cfg))

        self.vlm = vlm_model
        self.cotrain = cotrain
        self.t_pe = TimePosEncoder(vlm_dim)
        #self.norm = AdaRMSLN2(vlm_dim, vlm_dim)
        self.ffn_name = ffn_name
        self.state_encoder = nn.Sequential(nn.Linear(state_dim, ae_dim),
                                           nn.SiLU(),
                                           nn.Linear(ae_dim, vlm_dim))

        self.action_encoder = nn.Sequential(nn.Linear(action_dim, ae_dim),
                                           nn.SiLU(),
                                           nn.Linear(ae_dim, vlm_dim))

        self.tau_sampler = torch.distributions.Beta(1, 1.5)
        self.vel_head = nn.Linear(vlm_dim, action_dim)
        self.device = self.vlm.device
        #self.ffn_adapters = [adapter for adapter in self.decoder.modules() if isinstance(adapter, AEFFNBlock)]



    def apply_noise(self, actionChunk: torch.Tensor):
        B, H, _ = actionChunk.shape
        noise = torch.randn_like(actionChunk)  # [B, H, actionDim]
        tau = self.tau_sampler.sample((B,)).to(device=actionChunk.device,
                                               dtype=actionChunk.dtype)

        t = tau.unsqueeze(1).unsqueeze(2)
        sample = (1 - t)*noise + t* actionChunk
        target_velocity = actionChunk - noise
        return sample, tau, target_velocity

    #def prefix(self, inputs):
        # Выключить адаптер
        #adapters = [layer for layer in self.decoder.modules() if isinstance(layer, LoRAE)]
        #for layer in adapters:
        #    layer.enabled = False
        #
        #if not self.cotrain:
        #    self.vlm.eval()
        #with (nullcontext() if self.cotrain else torch.no_grad()):
        #    vlm_out = self.vlm(**inputs,
        #                         use_cache=True,
        #                         return_dict=True)
        #
        #kv_cache = vlm_out.past_key_values
        #
        ## Включить адаптер
        #for layer in adapters:
        #    layer.enabled = True
        #
        #return kv_cache

    def prefix(self, inputs):
        if not self.cotrain and self.vlm.training:
            self.vlm.eval()

        #for layer in self.ffn_adapters:
        #    layer.isae = False

        kv_cache =  self.vlm(
            **inputs,
            use_cache=True,
            return_dict=True).past_key_values

        #for layer in self.ffn_adapters:
        #    layer.isae = True

        return kv_cache

    def velocity(self, actionChunk,
                       state,
                       vlm_context):

        _, K, _ = state.shape
        _, H, _ = actionChunk.shape
        cache = self.prefix(vlm_context)
        noise_chunk, tau, target_velocity = self.apply_noise(actionChunk)
        attention_mask = self.attention_mask(
            vlm_context["attention_mask"], K=K, H=H, dtype= cache[0][0].dtype)

        velocity = self.predict_velocity(noise_chunk, state, tau, cache, attention_mask)
        return velocity, target_velocity

    @staticmethod
    def attention_mask(prefix_mask, K, H, dtype):
        # mask-shape --> (K + H) x (K + H). the rows is querys and the column is keys
        # Example: K = 3, H = 4
        # 		K K K H H H H
        # 	  K 1 1 1 0 0 0 0
        # 	  K 1 1 1 0 0 0 0
        # 	  K 1 1 1 0 0 0 0
        # 	  H 1 1 1 1 1 1 1
        # 	  H 1 1 1 1 1 1 1
        # 	  H 1 1 1 1 1 1 1
        # 	  H 1 1 1 1 1 1 1
        #  какие рассуждения по маске. Токены состояния (проприоцепции) НЕ ДОЛЖНЫ ВИДЕТЬ СЛЕДУЮЩИЕ ДЕЙСТВИЯ - БУКВАЛЬНО КАК В AR!!
        batch = prefix_mask.shape[0]
        suffix = torch.ones(K + H, K + H, device=prefix_mask.device, dtype=torch.bool)
        suffix[:K, K:] = False
        visible = torch.cat([prefix_mask.bool()[:, None, :].expand(-1, K + H, -1),
                             suffix.expand(batch, -1, -1)], dim=-1)[:, None]
        return torch.zeros_like(visible, dtype=dtype).masked_fill(~visible, torch.finfo(dtype).min)

    def predict_velocity(self, noise_chunk, state, tau, cache, attention_mask):

        t = self.t_pe(tau.to(self.device)) # [B, 1, D]

        _, K, _ = state.shape
        _, H, _ = noise_chunk.shape

        state_embed = self.state_encoder(state.to(self.device)) 		# [B, K, D]
        action_embed = self.action_encoder(noise_chunk.to(self.device)) # [B, H, D]
        action_embed = action_embed + t 								# [B, H, D]

        ae_input = torch.cat([state_embed, action_embed],dim=1).to(self.device)  # [B, K + H, D]

        length = ae_input.shape[1]
        cache_position = cache.get_seq_length() + torch.arange(length, device=self.device) # For RoPE and KV-cache.

        # Например, cache занимает 300 токенов: cache.get_seq_length() --> вернет 300.
        # Пусть lenght = 8 - это вся проприоцепиция + токены действий
        # cache_position = cache.get_seq_length() + torch.arange(length, device=self.device) --> [300, 301,...,307]
        # Что такое cache_position - это указание для RoPE + для правильного чтения KV-кэша.
        # А именно:
        # 1. Уже существует кэш (cache / prefix_kv) длиной, например, 300 токенов (картинка + текст). Этот кэш
        #    посчитался один раз, и чтобы не гонять тяжёлую VLM на каждом шаге денойзинга (диффузии) действий.
        # 2. Внутри self.decoder(...) (или self.vlm(...)) модель Hugging Face ожидает, что если ей
        #    передали past_key_values (cache / prefix_kv), то модель используется в режиме кэширования
        #    (use_cache=True или чтение из кэша).
        # 3. Передача  cache_position нужно чтобы слой внимания (Attention) внутри Hugging Face мог:
        #    - приклеить новые Key и Value действий (50 токенов) к старым Key и Value из cache / prefix_kv
        #      (300 токенов) и получить матрицу внимания 50 x 350;
        #    - применить 4D-маску внимания (где действия видят весь префикс 0..299 и самих себя 300..349);
        #    - автоматически вычислить position_ids для RoPE (300..349),
        #    стандартный код Hugging Face требует аргумент cache_position. Если его не передать, forward модели
        #    либо сам создаст cache_position неправильно, либо упадёт при проверке размерностей маски внимания (attention_mask).
        #
        # Что происходит с кэшем действий на самом деле:
        #
        # На каждом шаге денойзинга (например, из 10 шагов Flow Matching):
        # - prefix_kv (индексы 0..299) остаётся неизменным.
        # - Действия (индексы 300..349) прогоняются через модель, внутри слоя внимания они конкатенируются
        #   с prefix_kv для расчёта Attention(Q_actions, [K_prefix, K_actions], [V_prefix, V_actions]),
        #   а выходной кэш действий просто выбрасывается (или перезаписывается на следующем шаге диффузии,
        #   так как шум обновился).
        #
        # Коротко: Действия не кэшируются. cache_position здесь — это просто технический пропуск
        # в стандартный forward() от Hugging Face, чтобы модель знала, что новые 50 токенов стыкуются
        # в хвост к 300 токенам из prefix_kv.

        out = self.vlm(inputs_embeds=ae_input,
                       attention_mask=attention_mask,
                       cache_position=cache_position,
                       past_key_values=cache,
                       use_cache=True,
                       return_dict=True)

        return self.vel_head(out.last_hidden_state)[:, -H:, :] #[B, H, actionDim]

    @torch.no_grad()
    def sample(self, state, vlm_context, H = 16, steps=8):
        prefix = self.prepare_prefix(vlm_context)
        return self.sample_from_prefix(state, prefix, H, steps)

    @torch.no_grad()
    def prepare_prefix(self, vlm_context):
        """Reuse only while the image, instruction and model weights stay fixed."""
        kv = tuple(self.prefix(vlm_context))
        return kv, vlm_context["attention_mask"], getattr(self.vlm, "rope_deltas", None)

    @torch.no_grad()
    def sample_from_prefix(self, state, prefix, H=16, steps=8, *, noise=None):
        """Generate a fresh action chunk without appending actions to the prefix."""
        prefix_kv, prefix_mask, delta = prefix
        if delta is not None:
            self.vlm.rope_deltas = delta
        B, K, _ = state.shape
        attention_mask = self.attention_mask(prefix_mask,
                                               K=K,H=H, dtype=prefix_kv[0][0].dtype)

        shape = (B, H, self.vel_head.out_features)
        if noise is not None and noise.shape != shape:
            raise ValueError(f'Expected noise of shape {shape}')
        z = (torch.randn(shape) if noise is None else noise).to(self.device)

        for step in range(steps):
            tau = z.new_full((B,), step / steps)
            # Forward дописывает суффикс в этот временный контейнер.
            cache = DynamicCache(prefix_kv)
            v = self.predict_velocity(z, state, tau, cache, attention_mask)
            z = z + v / steps

        return z



    @classmethod
    def from_vlm(cls, model, lora_cfg, **kwargs):
        """One set of backbone parameters, independent text and action caches."""
        base = model.model
        name = 'text_model' if base.config.model_type == 'smolvlm' else 'language_model'
        if any(isinstance(m, LoRAE) for m in base.modules()):
            raise ValueError('Pass a fresh VLM without LoRA')
        if not kwargs.get('cotrain', False):
            model.requires_grad_(False).eval()
        # Копируем структуру модулей до установки LoRA. Все веса остаются общими.
        text_model = deepcopy(model, {id(p): p for p in model.parameters()})
        policy = cls(base, lora_cfg, decoder_name=name,
                     vlm_dim=getattr(base, name).config.hidden_size, **kwargs)
        policy.kind = base.config.model_type
        policy.text_model = text_model.eval()
        policy.adapted_model = model
        return policy.to(base.device)

    def merged_for_inference(self, *, reverse_lora=False):
        """Merge before prefill. Reverse LoRA approximates the original text path in low precision."""
        if reverse_lora and not hasattr(self, 'text_model'):
            raise ValueError('Reverse LoRA requires from_vlm')
        memo = {id(p): p for p in self.parameters()}
        root = self.adapted_model if reverse_lora else self.decoder
        for name, module in root.named_modules():
            if isinstance(module, LoRAE):
                linear = module.merged_linear()
                memo[id(module)] = linear
                if reverse_lora and module.enabled:
                    original = self.text_model.get_submodule(name)
                    if original.weight is not module.layer.weight:
                        raise ValueError(f'Unexpected text projection at {name}')
                    inverse = deepcopy(module, {id(module.layer): linear,
                                                **{id(p): p for p in module.parameters()}})
                    inverse.scale = -module.scale
                    memo[id(original)] = inverse
        return deepcopy(self, memo).eval()

    @torch.no_grad()
    def generate_text(self, inputs, *, use_lora=False, **generation):
        if not hasattr(self, 'text_model'):
            raise ValueError('Use from_vlm with a full generation model for text')
        if 'past_key_values' in inputs or 'past_key_values' in generation:
            raise ValueError('Text generation uses a fresh cache')
        model = self.adapted_model if use_lora else self.text_model
        ids = model.generate(**inputs, **generation)
        if hasattr(ids, 'sequences'):
            ids = ids.sequences
        return ids[:, inputs['input_ids'].shape[1]:]
