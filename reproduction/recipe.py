"""Use the published model classes with the settings of each recorded training run."""

import torch
from alternating_reivla import AlternatingReiVLA, DenseAE, trainable
from vla_rei0 import LoRAE, VLARei0


def build(vlm, config):
    method = config['method']
    if method == 'ActionExpert':
        policy = DenseAE(vlm, ae_dim=config['ae_dim'])
        assert all(
            type(p) is torch.nn.Linear
            for b in policy.blocks
            for p in (b.q_proj, b.k_proj, b.v_proj, b.o_proj)
        )
        assert not any(p.requires_grad for p in policy.vlm.parameters())
    else:
        cfg = config['lora_cfg'].copy()
        if cfg['r'] == 64:
            # Both archived r64 variants kept the original Linear bias draw.
            cfg['zero_b_bias'] = False
        if method == 'LELE':
            policy = AlternatingReiVLA.from_vlm(
                vlm, cfg, ae_dim=config['ae_dim'], attention_rank=64, budget=config['budget']
            )
        elif method == 'ReiVLA':
            if cfg['r'] == 64:
                policy = VLARei0.from_vlm(vlm, cfg, ffn_name=None)
            elif 'ffn_lora_cfg' in config:
                # The original Smol run initialized all QKV adapters before the MLP adapters.
                # Preserve its RNG order and checkpoint names only for that archived recipe.
                assert config['ffn_lora_cfg'] == cfg and config['backbone'] == 'SmolVLM2-500M'
                policy = VLARei0.from_vlm(vlm, cfg, ffn_name=None)
                for layer in policy.decoder.layers:
                    for name in ('gate_proj', 'up_proj', 'down_proj'):
                        proj = getattr(layer.mlp, name)
                        setattr(layer.mlp, name, LoRAE(proj, **cfg).to(proj.weight.device))
            else:
                policy = VLARei0.from_vlm(vlm, cfg)
        else:
            raise ValueError(method)
    if trainable(policy) != config['budget']:
        raise ValueError(f'Expected {config["budget"]} parameters, got {trainable(policy)}')
    return policy
