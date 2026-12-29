"""LIBERO policies with one uniform rank per backbone."""
from alternating_reivla import ActionExpert, AlternatingReiVLA
from legacy.alternating_reivla import ActionExpert as ArchivedActionExpert
from vla_rei0 import VLARei0


# The LELE totals keep the existing r64 FFN shapes when the attention rank changes.
CONFIG = {
    'smolvlm': dict(layers=32, q=960, kv=320, width=80, rank=64, lele_budget=9_761_655),
    'qwen3_vl': dict(layers=28, q=2048, kv=1024, width=128, rank=96, lele_budget=27_130_823),
    'paligemma': dict(layers=18, q=2048, kv=256, width=128, rank=96, lele_budget=15_148_647),
}


# Trainable parameter totals from the joint LIBERO seed-401 factorized runs.
FACTORIZED_R8_BUDGET = {
    'smolvlm': 1_703_367,
    'qwen3_vl': 3_480_487,
    'paligemma': 2_371_255,
}


def matched_policy(vlm, method):
    """Build ActionExpert (dense), FactorizedActionExpert (archived r8), ReiVLA or LELE."""
    base = getattr(vlm, 'model', vlm)
    kind = base.config.model_type
    c = CONFIG[kind]
    layers = (base.text_model if kind == 'smolvlm' else base.language_model).layers
    attn = layers[0].self_attn
    if (len(layers), attn.q_proj.out_features, attn.k_proj.out_features) != (c['layers'], c['q'], c['kv']):
        raise ValueError(f'Unsupported {kind} configuration')
    if method == 'ActionExpert':
        return ActionExpert(vlm)
    if method == 'FactorizedActionExpert':
        return ArchivedActionExpert(vlm, ae_dim=c['width'], attention_rank=8,
                                    budget=FACTORIZED_R8_BUDGET[kind])
    rank = c['rank']
    lora_cfg = dict(r=rank, alpha=rank)
    if method == 'ReiVLA':
        return VLARei0.from_vlm(vlm, lora_cfg, ffn_name=None)
    if method == 'LELE':
        return AlternatingReiVLA.from_vlm(vlm, lora_cfg, ae_dim=c['width'],
                                          attention_rank=rank, budget=c['lele_budget'])
    raise ValueError(f'Unknown policy: {method}')
