"""Run with PYTHONPATH=. python3 tests/check_merge.py."""
from statistics import median
from time import perf_counter
import torch
from check_models import tiny
from vla_rei0 import VLARei0, LoRAE


@torch.no_grad()
def check(kind):
    torch.manual_seed(401)
    vlm, inputs = tiny(kind)
    policy = VLARei0.from_vlm(vlm, dict(r=8, alpha=16), ae_dim=32).eval()
    for module in policy.modules():
        if isinstance(module, LoRAE):
            module.B.weight.normal_(std=.03)
            module.B.bias.normal_(std=.02)
    state = torch.randn(2, 1, 8)
    def actions(model):
        torch.manual_seed(503)
        return model.sample(state, inputs, H=8, steps=1)
    expected = actions(policy)
    merged = policy.merged_for_inference()
    reverse = policy.merged_for_inference(reverse_lora=True)
    assert not any(isinstance(m, LoRAE) for m in reverse.adapted_model.modules())
    for name, module in reverse.text_model.named_modules():
        if isinstance(module, LoRAE):
            assert module.layer is reverse.adapted_model.get_submodule(name)
            assert module.scale == -2
    assert sum(p.numel() for p in reverse.parameters()) < sum(p.numel() for p in merged.parameters())
    torch.testing.assert_close(actions(reverse), actions(merged), rtol=0, atol=0)
    original = policy.text_model(**inputs).logits
    restored = reverse.text_model(**inputs).logits
    torch.testing.assert_close(restored, original, rtol=1e-4, atol=1e-5)
    assert not any(isinstance(m, LoRAE) for m in merged.modules())
    assert any(isinstance(m, LoRAE) for m in policy.modules())
    actual = actions(merged)
    prefix = merged.prepare_prefix(inputs)
    lengths = [k.size(-2) for k, v in prefix[0]]
    for seed, current in [(503, state), (607, state + 0.1)]:
        torch.manual_seed(seed)
        fresh = merged.sample(current, inputs, H=8, steps=1)
        if kind == 'qwen3_vl':
            merged.vlm.rope_deltas = None
        torch.manual_seed(seed)
        cached = merged.sample_from_prefix(current, prefix, H=8, steps=1)
        torch.testing.assert_close(fresh, cached, rtol=0, atol=0)
        assert lengths == [k.size(-2) for k, v in prefix[0]]
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(actions(policy), expected)
    for enabled in (False, True):
        gen = dict(use_lora=enabled, max_new_tokens=3, do_sample=False, pad_token_id=0)
        torch.testing.assert_close(merged.generate_text(inputs, **gen), policy.generate_text(inputs, **gen))
    times = [[], []]
    for i in range(24):
        for j in [i%2, 1-i%2]:
            start = perf_counter()
            (policy, merged)[j].sample(state, inputs, H=8, steps=1)
            times[j].append(1000*(perf_counter()-start))
    a,b = [median(t[4:]) for t in times]
    print(kind, 'max diff', (expected-actual).abs().max().item(), 'CPU ms',round(a,2),round(b,2),flush=True)


if __name__ == '__main__':
    for name in ('smolvlm','qwen3_vl','paligemma'):
        check(name)
