"""Check both forward paths, including attention, residuals and the gated FFN."""
import torch
from tests.check_models import tiny
from vla_rei0 import VLARei0, LoRAE
from alternating_reivla import rotate


@torch.no_grad()
def check(kind, actions):
    vlm, inputs = tiny(kind)
    policy = VLARei0.from_vlm(vlm, dict(r=8, alpha=8), ae_dim=32).eval()
    for module in policy.modules():
        if isinstance(module, LoRAE):
            module.B.weight.normal_(std=0.1)  # make LoRA on/off observable

    prefix = {}
    errors = []
    block_errors = []
    attention_outputs = {}
    shapes = []
    velocities, logits = [], []

    def compare(attn, args, kwargs, output):
        x = kwargs['hidden_states']
        B, T, _ = x.shape
        shape = (B, T, -1, attn.head_dim)
        i = attn.layer_idx
        projections = []
        for proj in (attn.q_proj, attn.k_proj, attn.v_proj):
            assert isinstance(proj, LoRAE) == actions
            y = proj.layer(x) if actions else proj(x)
            if actions:
                y = y + proj.scale * proj.B(proj.A(x))
            projections.append(y.view(shape))
        q, k, v = projections
        if hasattr(attn, 'q_norm'):
            q, k = attn.q_norm(q), attn.k_norm(k)
        cos, sin = kwargs['position_embeddings']
        q = rotate(q.transpose(1, 2), cos[:, None], sin[:, None])
        k = rotate(k.transpose(1, 2), cos[:, None], sin[:, None])
        v = v.transpose(1, 2)
        prefill = i not in prefix
        if not prefill:
            kp, vp = prefix[i]
            k = torch.cat((kp, k), dim=2)
            v = torch.cat((vp, v), dim=2)
        if prefill or not actions:
            prefix[i] = k, v  # only the text history grows
        for expected, cached in zip((k, v), kwargs['past_key_values'][i]):
            torch.testing.assert_close(expected, cached)

        # Build visibility independently of the mask passed to the decoder.
        allowed = inputs['attention_mask'].bool()
        new = k.shape[2] - allowed.shape[1]
        allowed = torch.cat((allowed, torch.ones(B, new, dtype=torch.bool)), dim=1)
        allowed = allowed[:, None, None, :].repeat(1, 1, T, 1)
        if prefill and kind != 'paligemma':
            allowed = allowed.tril()
        if actions and not prefill:
            assert T == 9 and new == 9
            allowed[:, :, 0, -8:] = False
        groups = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
        scores = q @ k.transpose(-2, -1) / attn.head_dim ** 0.5
        weights = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
        y = attn.o_proj((weights @ v).transpose(1, 2).flatten(2))
        if i == 0:
            shapes.append((T, k.shape[2]))
        attention_outputs[i] = x, y, prefill
        # No loss or prediction uses the output of a padded query.
        if prefill:
            valid = inputs['attention_mask'].bool()
            actual, y = output[0][valid], y[valid]
        else:
            actual = output[0]
        torch.testing.assert_close(y, actual, rtol=1e-5, atol=2e-6)
        errors.append((actual-y).abs().max().item())

    def check_block(layer, args, kwargs, output):
        x = args[0] if args else kwargs['hidden_states']
        normalized, attention, prefill = attention_outputs.pop(layer.self_attn.layer_idx)
        torch.testing.assert_close(layer.input_layernorm(x), normalized)
        valid = inputs['attention_mask'].bool() if prefill else slice(None)
        residual = x[valid] + attention[valid]
        u = layer.post_attention_layernorm(residual)
        mlp = layer.mlp
        gated = mlp.act_fn(mlp.gate_proj(u)) * mlp.up_proj(u)
        expected = residual + mlp.down_proj(gated)
        actual = output[0] if isinstance(output, tuple) else output
        torch.testing.assert_close(expected, actual[valid], rtol=1e-5, atol=2e-6)
        block_errors.append((actual[valid] - expected).abs().max().item())

    decoder = policy.decoder if actions else getattr(policy.text_model.model, 'text_model' if kind=='smolvlm' else 'language_model')
    handles = [layer.self_attn.register_forward_hook(compare, with_kwargs=True)
               for layer in decoder.layers]
    handles += [layer.register_forward_hook(check_block, with_kwargs=True)
                for layer in decoder.layers]
    handles.append(policy.vel_head.register_forward_hook(lambda m, x, y: velocities.append(y.shape)))
    handles.append((vlm if actions else policy.text_model).lm_head.register_forward_hook(lambda m, x, y: logits.append(y.shape)))
    try:
        p = inputs['input_ids'].shape[1]
        if actions:
            policy.sample(torch.randn(2, 1, 8), inputs, H=8, steps=2)
            assert shapes == [(p, p), (9, p+9), (9, p+9)]
            assert not logits and velocities == [(2, 9, 7)] * 2
        else:
            policy.generate_text(inputs, do_sample=False, min_new_tokens=3,
                                 max_new_tokens=3, pad_token_id=0)
            assert shapes == [(p, p), (1, p+1), (1, p+2)]
            assert not velocities and len(logits) == 3 and all(s[-1] == 128 for s in logits)
        assert len(errors) == len(block_errors) == 3 * len(policy.decoder.layers)
        print(kind, 'actions' if actions else 'text', shapes,
              'attention error', max(errors), 'block error', max(block_errors))
    finally:
        for handle in handles:
            handle.remove()


if __name__ == '__main__':
    for name in ('smolvlm', 'qwen3_vl', 'paligemma'):
        check(name, True)
        check(name, False)
