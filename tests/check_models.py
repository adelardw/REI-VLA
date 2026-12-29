"""Small multimodal CPU checks. Full parameter counts use meta tensors, no real weights."""
import sys
import torch
from pathlib import Path
from transformers import (AutoConfig, AutoModelForImageTextToText, Qwen3VLConfig,
                          SmolVLMConfig, PaliGemmaConfig)
from alternating_reivla import ActionExpert, AlternatingReiVLA, LoRAE, trainable
from legacy.alternating_reivla import AlternatingReiVLA as LegacyLELE
from examples.matched import CONFIG, matched_policy
from vla_rei0 import VLARei0

torch.manual_seed(71)
torch.set_num_threads(2)


def tiny(kind):
    text = dict(vocab_size=128, hidden_size=64, intermediate_size=128, head_dim=16,
                num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                pad_token_id=0, bos_token_id=1, eos_token_id=2)
    vision = dict(image_size=16, patch_size=8, hidden_size=32, intermediate_size=64,
                  num_hidden_layers=2, num_attention_heads=4, projection_dim=64)
    ids = torch.tensor([[0, 1, 120, 120, 120, 120, 7, 8], [1, 5, 120, 120, 120, 120, 7, 9]])
    pixels = torch.randn(2, 3, 16, 16)
    extra = {}
    if kind=='smolvlm':
        cfg = SmolVLMConfig(text_config=text, vision_config=vision, image_token_id=120,
                            scale_factor=1, pad_token_id=0)
        pixels = pixels[:,None]
    elif kind=='paligemma':
        cfg = PaliGemmaConfig(text_config=text, vision_config=vision, image_token_index=120,
                              projection_dim=64, hidden_size=64, pad_token_id=0)
        extra['token_type_ids'] = torch.zeros_like(ids)
    else:
        text['rope_scaling'] = dict(rope_type='default', mrope_section=[2,3,3])
        vision = dict(depth=2, num_heads=4, hidden_size=32, intermediate_size=64,
                      out_hidden_size=64, spatial_merge_size=2, patch_size=8,
                      temporal_patch_size=2, num_position_embeddings=16, deepstack_visual_indexes=[0])
        cfg = Qwen3VLConfig(text_config=text, vision_config=vision, image_token_id=120,
                            vision_start_token_id=121, vision_end_token_id=122, video_token_id=123)
        ids = torch.tensor([[0,121,120,120,120,120,122,7],[1,121,120,120,120,120,122,9]])
        pixels = torch.randn(32, 3*2*8*8)
        extra['image_grid_thw'] = torch.tensor([[1,4,4],[1,4,4]])
    vlm = AutoModelForImageTextToText.from_config(cfg).eval()
    return vlm, dict(input_ids=ids, attention_mask=ids.ne(0).long(), pixel_values=pixels, **extra)


@torch.no_grad()
def check_attention(model, cache, context):
    # A direct comparison against HF attention with the same weights and K/V.
    _, pairs, mask, cos, sin = context
    decoder = getattr(model.vlm,model.decoder_name)
    ref = decoder.layers[0].self_attn
    block = model.blocks[0]
    for name in ('q_proj','k_proj','v_proj','o_proj','q_norm','k_norm'):
        if hasattr(ref,name):
            getattr(block,name).load_state_dict(getattr(ref,name).state_dict())
    block.v.weight.zero_()
    x = torch.randn(mask.shape[0],mask.shape[2],64)
    position = torch.arange(x.shape[1]) + cache.get_seq_length()
    y, _ = ref(block.norm(x), position_embeddings=(cos[:,0],sin[:,0]),
               past_key_values=cache, cache_position=position,
               attention_mask=torch.zeros(mask.shape).masked_fill(~mask,-1.e9))
    result = block(x,pairs[0],mask,cos,sin)
    torch.testing.assert_close(result,x+y,rtol=1e-5,atol=2e-6)
    print(model.kind,'HF attention max error', float((result-(x+y)).abs().max()))


def check_dense(kind):
    vlm, inputs = tiny(kind)
    model = ActionExpert(vlm, ae_dim=64)
    assert not any(isinstance(m, LoRAE) for m in model.modules())
    assert model.ae_layers == list(range(4))
    for block in model.blocks:
        for proj in (block.q_proj, block.k_proj, block.v_proj, block.o_proj):
            assert type(proj) is torch.nn.Linear and proj.bias is None
    state, z, t = torch.randn(2,8), torch.randn(2,8,7), torch.tensor([.1,.7])
    context = model.prefix(inputs,state,8)
    st, pairs, mask, cos, sin = context
    assert len(pairs) == 4
    assert not mask[:,:,0,-8:].any() and mask[:,:,1:,-8:].all()
    assert not mask[0,:,:,0].any()
    assert cos.shape[-2:]==(9,16)
    cached = [(k.clone(),v.clone()) for k,v in pairs]
    out=model.predict_velocity(z,t,context)
    assert out.shape==z.shape
    torch.testing.assert_close(out,model.predict_velocity(z,t,context))
    for (k,v),(k0,v0) in zip(pairs,cached):
        torch.testing.assert_close(k,k0)
        torch.testing.assert_close(v,v0)
    out.square().mean().backward()
    assert all(w.grad is not None and w.grad.isfinite().all() for w in model.parameters() if w.requires_grad)
    assert all(w.grad is None for w in vlm.parameters() if not w.requires_grad)
    assert all(m.B.weight.grad.norm()>0 for m in model.modules() if isinstance(m,LoRAE))
    with torch.no_grad():
        assert model.sample(state[:,None],inputs,H=8,steps=2).shape==z.shape
        v, target=model.velocity(z,state,inputs)
        assert v.shape==target.shape==z.shape
        # Compare suffix angles to a continuation through the real decoder.
        decoder = getattr(model.vlm,model.decoder_name)
        angles=[]
        handle=decoder.rotary_emb.register_forward_hook(lambda m,x,y: angles.append(y))
        cache=model.vlm(**inputs,use_cache=True,return_dict=True).past_key_values
        pos=cache.get_seq_length()+torch.arange(9)
        model.vlm(inputs_embeds=torch.randn(2,9,64),past_key_values=cache,use_cache=True,
                  attention_mask=torch.zeros(mask.shape).masked_fill(~mask,-1.e9),cache_position=pos)
        handle.remove()
        torch.testing.assert_close(cos[:,0],angles[-1][0])
        torch.testing.assert_close(sin[:,0],angles[-1][1])
    for block in model.blocks:
        for proj in (block.q_proj, block.k_proj, block.v_proj, block.o_proj):
            assert proj.weight.grad.norm() > 0
    with torch.no_grad():
        cache=model.vlm(**inputs,use_cache=True,return_dict=True).past_key_values
    check_attention(model, cache, context)
    print(kind, 'ActionExpert OK')


def check_optional_ffn(kind):
    vlm, _ = tiny(kind)
    decoder = vlm.model.text_model if kind == 'smolvlm' else vlm.model.language_model
    del decoder.layers[0].mlp
    model = VLARei0.from_vlm(vlm, dict(r=8, alpha=8), target_modules=('q_proj', 'down_proj'))
    for i, layer in enumerate(model.decoder.layers):
        assert isinstance(layer.self_attn.q_proj, LoRAE)
        assert not isinstance(layer.self_attn.k_proj, LoRAE)
        if i:
            assert isinstance(layer.mlp.down_proj, LoRAE)
            assert not isinstance(layer.mlp.up_proj, LoRAE)


def check_ranks(kind):
    # Exercise uniform Q/K/V ranks on small inputs, including the backward pass.
    for method in ('ReiVLA', 'LELE'):
        vlm, inputs = tiny(kind)
        if method == 'ReiVLA':
            model = VLARei0.from_vlm(vlm, dict(r=8, alpha=8), ae_dim=32)
        else:
            model = AlternatingReiVLA.from_vlm(vlm, dict(r=8, alpha=8), ae_dim=32, attention_rank=8)
        mods = [m for m in model.modules() if isinstance(m, LoRAE)]
        assert mods and all(m.A.out_features == m.B.in_features == 8 for m in mods)
        assert all(m.scale == 1 for m in mods)
        actions, state = torch.randn(2, 8, 7), torch.randn(2, 1, 8)
        pred, target = model.velocity(actions, state, inputs)
        (pred - target).square().mean().backward()
        assert all(m.B.weight.grad.norm() > 0 for m in mods)
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters() if p.requires_grad)


def budgets(*hubs):
    for tag,width,budget,old_count,dense_count in [
        ('SmolVLM2',80,1703367,9736903,10392263),
        ('Qwen3-VL-2B',128,3480487,19541511,29634055),
        ('paligemma',128,2371255,11147911,15866503),
    ]:
        path=next(p for hub in hubs for p in hub.glob(f'models--*{tag}*/snapshots/*/config.json'))
        cfg=AutoConfig.from_pretrained(path.parent,local_files_only=True)
        def backbone():
            with torch.device('meta'):
                return AutoModelForImageTextToText.from_config(cfg)

        # Reconstruct the previous all-expert layout for a layer-by-layer comparison.
        old = LegacyLELE(backbone(), pattern='E', ae_dim=width,
                                attention_rank=64, budget=old_count)
        dense = matched_policy(backbone(), 'ActionExpert')
        assert trainable(dense) == dense_count
        assert dense.ae_layers == old.ae_layers
        def other_shapes(policy):
            return {k: v.shape for k, v in policy.named_parameters()
                    if v.requires_grad and '_proj.' not in k}
        assert other_shapes(dense) == other_shapes(old)
        for block, layer in zip(dense.blocks, getattr(dense.vlm,dense.decoder_name).layers, strict=True):
            attn = layer.self_attn
            for name in ('q_proj','k_proj','v_proj','o_proj'):
                proj = getattr(block,name)
                assert type(proj) is torch.nn.Linear and proj.bias is None
                assert proj.weight.shape == ((width,attn.o_proj.in_features) if name=='o_proj'
                                             else (getattr(attn,name).out_features,width))
        previous = LegacyLELE(backbone(), ae_dim=width, attention_rank=64,
                                     lora_cfg=dict(r=64, alpha=64), budget=old_count)
        for method in ('ReiVLA', 'LELE'):
            model = matched_policy(backbone(), method)
            expected = {'smolvlm': (9_736_903, 9_761_655),
                        'qwen3_vl': (28_719_239, 27_130_823),
                        'paligemma': (16_163_143, 15_148_647)}
            assert trainable(model) == expected[model.kind][int(method == 'LELE')]
            print(tag, method, trainable(model))
            spec = CONFIG[model.kind]
            layers = model.decoder.layers if method == 'ReiVLA' else getattr(model.vlm,model.decoder_name).layers[::2]
            for layer in layers:
                for name in ('q_proj', 'k_proj', 'v_proj'):
                    proj = getattr(layer.self_attn, name)
                    assert proj.A.out_features == proj.B.in_features == spec['rank']
                    assert proj.scale == 1
            if method == 'LELE':
                assert model.pattern == previous.pattern
                for new, prior in zip(model.blocks, previous.blocks, strict=True):
                    assert other_shapes(new) == other_shapes(prior)
                for block in model.blocks:
                    for proj in (block.q_proj, block.k_proj, block.v_proj, block.o_proj):
                        assert proj[0].out_features == proj[1].in_features == spec['rank']
        print(tag, 'Dense AE', trainable(dense), 'FFN shapes preserved')
        for d,rank in ((8,None),(8,8),(15,8)):
            target=budget+(d-8)*256 if rank else None
            policy=LegacyLELE(backbone(),ae_dim=width,attention_rank=rank,state_dim=d,budget=target)
            assert target is None or trainable(policy)==target


def check_rei(kind, cls):
    from projected_ae import ProjectedAE
    from examples.policy import save_adapter, load_adapter
    from tempfile import TemporaryDirectory
    vlm, inputs = tiny(kind)
    gen = dict(do_sample=False, max_new_tokens=3, min_new_tokens=3, pad_token_id=0)
    expected = vlm.generate(**inputs, **gen)[:, inputs['input_ids'].shape[1]:]
    model = cls.from_vlm(vlm, dict(r=8, alpha=8), ae_dim=32)
    assert type(model).prefix is VLARei0.prefix
    assert type(model).velocity is VLARei0.velocity
    assert type(model).sample is VLARei0.sample
    assert type(model).attention_mask is VLARei0.attention_mask
    assert type(model).apply_noise is VLARei0.apply_noise
    assert model.text_model.lm_head.weight is vlm.lm_head.weight
    assert not any(isinstance(m, LoRAE) for m in model.text_model.modules())
    assert {id(p) for p in model.text_model.parameters()} <= {id(p) for p in vlm.parameters()}
    for i, layer in enumerate(model.decoder.layers):
        for name in ('q_proj', 'k_proj', 'v_proj'):
            assert isinstance(getattr(layer.self_attn, name), LoRAE) == (cls is VLARei0 or i % 2 == 0)
        for name in ('gate_proj', 'up_proj', 'down_proj'):
            assert isinstance(getattr(layer.mlp, name), LoRAE) == (cls is VLARei0)
    if cls is AlternatingReiVLA:
        assert model.ae_layers == [1,3]
        assert not hasattr(model, 'time_mlp')
    adapters = [m for m in model.modules() if isinstance(m, LoRAE)]
    assert all(torch.count_nonzero(m.B.weight) == 0 for m in adapters)
    assert all(torch.count_nonzero(m.B.bias) == 0 for m in adapters)
    with torch.no_grad():
        for m in adapters:
            m.B.weight.normal_(std=0.1)
    model.train()
    state, z = torch.randn(2, 2, 8), torch.randn(2, 8, 7)
    pred, target = model.velocity(z, state, inputs)
    assert pred.shape == target.shape == z.shape
    (pred-target).square().mean().backward()
    assert all(w.grad is not None and w.grad.isfinite().all() for w in model.parameters() if w.requires_grad)
    assert all(w.grad is None for w in model.parameters() if not w.requires_grad)
    cache = model.prefix(inputs)
    mask = model.attention_mask(inputs['attention_mask'], 2, 8, torch.float32)
    assert (mask[0, :, :, 0] < 0).all() and (mask[:, :, :2, -8:] < 0).all()
    assert (mask[:, :, 2:, -8:] == 0).all()
    t = torch.tensor([.1,.7])
    v = model.predict_velocity(z, state, t, model.prefix(inputs), mask)
    assert cache.get_seq_length() == 8
    modes = [m.training for m in model.modules()]
    ids = model.generate_text(inputs, **gen)
    torch.testing.assert_close(ids, expected)
    assert ids.shape == (2,3) and all(m.enabled for m in adapters)
    assert modes == [m.training for m in model.modules()]
    torch.testing.assert_close(model.generate_text(inputs, use_lora=True, **gen),
                               vlm.generate(**inputs, **gen)[:, inputs['input_ids'].shape[1]:])
    try:
        model.generate_text(inputs, max_new_tokens=0)
    except ValueError:
        pass
    else:
        raise AssertionError('Expected invalid generation settings to fail')
    assert all(m.enabled for m in adapters)
    torch.testing.assert_close(v, model.predict_velocity(z, state, t, cache, mask))
    assert model.sample(state, inputs, H=8, steps=2).shape == z.shape
    # Match the training setup. SmolVLM image and text embeddings need the same dtype.
    bf_base, bf_inputs = tiny(kind)
    mixed = cls.from_vlm(bf_base.bfloat16(), dict(r=8, alpha=8), ae_dim=32)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        z1, target1 = mixed.velocity(z, state, bf_inputs)
    assert z1.shape == z.shape and z1.isfinite().all()
    (z1.float() - target1).square().mean().backward()
    assert all(w.grad is not None and w.grad.isfinite().all() for w in mixed.parameters() if w.requires_grad)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'adapter.pt'
        save_adapter(model, path)
        original = model.vel_head.weight.detach().clone()
        with torch.no_grad():
            model.vel_head.weight.zero_()
        load_adapter(model, path)
        torch.testing.assert_close(original, model.vel_head.weight)
    print(kind, cls.__name__, 'velocity + generation OK')
    if cls is AlternatingReiVLA:
        return
    base, inputs = tiny(kind)
    ae = ProjectedAE(base, trainable(model), width=16)
    assert trainable(ae) == trainable(model)
    out, target = ae.velocity(z, state[:, 0], inputs)
    assert out.shape == target.shape == z.shape and out.isfinite().all()
    out.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in ae.expert.parameters())
    assert ae.sample(state[:, :1], inputs, steps=2).shape == z.shape
    print(kind, 'REI-VLA + generation + ProjectedAE OK', flush=True)


if __name__=='__main__':
    for name in ('qwen3_vl','paligemma','smolvlm'):
        check_optional_ffn(name)
        check_rei(name, VLARei0)
        check_rei(name, AlternatingReiVLA)
        check_ranks(name)
        check_dense(name)
    if len(sys.argv)>1:
        budgets(*map(Path,sys.argv[1:]))
