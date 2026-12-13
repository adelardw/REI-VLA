"""Small multimodal CPU checks. Full parameter counts use meta tensors, no real weights."""
import sys
import torch
from pathlib import Path
from transformers import (AutoConfig, AutoModelForImageTextToText, Qwen3VLConfig,
                          SmolVLMConfig, PaliGemmaConfig)
from alternating_reivla import ActionExpert, AlternatingReiVLA, LoRAE, trainable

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


def check(kind, cls, rank):
    vlm, inputs = tiny(kind)
    model = cls(vlm, attention_rank=rank, ae_dim=64 if rank is None else 32)
    state, z, t = torch.randn(2,8), torch.randn(2,8,7), torch.tensor([.1,.7])
    context = model.prefix(inputs,state,8)
    st, pairs, mask, cos, sin = context
    assert len(pairs)==(2 if cls==AlternatingReiVLA else 4)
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
    if cls is ActionExpert and rank is None:
        with torch.no_grad():
            cache=model.vlm(**inputs,use_cache=True,return_dict=True).past_key_values
        check_attention(model, cache, context)
    print(kind, cls.__name__, 'rank',rank,'OK',flush=True)


def budgets(hub):
    for tag,width,budget in [('SmolVLM2',80,1703367),('Qwen3-VL-2B',128,3480487),('paligemma',128,2371255)]:
        path=next(hub.glob(f'models--*{tag}*/snapshots/*/config.json'))
        cfg=AutoConfig.from_pretrained(path.parent,local_files_only=True)
        for cls in (ActionExpert,AlternatingReiVLA):
            for d,rank in ((8,None),(8,8),(15,8)):
                with torch.device('meta'):
                    vlm=AutoModelForImageTextToText.from_config(cfg)
                target=budget+(d-8)*256 if rank else None
                policy=cls(vlm,ae_dim=width,attention_rank=rank,state_dim=d,budget=target)
                print(tag,cls.__name__,d,rank,trainable(policy),len(policy.blocks),policy.blocks[0].w.out_features)
                assert target is None or trainable(policy)==target


def check_rei(kind):
    from vla_rei0 import VLARei0
    from projected_ae import ProjectedAE
    from examples.policy import save_adapter, load_adapter
    from tempfile import TemporaryDirectory
    vlm, inputs = tiny(kind)
    gen = dict(do_sample=False, max_new_tokens=3, min_new_tokens=3, pad_token_id=0)
    expected = vlm.generate(**inputs, **gen)[:, inputs['input_ids'].shape[1]:]
    model = VLARei0(vlm, ae_dim=32)
    adapters = [m for m in model.modules() if isinstance(m, LoRAE)]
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
    v = model.predict_velocity(z, state, t, cache, mask)
    assert cache.get_seq_length() == 8
    modes = [m.training for m in model.modules()]
    ids = model.generate_text(inputs, **gen)
    torch.testing.assert_close(ids, expected)
    assert ids.shape == (2,3) and all(m.enabled for m in adapters)
    assert modes == [m.training for m in model.modules()]
    try:
        model.generate_text(inputs, max_new_tokens=0)
    except ValueError:
        pass
    else:
        raise AssertionError('Expected invalid generation settings to fail')
    assert all(m.enabled for m in adapters)
    torch.testing.assert_close(v, model.predict_velocity(z, state, t, cache, mask))
    assert model.sample(state[:,0], inputs, steps=2).shape == z.shape
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / 'adapter.pt'
        save_adapter(model, path)
        original = model.vel_head.weight.detach().clone()
        with torch.no_grad():
            model.vel_head.weight.zero_()
        load_adapter(model, path)
        torch.testing.assert_close(original, model.vel_head.weight)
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
        check_rei(name)
        for method in (ActionExpert,AlternatingReiVLA):
            for rank in (None,8):
                check(name,method,rank)
    if len(sys.argv)>1:
        budgets(Path(sys.argv[1]))
