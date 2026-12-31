"""Four fixed examples per split, one per suite. Never used to rank checkpoints."""

import json
from pathlib import Path

import numpy as np
import torch
from alternating_reivla import rotate
from PIL import Image

from inference import evaluation_precision, velocity_field
from study import encode


@torch.inference_mode()
def check_actions(policy, proc, config, folder, step, lr, validation=False):
    device = policy.vel_head.weight.device
    with np.load(Path('full') / 'libero-joint-loss.npz') as data:
        # Each pair in this archive has the training example first.
        if validation:
            ids = [5, 105, 205, 305]
            assert data['domains'][ids].tolist() == list(config['suites'])
            noise = torch.randn((4, 8, 7), generator=torch.Generator().manual_seed(1101)).to(device)
        else:
            ids = [
                2 * np.flatnonzero(data['domains'][::2] == suite)[0] for suite in config['suites']
            ]
            noise = torch.as_tensor(
                data['eps'][np.array(ids) // 2], dtype=torch.float32, device=device
            )
        images = [Image.fromarray(row) for row in data['images'][ids]]
        prompts = data['prompts'][ids].tolist()
        state = torch.as_tensor(data['states'][ids], dtype=torch.float32, device=device)
        target = torch.as_tensor(data['actions'][ids], dtype=torch.float32, device=device)

    errors, norms = [], []
    peaks = []

    def pali_attention(attn, args, kw, output):
        # Replay Q only. K already contains both rotated prefix and suffix.
        x = kw['hidden_states']
        cos, sin = kw['position_embeddings']
        q = attn.q_proj(x).view(1, x.shape[1], -1, attn.head_dim).transpose(1, 2)
        q = rotate(q, cos[:, None], sin[:, None])[:, :, 1:]
        k = kw['past_key_values'][attn.layer_idx][0].repeat_interleave(attn.num_key_value_groups, 1)
        with torch.autocast(device.type, enabled=False):
            scores = (q.float() @ k.float().transpose(-1, -2)) * attn.scaling
            scores += kw['attention_mask'][:, :, 1:].float()
            peaks.append(scores.softmax(-1).amax(-1))

    gpu = device.type == 'cuda'
    with torch.random.fork_rng(devices=[device.index] if gpu else []), evaluation_precision(policy):
        for i in range(len(ids)):
            inputs = encode(policy, proc, images[i : i + 1], prompts[i : i + 1], device)
            s, z = state[i : i + 1, None], noise[i : i + 1]
            t = z.new_zeros(1)
            valid = inputs['attention_mask'].bool()
            predict, pairs = velocity_field(policy, s, inputs, z.shape[1])
            hooks = []
            if policy.kind == 'paligemma' and config['method'] == 'ReiVLA':
                hooks = [
                    layer.self_attn.register_forward_hook(pali_attention, with_kwargs=True)
                    for layer in policy.decoder.layers
                ]
            try:
                velocity = predict(z, t)
            finally:
                for hook in hooks:
                    hook.remove()
            # Only the unpadded prefix, before appending states and actions.
            norms.append(
                torch.stack([(k.float().square().mean((1, 3)) * valid).sum() for k, _ in pairs])
                / valid.sum()
            )
            n = config['execute']
            errors.append((z + velocity.float() - target[i : i + 1])[:, :n].square().mean())
    k_rms = torch.stack(norms).mean(0).sqrt()
    split = 'val' if validation else 'train'
    mse = float(torch.stack(errors).mean())
    result = {
        'step': step,
        'lr': lr,
        'ids': list(map(int, ids)),
        'split': split,
        'prefix_k_rms': k_rms.tolist(),
        'max_k_rms': float(k_rms.max()),
    }
    result[split + '_mse_t0'] = mse
    if peaks:
        assert len(peaks) == len(ids) * len(policy.decoder.layers)
        result['action_rows'] = sum(x.numel() for x in peaks)
        result['saturated_rows'] = int((torch.stack(peaks) > 0.999).sum())
        print(
            'saturation',
            split,
            step,
            result['saturated_rows'],
            '/',
            result['action_rows'],
            flush=True,
        )
    path = folder / f'probe-{split}-{step}.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(path)
    print('probe', split, step, 't0', mse, 'max_k_rms', result['max_k_rms'], flush=True)
