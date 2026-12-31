"""Fixed train/validation FM probes. No simulator or test data involved."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from study import encode, paused


def flow_loss(policy, inputs, state, x, eps, t, method):
    z = eps + (x - eps) * t[:, None, None]
    with torch.autocast(state.device.type, dtype=torch.bfloat16, enabled=state.is_cuda):
        if method == 'ReiVLA':
            cache = policy.prefix(inputs)
            mask = policy.attention_mask(inputs['attention_mask'], 1, 8, cache[0][0].dtype)
            v = policy.predict_velocity(z, state[:, None], t, cache, mask)
        else:
            v = policy(inputs, state, z, t)
    return (v.float() - (x - eps)).square()


@torch.inference_mode()
def probe(policy, proc, c):
    with np.load(Path('full') / (c['dataset'] + '-loss.npz')) as file:
        a = dict(file)
    n = len(a['t'])
    assert len(a['images']) == 2 * n
    state = np.pad(a['states'], ((0, 0), (0, c['state_dim'] - a['states'].shape[1])))

    def tensor(x):
        return torch.as_tensor(x, device='cuda', dtype=torch.float32)

    state, actions, eps, t = map(tensor, (state, a['actions'], a['eps'], a['t']))
    errors = []
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(9981)
        for i in range(n):
            if paused():
                raise SystemExit(75)
            pair = slice(2 * i, 2 * i + 2)
            images = [Image.fromarray(image) for image in a['images'][pair]]
            inputs = encode(policy, proc, images, a['prompts'][pair].tolist())
            loss = flow_loss(
                policy,
                inputs,
                state[pair],
                actions[pair],
                eps[i : i + 1].expand(2, -1, -1),
                t[i : i + 1].expand(2),
                c['method'],
            )
            assert loss.shape == (2, 8, 7)
            errors.append(loss.mean((1, 2)))
    values = torch.stack(errors).cpu().numpy()
    assert np.isfinite(values).all()
    train, val = values.mean(0, dtype=np.float64)
    return {'train_fm': float(train), 'val_fm': float(val), 'pairs': n}


def record(folder, at, scores, losses=None):
    path = folder / 'metrics.json'
    rows = json.loads(path.read_text()) if path.exists() else {}
    row = rows.setdefault(str(at), {'step': at})
    if losses:
        row.update(losses)
    if scores:
        row['val_sr'] = scores['score']
        row['counts'] = scores['counts']
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(rows, indent=2, allow_nan=False))
    tmp.replace(path)
    print('metrics', row, flush=True)
