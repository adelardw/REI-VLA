"""Evaluate each policy's velocity field on matched train and held-out demonstrations."""

import numpy as np
import torch
from PIL import Image

from epochs.worker import write
from inference import evaluation_precision, velocity_field
from study import encode, paused


@torch.inference_mode()
def measure(policy, processor, folder, step):
    device = policy.vel_head.weight.device
    with np.load('full/phase-probe.npz', allow_pickle=False) as archive:
        data = dict(archive)

    def tensor(name):
        return torch.as_tensor(data[name], device=device, dtype=torch.float32)

    states, actions, eps, times = [tensor(k) for k in ('states', 'actions', 'eps', 't')]
    errors = []
    with evaluation_precision(policy):
        for row, frames in enumerate(data['images']):
            if paused():
                raise SystemExit(75)
            inputs = encode(
                policy,
                processor,
                [Image.fromarray(frame) for frame in frames],
                data['prompts'][row].tolist(),
                device,
            )
            predict, _ = velocity_field(policy, states[row], inputs, actions.shape[-2])
            repeats = []
            for noise, t in zip(eps[row], times[row], strict=True):
                z = noise + t * (actions[row] - noise)
                velocity = predict(z, t.expand(2)).float()
                repeats.append((velocity - (actions[row] - noise)).square().mean((1, 2)))
            errors.append(torch.stack(repeats).mean(0))
    losses = (
        torch.stack(errors).float().cpu().numpy().reshape(200, 4, 2).mean(axis=1, dtype=np.float64)
    )
    assert np.isfinite(losses).all()
    task = data['task'].reshape(200, 4, 2)[:, 0, 0]
    by_demo = [
        {
            'suite': str(suite),
            'task': int(t),
            'train_episode': int(ids[0]),
            'val_episode': int(ids[1]),
            'train_fm': float(loss[0]),
            'val_fm': float(loss[1]),
        }
        for suite, t, ids, loss in zip(data['suites'], task, data['episodes'], losses, strict=True)
    ]
    assert len({(r['suite'], r['val_episode']) for r in by_demo}) == 200
    assert len({(r['suite'], r['task']) for r in by_demo}) == 40
    write(folder / f'loss-by-episode-{step}.json', by_demo)
    return {
        'train_fm': float(losses[:, 0].mean()),
        'val_fm': float(losses[:, 1].mean()),
        'episodes_per_split': len(losses),
        'phases': 4,
        'noise_draws_per_phase': 4,
    }
