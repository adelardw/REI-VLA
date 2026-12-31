"""Compare integrated actions with held-out LIBERO actions using the same initial noise."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from inference import velocity_field
from recipe import build
from study import encode, trials


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load_policy(snapshot, checkpoint):
    sha = digest(checkpoint)
    with Path('../results/joint-libero/tests.csv').open() as f:
        (row,) = [r for r in csv.DictReader(f) if r['sha256'] == sha]
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    cfg = trials[row['trial']]
    assert saved['config'] == cfg and saved['step'] == int(row['step'])
    assert saved['inputs_sha256'] == digest(Path('inputs.json'))
    assert snapshot.name == cfg['revision']
    proc = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    proc.tokenizer.padding_side = 'left'
    if cfg['backbone'] == 'SmolVLM2-500M':
        proc.image_processor.do_image_splitting = False
        proc.image_processor.size = {'longest_edge': 512}
    vlm = AutoModelForImageTextToText.from_pretrained(
        snapshot, local_files_only=True, dtype=torch.float32, attn_implementation='sdpa'
    )
    policy = build(vlm, cfg).eval()
    params = {k: v for k, v in policy.named_parameters() if v.requires_grad}
    assert params.keys() == saved['weights'].keys()
    with torch.no_grad():
        for k, v in params.items():
            assert v.shape == saved['weights'][k].shape
            v.copy_(saved['weights'][k])
    return policy, proc, row


def integrate(velocity, noise, steps, v0):
    z = noise + v0 / steps
    for k in range(1, steps):
        t = noise.new_full((len(noise),), k / steps)
        z = z + velocity(z, t) / steps
    return z


@torch.inference_mode()
def measure(policy, proc, data, indices, decompose=False):
    # Column 1 is the validation demonstration.
    frames = [Image.fromarray(frame) for frame in data['images'][indices, 1]]
    inputs = encode(policy, proc, frames, data['prompts'][indices, 1].tolist(), 'cpu')
    states = torch.tensor(data['states'][indices, 1], dtype=torch.float32)
    target = torch.tensor(data['actions'][indices, 1], dtype=torch.float32)
    velocity, _ = velocity_field(policy, states, inputs, 8)
    noises = torch.tensor(data['eps'][indices], dtype=torch.float32).transpose(0, 1)
    if not decompose:
        noises = noises[:1]
    starts = [(eps, velocity(eps, eps.new_zeros(len(eps)))) for eps in noises]
    scores = {}
    for steps in (1, 10) if decompose else (1, 2, 4, 10):
        actions = torch.stack([integrate(velocity, eps, steps, v0) for eps, v0 in starts])
        err = (actions - target).square()
        assert torch.isfinite(err).all()
        scores[f'mse8_n{steps}'] = err.mean((0, 2, 3)).tolist()
        scores[f'mse6_n{steps}'] = err[:, :, :6].mean((0, 2, 3)).tolist()
        if decompose:
            mean = actions.mean(0)
            center = (mean - target).square().mean((1, 2))
            spread = (actions - mean).square().mean((0, 2, 3))
            torch.testing.assert_close(center + spread, err.mean((0, 2, 3)))
            scores[f'mean_error_n{steps}'] = center.tolist()
            scores[f'spread_n{steps}'] = spread.tolist()
    return scores


def main(args):
    path = Path('full/phase-probe.npz')
    assert digest(path) == json.loads(Path('inputs.json').read_text())[str(path)]
    with np.load(path, allow_pickle=False) as archive:
        data = dict(archive)
    policy, proc, row = load_policy(args.snapshot, args.checkpoint)
    # Visit one demonstration per task in each pass. Rotate over four phases.
    demos = np.arange(200).reshape(40, 5).T[: args.per_task].reshape(-1)
    rows = 4 * demos + demos % 4
    tasks = set(zip(data['suites'][demos], data['task'][rows, 1]))
    assert len(tasks) == 40
    start = time.monotonic()
    with args.output.open('x') as out:
        for begin in range(0, len(rows), args.batch):
            indices = rows[begin : begin + args.batch]
            scores = measure(policy, proc, data, indices, args.decompose)
            for i, index in enumerate(indices):
                result = {
                    'trial': row['trial'],
                    'step': row['step'],
                    'sha256': row['sha256'],
                    'phase_row': index,
                    'suite': data['suites'][index // 4],
                    'task': data['task'][index, 1],
                    'episode': data['episodes'][index // 4, 1],
                }
                result.update({k: v[i] for k, v in scores.items()})
                if begin == i == 0:
                    writer = csv.DictWriter(out, fieldnames=result, lineterminator='\n')
                    writer.writeheader()
                writer.writerow(result)
            out.flush()
            print(
                row['trial'], begin + len(indices), round(time.monotonic() - start, 1), flush=True
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--per-task', type=int, choices=range(1, 6), default=5)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument(
        '--decompose', action='store_true', help='Use all four noises at N=1 and 10'
    )
    args = parser.parse_args()
    torch.set_num_threads(5)
    main(args)
