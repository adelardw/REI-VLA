"""Small CPU test of the actual training loss, decoding, selection and reload code."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from alternating_reivla import AlternatingReiVLA, DenseAE
from tests.check_models import tiny
from vla_rei0 import LoRAE, VLARei0

from checkpoints import archive_path, select_checkpoints, snapshot_hash, verified_load
from epochs.worker import write
from inference import chunk
from train import accumulate


def check(kind, method):
    vlm, inputs = tiny(kind)
    if method == 'ActionExpert':
        policy = DenseAE(vlm, ae_dim=64)
    elif method == 'LELE':
        policy = AlternatingReiVLA.from_vlm(vlm, {'r': 8, 'alpha': 8}, ae_dim=32, attention_rank=8)
    else:
        policy = VLARei0.from_vlm(vlm, {'r': 8, 'alpha': 8}, ae_dim=32)
    policy.eval()
    state, actions = torch.randn(2, 8), torch.randn(2, 8, 7)
    arrays = state, actions, torch.randn_like(actions), torch.tensor([0.1, 0.7])
    params = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(params.values(), lr=1e-4)
    if method == 'ReiVLA':
        for adapter in policy.modules():
            if isinstance(adapter, LoRAE):
                adapter.dropout.p = 0.05
                adapter.dropout.train()
    loss, size = accumulate(policy, method, inputs, arrays, opt, 1, 'cpu')
    assert size == 1 and 0 < loss < float('inf')
    assert all(p.grad is not None and p.grad.isfinite().all() for p in params.values())
    opt.step()
    policy.eval()
    for n in (1, 2):
        out = chunk(policy, state, inputs, n)
        assert out.shape == actions.shape and out.isfinite().all()
    print(kind, method, 'OK')


def selection(folder):
    config = {'seed': 401}
    metrics = {}
    for step, loss, sr in ((1, 0.8, 0.2), (2, 0.4, 0.3), (3, 0.6, 0.7)):
        ck = {
            'config': config,
            'weights': {'w': torch.tensor(step)},
            'step': step,
            'inputs_sha256': 'fixture',
        }
        snapshot_hash(archive_path(folder, step), ck)
        metrics[str(step)] = {'step': step, 'val_fm': loss, 'val_sr': sr}
    write(folder / 'metrics.json', metrics)
    picked = select_checkpoints(folder)
    assert picked == json.loads((folder / 'selection.json').read_text())
    for name, step in [('best_loss', 2), ('best_sr', 3)]:
        w = verified_load(
            folder / (name + '.pt'), picked[name], config, {'w': torch.tensor(0)}, 'fixture'
        )
        assert w['w'].item() == step
    print('Independent Val FM and SR selection + reload OK')


if __name__ == '__main__':
    os.environ.pop('REI_EPOCH_ARCHIVE', None)
    with TemporaryDirectory() as tmp:
        selection(Path(tmp))
    for kind in ('smolvlm', 'paligemma', 'qwen3_vl'):
        for method in ('ReiVLA', 'ActionExpert', 'LELE'):
            check(kind, method)
