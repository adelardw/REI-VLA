"""Immutable evaluation snapshots and independent loss/SR selection."""

import hashlib
import json
import os
import shutil
from pathlib import Path

import torch

from epochs.worker import save, write


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def archive_path(folder, step):
    path = Path(os.environ.get('REI_EPOCH_ARCHIVE', '.')) / folder / f'epoch_{step}.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def snapshot_hash(path, current):
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        for key in ('config', 'step', 'inputs_sha256'):
            if saved[key] != current[key]:
                raise ValueError(f'Checkpoint metadata mismatch at {path}')
        if saved['weights'].keys() != current['weights'].keys() or any(
            not torch.equal(saved['weights'][key], value)
            for key, value in current['weights'].items()
        ):
            raise ValueError(f'Checkpoint weights differ at {path}')
    else:
        save(path, current)
    return sha256(path)


def select_checkpoints(folder):
    rows = json.loads((folder / 'metrics.json').read_text()).values()
    selection_file = folder / 'selection.json'
    previous = json.loads(selection_file.read_text()) if selection_file.exists() else {}
    chosen = {}
    for name, field, sign in [('best_loss', 'val_fm', 1), ('best_sr', 'val_sr', -1)]:
        row = min(rows, key=lambda r: (sign * r[field], r['step']))
        source = archive_path(folder, row['step'])
        target = folder / (name + '.pt')
        old = previous.get(name, {})
        if old.get('step') != row['step'] or not target.exists() or sha256(target) != old['sha256']:
            staged = target.with_suffix('.copy')
            shutil.copyfile(source, staged)
            if sha256(staged) != sha256(source):
                raise OSError('Incomplete save of selected weights')
            staged.replace(target)
        chosen[name] = {'step': row['step'], 'value': row[field], 'sha256': sha256(target)}
    write(folder / 'selection.json', chosen)
    return chosen


def verified_load(path, selected, config, params, inputs_sha):
    if sha256(path) != selected['sha256']:
        raise ValueError(f'Checkpoint digest mismatch at {path}')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if (
        saved['config'] != config
        or saved['inputs_sha256'] != inputs_sha
        or saved['step'] != selected['step']
        or saved['weights'].keys() != params.keys()
    ):
        raise ValueError(f'Checkpoint incompatible with this evaluation at {path}')
    for name, p in params.items():
        w = saved['weights'][name]
        if w.shape != p.shape or w.dtype != p.dtype:
            raise ValueError(f'Unexpected shape or dtype for {name} at {path}')
    return saved['weights']
