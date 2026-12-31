"""Fingerprint the actual joint training inputs and fixed validation fixtures."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def data_manifest():
    sources = []
    for suite in ('libero-spatial', 'libero-object', 'libero-goal', 'libero-10'):
        index_path = Path('full', suite + '.npz')
        sources.extend([index_path, Path('data', suite, 'windows.npz')])
        sources.extend(Path('epochs/starts', f'{suite}-{task}.npy') for task in range(10))
        with np.load(index_path, allow_pickle=False) as index:
            sources.extend(map(Path, index['paths'].tolist()))
    sources.extend([Path('full/libero-joint-loss.npz'), Path('full/phase-probe.npz')])
    manifest = {}
    for path in sorted(set(sources)):
        with path.open('rb') as stream:
            manifest[str(path)] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return manifest


def validate_inputs(config, data):
    if config['euler'] != 1 or config['horizon'] != 8 or config['execute'] != 6:
        raise ValueError('This protocol uses one Euler step and executes 6 of 8 actions')
    for suite in config['suites']:
        archive = data[suite]
        with np.load(Path('data', suite, 'windows.npz'), allow_pickle=False) as old:
            train = set(old['episode'][old['train']])
            held_out = set(old['episode'][~old['train']])
        if train & held_out or set(archive['ep']) != train:
            raise ValueError(f'Trajectory split mismatch for {suite}')
        starts = archive['ix']
        if len(archive['ep']) != len(starts) or starts[-1] + 8 > len(archive['action']):
            raise ValueError(f'Invalid action index for {suite}')
        changes = np.flatnonzero(np.diff(archive['ep']) != 0)
        if np.any(starts[changes + 1] - starts[changes] < 8):
            raise ValueError(f'Action chunk crosses an episode boundary for {suite}')
    manifest = Path('inputs.json')
    expected = json.loads(manifest.read_text())
    if data_manifest() != {k: v for k, v in expected.items() if not k.startswith('official/')}:
        raise ValueError('Input fingerprint differs from the frozen manifest')
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


def validate_official():
    from libero.libero import benchmark

    from epochs.starts import initial_states
    from study import suites

    expected = json.loads(Path('inputs.json').read_text())
    with Path('../results/joint-libero/test-starts.csv').open() as stream:
        starts = {
            (r['domain'], int(r['task']), int(r['init'])): r['start_sha256']
            for r in csv.DictReader(stream)
        }
    with Path('../results/joint-libero/validation-starts.csv').open() as stream:
        custom = {
            (r['domain'], int(r['task']), int(r['init'])): r['start_sha256']
            for r in csv.DictReader(stream)
        }
    if len(starts) != 2000 or len(custom) != 80:
        raise ValueError('Expected 2,000 test and 80 validation starts')
    for domain in suites:
        suite = benchmark.get_benchmark_dict()[domain.replace('-', '_')]()
        assert suite.n_tasks == 10
        for t in range(10):
            key = f'{domain}-{t}'
            official = np.asarray(initial_states(suite, t)[:50], dtype='<f8')
            val = np.load(f'epochs/starts/{key}.npy', allow_pickle=False)
            if hashlib.sha256(official.tobytes()).hexdigest() != expected['official/' + key]:
                raise ValueError(f'Wrong official starts for {key}')
            for i, initial in enumerate(official):
                if hashlib.sha256(initial.tobytes()).hexdigest() != starts[domain, t, i]:
                    raise ValueError(f'Test start mismatch for {key} at {i}')
            for i, initial in enumerate(val):
                if (
                    hashlib.sha256(initial.astype('<f8').tobytes()).hexdigest()
                    != custom[domain, t, i]
                ):
                    raise ValueError(f'Validation start mismatch for {key} at {i}')
            if (
                len(val) != 2
                or not np.isfinite(val).all()
                or any(np.array_equal(a, b) for a in official for b in val)
            ):
                raise ValueError(f'Invalid or overlapping validation starts for {key}')


if __name__ == '__main__':
    from full.data import training_data
    from study import suites, trials

    data = {s: training_data(s) for s in suites}
    assert sum(len(a['ix']) for a in data.values()) == 229637
    print('Inputs', validate_inputs(next(iter(trials.values())), data))
    validate_official()
    print('Verified 40 tasks, 80 validation starts and 2,000 official test starts.')
