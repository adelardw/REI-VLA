"""Rebuild only the LIBERO inputs. No model initialization or training."""

import hashlib
import json
from pathlib import Path

import numpy as np

from full.data import index
from inputs import data_manifest
from prepare_libero import prepare
from rgb import rgb
from study import load, suites


def build_probes():
    # Keep the actual random draws, row IDs and order, independent of the RNG version.
    with np.load('fixtures/probes.npz', allow_pickle=False) as file:
        recipe = dict(file)
    for name in ('libero-joint-loss', 'phase-probe'):
        a = {k.split('__')[1]: v for k, v in recipe.items() if k.startswith(name + '__')}
        phase = name == 'phase-probe'
        rows = a['rows'] if phase else a['ids']
        order = (
            (
                'images',
                'states',
                'actions',
                'prompts',
                'task',
                'rows',
                'eps',
                't',
                'episodes',
                'suites',
            )
            if phase
            else (
                'domains',
                'episodes',
                'ids',
                'prompts',
                'images',
                'states',
                'actions',
                'eps',
                't',
            )
        )
        parts = []
        for domain in suites:
            w = load(domain)
            at = a['suites'] == domain if phase else a['domains'] == domain
            idx = rows[np.repeat(at, 4) if phase else at]
            pairs = idx.reshape(-1, 2)
            assert w['train'][pairs[:, 0]].all() and not w['train'][pairs[:, 1]].any()
            assert np.array_equal(w['task'][pairs[:, 0]], w['task'][pairs[:, 1]])
            ids = a['episodes'][at]
            assert np.array_equal(w['episode'][idx], np.repeat(ids, 4, axis=0) if phase else ids)
            frames = np.stack([rgb(w['pixels'][i], 'train' if phase else 'old') for i in idx.flat])
            parts.append(
                {
                    'images': frames.reshape(*idx.shape, 256, 256, 3),
                    'states': w['state'][idx],
                    'actions': w['action'][idx],
                    'prompts': w['texts'][w['task'][idx]],
                    'task': w['task'][idx],
                }
            )
        for field in order:
            if field not in a:
                a[field] = np.concatenate([p[field] for p in parts])
            if hashlib.sha256(a[field].tobytes()).hexdigest() != str(a[field + '_digest']):
                raise ValueError(f'{name} {field} differs from the original run')
        np.savez_compressed('full/' + name + '.npz', **{k: a[k] for k in order})
        print('Rebuilt', name)


def assemble():
    build_probes()
    root = Path('epochs/starts')
    root.mkdir(exist_ok=True)
    with np.load('fixtures/validation.npz', allow_pickle=False) as fixed:
        assert set(fixed.files) == {f'{s}-{i}' for s in suites for i in range(10)}
        for name in fixed.files:
            np.save(root / name, fixed[name], allow_pickle=False)
    expected = json.loads(Path('inputs.json').read_text())
    actual = data_manifest()
    differences = [
        k for k, v in expected.items() if not k.startswith('official/') and actual.get(k) != v
    ]
    if differences:
        raise ValueError(f'Unexpected file hashes: {differences}')
    print('Training inputs and validation fixtures match the original manifest.')


if __name__ == '__main__':
    for suite in suites:
        prepare(suite.replace('-', '_'))
        index(suite)
    assemble()
