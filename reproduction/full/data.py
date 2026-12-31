from pathlib import Path

import numpy as np
from av import open as video_open
from PIL import Image

from full.plan import ROOT
from rgb import rgb
from study import suites


def index(domain):
    import pyarrow.parquet as pq

    src = Path('libero') / domain.replace('-', '_')
    cam = 'videos/observation.images.image/'
    fps = 20
    act = 'action'
    old = dict(np.load(Path('data') / domain / 'windows.npz', allow_pickle=False))
    train = set(old['episode'][old['train']])
    assert not train.intersection(old['episode'][~old['train']])
    table = pq.read_table(
        sorted((src / 'data').rglob('*.parquet')),
        columns=[
            'episode_index',
            'frame_index',
            'task_index',
            'timestamp',
            'observation.state',
            act,
        ],
    )
    ep, fr, t, ts = [
        table[k].to_numpy() for k in ('episode_index', 'frame_index', 'task_index', 'timestamp')
    ]
    order = np.lexsort((fr, ep))
    ep, fr, t, ts = [x[order] for x in (ep, fr, t, ts)]

    def matrix(col, n):
        return np.asarray(table[col].combine_chunks().flatten(), np.float32).reshape(-1, n)[order]

    state = matrix('observation.state', 8)
    action = matrix(act, 7)
    assert np.isfinite(state).all() and np.isfinite(action).all()
    meta = pq.read_table(sorted((src / 'meta/episodes').rglob('*.parquet'))).to_pylist()
    rows = {r['episode_index']: r for r in meta}
    paths = []
    ix = []
    file_ids = []
    positions = []
    ids, starts, lengths = np.unique(ep, return_index=True, return_counts=True)
    assert train.issubset(ids)
    for k, lo, n in zip(ids, starts, lengths):
        if k not in train:
            continue
        r = rows[k]
        assert n == r['length'] and n >= 8 and np.array_equal(fr[lo : lo + n], np.arange(n))
        path = str(
            src / (cam + f'chunk-{r[cam + "chunk_index"]:03d}/file-{r[cam + "file_index"]:03d}.mp4')
        )
        if path not in paths:
            paths.append(path)
        # Each start has exactly eight actions in this demonstration.
        j = np.arange(lo, lo + n - 7)
        pos = np.rint((float(r[cam + 'from_timestamp']) + ts[j].astype(np.float64)) * fps).astype(
            np.int64
        )
        assert np.all(np.diff(pos) == 1)
        ix.append(j)
        positions.append(pos)
        file_ids.append(np.full(len(j), paths.index(path), np.int16))
    ix = np.concatenate(ix)
    positions = np.concatenate(positions)
    file_ids = np.concatenate(file_ids)
    assert np.all(ep[ix] == ep[ix + 7]) and (np.diff(ix) > 0).all()
    assert len(ix) == sum(rows[k]['length'] - 7 for k in train)
    for i, path in enumerate(paths):
        with video_open(path) as v:
            st = v.streams.video[0]
            p = positions[file_ids == i]
            assert st.average_rate == fps and p.min() >= 0 and p.max() < st.frames, (
                path,
                p.max(),
                st.frames,
            )
    cached = old['frame'].copy()
    sub = cached[old['train']]
    assert np.array_equal(ix[np.searchsorted(ix, sub)], sub)
    assert np.allclose(state[sub], old['state'][old['train']])
    assert np.allclose(action[sub[:, None] + np.arange(8)], old['action'][old['train']])
    assert t[ix].min() >= 0 and t[ix].max() < len(old['texts'])
    out = ROOT / (domain + '.npz')
    with out.with_suffix('.tmp').open('wb') as f:
        np.savez(
            f,
            cached=cached,
            ix=ix,
            task=t[ix],
            ep=ep[ix],
            state=state,
            action=action,
            paths=paths,
            file_id=file_ids,
            pos=positions,
            fps=fps,
        )
    out.with_suffix('.tmp').replace(out)
    print(domain, len(train), len(ix), len(paths), flush=True)


class Video:
    def __init__(self, a):
        self.a = a
        self.open = {}

    def __getitem__(self, i):
        a = self.a
        fid = int(a['file_id'][i])
        if fid not in self.open:
            v = video_open(str(a['paths'][fid]))
            v.streams.video[0].thread_count = 1
            self.open[fid] = v
        v = self.open[fid]
        st = v.streams.video[0]
        fps = int(a['fps'])
        pos = int(a['pos'][i])
        v.seek(round(pos / fps / float(st.time_base)), stream=st)
        for f in v.decode(video=0):
            j = round(f.time * fps)
            if j == pos:
                return rgb(f.to_ndarray(format='yuv420p'))
            if j > pos:
                break
        raise ValueError((fid, pos))


def training_data(domain):
    a = dict(np.load(ROOT / (domain + '.npz'), allow_pickle=False))
    with np.load(Path('data') / domain / 'windows.npz', allow_pickle=False) as old:
        for name in ['action', 'state']:
            for postfix in ['_mean', '_std']:
                a[name + postfix] = old[name + postfix]
            a[name] = (a[name] - a[name + '_mean']) / a[name + '_std']
        a['texts'] = old['texts']
    a['pixels'] = Video(a)
    return a


def sample(d, a, i, c, rng):
    j = a['ix'][i]
    image = a['pixels'][i]
    prompt = a['texts'][a['task'][i]]
    action = a['action'][j : j + 8]
    state = a['state'][j]
    return (
        Image.fromarray(image),
        str(prompt),
        np.pad(state, (0, c['state_dim'] - len(state))),
        action,
    )


def check(d):
    import time

    a = training_data(d)
    old = dict(np.load(Path('data') / d / 'windows.npz'))
    planes = np.load(Path('data') / d / 'pixels.npy', mmap_mode='r')
    rng = np.random.default_rng(401)
    for j in rng.choice(np.flatnonzero(old['train']), 30, replace=False):
        i = np.searchsorted(a['ix'], a['cached'][j])
        assert np.array_equal(a['pixels'][i], rgb(planes[j])), (d, i, j)
    start = time.monotonic()
    for i in [0, len(a['ix']) - 1, *rng.choice(len(a['ix']), 64, replace=False)]:
        row = sample(d, a, i, {'dataset': d, 'state_dim': a['state'].shape[1]}, rng)
        assert row[3].shape == (8, 7) and row[1].strip()
    print(
        'verified',
        d,
        len(a['ix']),
        round(1000 * (time.monotonic() - start) / 66, 2),
        'ms/frame',
        flush=True,
    )


if __name__ == '__main__':
    import sys

    for d in sys.argv[1:] or list(suites):
        index(d)
        check(d)
