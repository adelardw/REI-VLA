import json
import sys
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq


def prepare(suite):
    src = Path('libero') / suite
    out = Path('data') / suite.replace('_', '-')
    out.mkdir(exist_ok=True, parents=True)
    table = pq.read_table(sorted((src / 'data').rglob('*.parquet'))).sort_by('index')
    assert np.array_equal(table['index'].to_numpy(), np.arange(len(table)))
    ep, fr, t, ts = [
        table[k].to_numpy() for k in ('episode_index', 'frame_index', 'task_index', 'timestamp')
    ]
    s, a = [
        np.asarray(table[k].to_pylist(), dtype=np.float32) for k in ['observation.state', 'action']
    ]
    assert (
        s.shape == (len(ep), 8)
        and a.shape == (len(ep), 7)
        and np.isfinite(a).all()
        and np.isfinite(s).all()
    )
    assert set(a[:, -1]) == {0.0, 1.0}
    tab = pq.read_table(src / 'meta/tasks.parquet').to_pandas()
    texts = {int(i): str(x) for x, i in tab.task_index.items()}
    assert set(texts) == set(range(10))
    meta = pq.read_table(sorted((src / 'meta/episodes').rglob('*.parquet'))).to_pylist()
    assert len(set(ep)) == len(meta)
    split = json.loads(Path('fixtures/split.json').read_text())[suite.replace('_', '-')]
    val = set(split['validation_ids'])
    assert set(ep) - val == set(split['train_ids']) and len(val) == 50
    assert all(len(val.intersection(ep[t == task])) == 5 for task in range(10))
    # These 16 anchors build the loss probes only. Training indexes the full videos.
    fit = ~np.isin(ep, list(val))
    ix = []
    frames = {}
    cam = 'videos/observation.images.image/'
    for r in sorted(meta, key=lambda x: x['episode_index']):
        lo, hi = r['dataset_from_index'], r['dataset_to_index']
        assert (
            np.all(ep[lo:hi] == r['episode_index'])
            and np.array_equal(fr[lo:hi], np.arange(hi - lo))
            and hi - lo >= 8
        )
        path = src / (
            cam + f'chunk-{r[cam + "chunk_index"]:03d}/file-{r[cam + "file_index"]:03d}.mp4'
        )
        for j in np.unique(np.linspace(lo, hi - 8, 16, dtype=int)):
            sec = r[cam + 'from_timestamp'] + ts[j]
            frames.setdefault(path, {}).setdefault(round(sec * 20), []).append(len(ix))
            ix.append(j)
    ix = np.asarray(ix)
    assert np.all(ep[ix] == ep[ix + 7]) and set(ep[ix]) == set(ep)
    data = np.lib.format.open_memmap(
        out / 'pixels.next', mode='w+', dtype='uint8', shape=(len(ix), 384, 256)
    )
    for path, by_pos in sorted(frames.items()):
        with av.open(str(path)) as video:
            video.streams.video[0].thread_count = 3
            for f in video.decode(video=0):
                pos = round(f.time * 20)
                if pos in by_pos:
                    data[by_pos.pop(pos)] = f.to_ndarray(format='yuv420p')
                if not by_pos:
                    break
        assert not by_pos, (path, len(by_pos))
    data.flush()
    np.savez(
        out / 'windows.npz',
        state=s[ix],
        action=a[ix[:, None] + np.arange(8)],
        task=t[ix],
        episode=ep[ix],
        frame=ix,
        train=fit[ix],
        texts=np.array([texts[i] for i in range(10)]),
        state_mean=s[fit].mean(0),
        state_std=s[fit].std(0).clip(1e-3),
        action_mean=a[fit].mean(0),
        action_std=a[fit].std(0).clip(1e-3),
    )
    (out / 'pixels.next').replace(out / 'pixels.npy')
    print(suite, len(meta), len(val), len(ix), flush=True)


if __name__ == '__main__':
    for suite in sys.argv[1:] or ['libero_goal', 'libero_spatial', 'libero_object', 'libero_10']:
        prepare(suite)
