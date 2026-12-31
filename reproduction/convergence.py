"""Summarize paired validation changes within tasks and choose extension blocks."""

import json

import numpy as np


def progress(folder, history):
    steps = [r['step'] for r in history]
    if len(steps) < 5:
        return {'status': 'initial_measurements'}
    metrics = json.loads((folder / 'metrics.json').read_text())
    # Choose the reference before the latest two epochs, then compare four later points.
    best = min(steps[:-4], key=lambda s: (metrics[str(s)]['val_fm'], s))

    def scores(step):
        rows = json.loads((folder / f'loss-by-episode-{step}.json').read_text())
        rows.sort(key=lambda r: (r['suite'], r['task'], r['val_episode']))
        groups = {}
        for i, row in enumerate(rows):
            groups.setdefault((row['suite'], row['task']), []).append(i)
        ids = [(r['suite'], r['task'], r['train_episode'], r['val_episode']) for r in rows]
        return (
            ids,
            np.array(list(groups.values())),
            np.array([[r['train_fm'], r['val_fm']] for r in rows]),
        )

    reference_ids, groups, ref = scores(best)
    if groups.shape != (40, 5):
        raise ValueError('Expected five held-out demonstrations per task')
    rng = np.random.default_rng(2026)
    indices = groups[np.arange(40)[None, :, None], rng.integers(0, 5, (1000, 40, 5))]
    comparisons = []
    for step in steps[-4:]:
        ids, _, current = scores(step)
        assert ids == reference_ids
        bootstrap = (current - ref)[indices].mean(axis=(1, 2))
        low, high = np.quantile(bootstrap, [0.025, 0.975], axis=0)
        comparisons.append(
            {
                'step': step,
                'train': [float(low[0]), float(high[0])],
                'val': [float(low[1]), float(high[1])],
            }
        )
    # A practical plateau is a change within 1% in either direction of reference FM.
    # Require four successive paired intervals, and distinguish imprecision from equivalence.
    margin = 0.01 * ref[:, 1].mean()
    overfit = all(r['train'][1] < 0 and r['val'][0] > 0 for r in comparisons)
    plateau = all(r['val'][0] >= -margin and r['val'][1] <= margin for r in comparisons)
    status = 'overfitting' if overfit else 'plateau' if plateau else 'unresolved'
    return {
        'status': status,
        'reference_step': best,
        'equivalence_margin': float(margin),
        'paired_intervals': comparisons,
    }
