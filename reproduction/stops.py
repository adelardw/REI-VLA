"""Recompute the current stopping rule from archived demonstration-level losses."""

import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from convergence import progress
from verify_results import TABLES, read


def decisions():
    pairs = defaultdict(list)
    for row in read(TABLES / 'loss-pairs.csv.gz'):
        key, step = row.pop('trial'), int(row.pop('step'))
        for field in ('task', 'train_episode', 'val_episode'):
            row[field] = int(row[field])
        for field in ('train_fm', 'val_fm'):
            row[field] = float(row[field])
        pairs[key, step].append(row)
    checks = defaultdict(list)
    for row in read(TABLES / 'curves.csv'):
        checks[row['trial']].append({'step': int(row['step']), 'val_fm': float(row['val_fm'])})
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        for key, history in sorted(checks.items()):
            metrics = {row['step']: row for row in history}
            (folder / 'metrics.json').write_text(json.dumps(metrics))
            for i, step in enumerate(metrics):
                (folder / f'loss-by-episode-{step}.json').write_text(json.dumps(pairs[key, step]))
                trend = progress(folder, history[: i + 1])
                if trend['status'] in ('overfitting', 'plateau'):
                    yield key, history[-1]['step'], step, trend['status']
                    break
            else:
                yield key, history[-1]['step'], None, trend['status']


def replay():
    print('trial,recorded_last_step,first_stop_under_current_rule,status')
    for key, last, step, status in decisions():
        print(key, last, step or '', status, sep=',')


if __name__ == '__main__':
    replay()
