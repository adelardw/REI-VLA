"""Reproduce the seven-pair comparison, with checkpoint and overfitting context."""

import argparse
import csv
from collections import defaultdict
from statistics import mean, median

from stops import decisions
from verify_results import TABLES, close, read

METHODS = ('Dense AE', 'ReiVLA + FFN')
EPOCH_SIZE = 229637
SIX = 172228


def histories():
    # Match the two published minimum-loss tests within a backbone and seed.
    pairs = defaultdict(dict)
    tests = {}
    for t in read(TABLES / 'tests.csv'):
        if t['model'] not in METHODS:
            continue
        tests[t['trial'], int(t['step'])] = t
        if t['selection'] == 'min':
            pair = pairs[t['backbone'], t['seed']]
            assert t['model'] not in pair
            pair[t['model']] = t['trial']
    keys = [
        (b, s, m, pair[m])
        for (b, s), pair in sorted(pairs.items())
        if len(pair) == 2
        for m in METHODS
    ]
    assert keys and len({k for _, _, _, k in keys}) == len(keys)
    stops = {k: step for k, _, step, reason in decisions() if reason == 'overfitting'}
    episodes = defaultdict(list)
    for r in read(TABLES / 'validation-episodes.csv.gz'):
        episodes[r['trial'], int(r['step'])].append(int(r['success']))
    curves = defaultdict(dict)
    for line, r in enumerate(read(TABLES / 'curves.csv'), 2):
        k, step = r['trial'], int(r['step'])
        outcomes = episodes[k, step]
        assert len(outcomes) == 80 and step not in curves[k] and int(r['examples']) == step * 8
        close(r['val_sr_pct'], 100 * sum(outcomes) / len(outcomes))
        test = tests.get((k, step))
        if test:
            assert r['sha256'] == test['sha256']
        curves[k][step] = {
            'step': step,
            'examples': int(r['examples']),
            'epochs': round(int(r['examples']) / EPOCH_SIZE, 6),
            'online_train_fm': float(r['online_train_fm']),
            'train_fm': float(r['train_fm']),
            'val_fm': float(r['val_fm']),
            'val_success': sum(outcomes),
            'val_sr_pct': float(r['val_sr_pct']),
            **{name: float(value) for name, value in r.items() if name.startswith('libero-')},
            'test_sr_pct': float(test['test_SR_pct']) if test else '',
            'test_selection': test['selection'] if test else '',
            'lr': float(r['lr']),
            'trial': k,
            'curves_line': line,
            'sha256': r['sha256'],
        }
    result = []
    for backbone, seed, method, k in keys:
        history = {}
        curve = curves[k]
        best = min(curve, key=lambda s: (curve[s]['val_fm'], s))
        peak = min(curve, key=lambda s: (-curve[s]['val_sr_pct'], s))
        assert curve[best]['test_selection'] == 'min'
        running_min = float('inf')
        for step, row in sorted(curve.items()):
            val = row['val_fm']
            running_min = min(running_min, val)
            after = step >= best
            # A larger loss before the global minimum is not a post-minimum rise.
            history[step] = {
                'backbone': backbone,
                'seed': seed,
                'model': method,
                **row,
                'val_minus_train': val - row['train_fm'],
                'min_so_far': running_min,
                'rise_from_min_so_far_pct': 100 * (val / running_min - 1),
                'min_step': best,
                'peak_sr_step': peak,
                'last_step': max(curve),
                'val_rise_after_min_pct': 100 * (val / curve[best]['val_fm'] - 1) if after else '',
                'train_change_after_min_pct': 100 * (row['train_fm'] / curve[best]['train_fm'] - 1)
                if after
                else '',
                'first_overfit_check': stops.get(k, ''),
                'overfit_flag_by_step': int(k in stops and step >= stops[k]),
            }
        result.append(history)
    return result


def report(runs):
    common = sorted(set.intersection(*(set(h) for h in runs)))
    assert SIX in common
    n = len(runs) // 2
    print('## All shared steps\n')
    print(
        '| Step | Examples | Dense successes | Rei successes | Dense Val SR | Rei Val SR | Past min D / R |'
    )
    print('|---:|---:|---:|---:|---:|---:|---:|')
    for s in common:
        counts = [sum(h[s]['val_success'] for h in runs[i::2]) for i in range(2)]
        past = [sum(s > h[s]['min_step'] for h in runs[i::2]) for i in range(2)]
        size = 80 * n
        print(
            f'| {s:,} | {s * 8:,} | {counts[0]}/{size} | {counts[1]}/{size} | '
            f'{100 * counts[0] / size:.2f}% | {100 * counts[1] / size:.2f}% | {past[0]} / {past[1]} |'
        )
    print('\n## Loss at the same steps\n')
    print('Each column gives Dense AE / ReiVLA + FFN. Gap is validation FM minus fixed train FM.\n')
    print('| Step | Online train FM | Fixed train FM | Val FM | Gap | Flagged |')
    print('|---:|---:|---:|---:|---:|---:|')
    for step in common:
        rows = [[h[step] for h in runs[i::2]] for i in range(2)]
        cells = []
        for field in ('online_train_fm', 'train_fm', 'val_fm', 'val_minus_train'):
            cells.append(' / '.join(f'{mean(r[field] for r in group):.5f}' for group in rows))
        flags = [sum(r['overfit_flag_by_step'] for r in group) for group in rows]
        print(f'| {step:,} | {" | ".join(cells)} | {flags[0]} / {flags[1]} |')
    print('\n## Four checkpoint rules\n')
    print(
        '| Checkpoint | Policy | Train FM | Val FM | Mean rise | Median rise | Flagged | Val SR | Test SR |'
    )
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for label, field in [
        ('Min Val FM', 'min_step'),
        ('Six epochs', None),
        ('Peak Val SR', 'peak_sr_step'),
        ('Last check', 'last_step'),
    ]:
        for i, method in enumerate(METHODS):
            rows = [h[h[SIX][field] if field else SIX] for h in runs[i::2]]
            train, val, val_sr = [
                mean(r[f] for r in rows) for f in ('train_fm', 'val_fm', 'val_sr_pct')
            ]
            test = [r['test_sr_pct'] for r in rows if r['test_sr_pct'] != '']
            sr = f'{mean(test):.2f}%' if len(test) == n else f'— ({len(test)}/{n})'
            rise = [r['val_rise_after_min_pct'] for r in rows]
            flags = sum(r['overfit_flag_by_step'] for r in rows)
            print(
                f'| {label} | {method} | {train:.5f} | {val:.5f} | {mean(rise):.2f}% | '
                f'{median(rise):.2f}% | {flags}/{n} | {val_sr:.2f}% | {sr} |'
            )
    print()
    print('## Individual runs at six epochs\n')
    print(
        '| Backbone | Seed | Policy | Minimum step | Min Val FM | Train FM at six | Val FM at six | Rise | Val SR at six | First flag |'
    )
    print('|---|---:|---|---:|---:|---:|---:|---:|---:|---:|')
    for h in runs:
        r = h[SIX]
        m = h[r['min_step']]
        print(
            f'| {r["backbone"]} | {r["seed"]} | {r["model"]} | {m["step"]:,} | {m["val_fm"]:.5f} | '
            f'{r["train_fm"]:.5f} | {r["val_fm"]:.5f} | {r["val_rise_after_min_pct"]:.2f}% | '
            f'{r["val_sr_pct"]:.2f}% | {r["first_overfit_check"]:,} |'
        )

    print('\n## Additional tests after the minimum, seed 401\n')
    print(
        '| Backbone | Policy | Min step | Later step | Val FM rise | Test SR at min | Test SR later | Change (pp) |'
    )
    print('|---|---|---:|---:|---:|---:|---:|---:|')
    for h in runs:
        for r in h.values():
            if r['seed'] != '401' or r['test_selection'] != 'later':
                continue
            m = h[r['min_step']]
            print(
                f'| {r["backbone"]} | {r["model"]} | {m["step"]:,} | {r["step"]:,} | '
                f'{r["val_rise_after_min_pct"]:.2f}% | {m["test_sr_pct"]:.2f}% | '
                f'{r["test_sr_pct"]:.2f}% | {r["test_sr_pct"] - m["test_sr_pct"]:+.2f} |'
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', action='store_true', help='Refresh paired-history.csv')
    args = parser.parse_args()
    runs = histories()
    report(runs)
    if args.csv:
        with (TABLES / 'paired-history.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=runs[0][SIX].keys(), lineterminator='\n')
            writer.writeheader()
            for h in runs:
                writer.writerows(h.values())
