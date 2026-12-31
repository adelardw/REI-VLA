"""Reproduce the fixed-checkpoint Euler comparison from the validation records."""

from collections import defaultdict
from statistics import mean

import numpy as np

from verify_results import SUITES, TABLES, close, read, start

METHODS = ('Dense AE', 'ReiVLA + FFN')


def paired_rollouts():
    cohort = {
        r['trial']: r for r in read(TABLES / 'paired-history.csv') if r['test_selection'] == 'min'
    }
    assert len(cohort) == 14
    refs = {start(r): r for r in read(TABLES / 'validation-starts.csv')}
    test = read(TABLES / 'test-starts.csv')
    assert len(refs) == 80 and len(test) == 2000
    assert {r['start_sha256'] for r in test}.isdisjoint(r['start_sha256'] for r in refs.values())
    assert {start(r)[:2] for r in test} == {k[:2] for k in refs}
    one = {}
    for r in read(TABLES / 'validation-episodes.csv.gz'):
        t = r['trial']
        if t in cohort and r['step'] == cohort[t]['step']:
            assert (t, start(r)) not in one and r['success'] in ('0', '1')
            one[t, start(r)] = int(r['success'])
    loss = defaultdict(list)
    for r in read(TABLES / 'loss-pairs.csv.gz'):
        t = r['trial']
        if t in cohort and r['step'] == cohort[t]['step']:
            loss[t, r['suite'], int(r['task'])].append(float(r['val_fm']))
    paired = defaultdict(dict)
    for r in read(TABLES / 'validation-euler10.csv.gz'):
        t, k = r['trial'], start(r)
        assert k not in paired[t] and r['euler'] == '10' and r['success'] in ('0', '1')
        assert r['step'] == cohort[t]['step'] and r['checkpoint_sha256'] == cohort[t]['sha256']
        assert all(r[f] == refs[k][f] for f in ('start_sha256', 'seed'))
        paired[t][k] = (one[t, k], int(r['success']))
    assert set(paired) == set(cohort)
    assert len(one) == 80 * len(cohort)
    scores = defaultdict(list)
    tasks = [(s, i) for s in SUITES for i in range(10)]
    print('## Same weights, same validation starts\n')
    print('| Backbone | Seed | Policy | Step | Val FM | N=1 | N=10 | Only 1 | Only 10 |')
    print('|---|---:|---|---:|---:|---:|---:|---:|---:|')
    for t, r in cohort.items():
        assert paired[t].keys() == refs.keys()
        fm = [loss[t, s, i] for s, i in tasks]
        assert all(len(group) == 5 for group in fm)
        close(np.mean(fm), r['val_fm'])
        outcomes = np.array([[paired[t][s, i, j] for j in (0, 1)] for s, i in tasks])
        a, b = outcomes.sum(axis=(0, 1))
        assert a == int(r['val_success'])
        both = outcomes.prod(axis=-1).sum()
        scores[r['model']].append(np.column_stack([np.mean(fm, axis=1), outcomes.mean(axis=1)]))
        print(
            f'| {r["backbone"]} | {r["seed"]} | {r["model"]} | {int(r["step"]):,} | '
            f'{float(r["val_fm"]):.5f} | {a}/80 | {b}/80 | {a - both} | {b - both} |'
        )
    print('\n## Task-level comparison\n')
    print('| Policy | SR 1 | SR 10 | Difference (pp) | 95% interval | Corr(FM, SR 1 − SR 10) |')
    print('|---|---:|---:|---:|---:|---:|')
    rng = np.random.default_rng(2026)
    ids = 10 * np.arange(4)[None, :, None] + rng.integers(10, size=(10000, 4, 10))

    def interval(x):
        lo, hi = np.quantile(x[ids].mean(axis=(1, 2)), [0.025, 0.975])
        return f'[{lo:.2f}, {hi:.2f}]'

    differences = []
    for method in METHODS:
        assert len(scores[method]) == 7
        fm, a, b = np.mean(scores[method], axis=0).T
        diff = 100 * (a - b)
        differences.append(diff)
        print(
            f'| {method} | {a.mean():.2%} | {b.mean():.2%} | {diff.mean():+.2f} | '
            f'{interval(diff)} | {np.corrcoef(fm, diff)[0, 1]:+.3f} |'
        )
    contrast = differences[1] - differences[0]
    print(
        f'\nReiVLA minus Dense AE difference in the one-step advantage is '
        f'{contrast.mean():+.2f} pp with interval {interval(contrast)}.'
    )


def endpoint_scores():
    checks = {
        r['sha256']: r
        for r in read(TABLES / 'tests.csv')
        if r['seed'] == '401' and r['model'] in METHODS
    }
    val = {(r['suite'], r['task'], r['val_episode']) for r in read(TABLES / 'loss-pairs.csv.gz')}
    assert len(val) == 200 and len(checks) == 12
    rows = defaultdict(dict)
    for r in read(TABLES / 'euler-actions.csv.gz'):
        key = r['sha256']
        assert (r['suite'], r['task'], r['episode']) in val
        assert all(r[k] == checks[key][k] for k in ('trial', 'step'))
        idx = int(r['phase_row'])
        assert idx not in rows[key] and idx % 4 == (idx // 4) % 4
        rows[key][idx] = r
    assert rows.keys() == checks.keys()
    common = set.intersection(*(set(group) for group in rows.values()))
    assert common == {4 * i + i % 4 for i in range(0, 200, 5)}
    for i in common:
        assert len({(g[i]['suite'], g[i]['task'], g[i]['episode']) for g in rows.values()}) == 1
    print('\n## Action error on the 40 shared validation observations\n')
    print('| Backbone | Policy | Selection | Step | Val FM | MSE 1 | MSE 2 | MSE 4 | MSE 10 |')
    print('|---|---|---|---:|---:|---:|---:|---:|---:|')
    for key, check in checks.items():
        group = rows[key]
        assert len(group) == (200 if check['backbone'] == 'SmolVLM2' else 40)
        assert len({(group[i]['suite'], group[i]['task']) for i in common}) == 40
        scores = [mean(float(group[i][f'mse8_n{n}']) for i in common) for n in (1, 2, 4, 10)]
        print(
            f'| {check["backbone"]} | {check["model"]} | {check["selection"]} | '
            f'{int(check["step"]):,} | {float(check["val_FM"]):.5f} | '
            + ' | '.join(f'{v:.5f}' for v in scores)
            + ' |'
        )
    print('\n## SmolVLM2 on all 200 validation demonstrations\n')
    print('| Policy | Selection | Horizon | MSE 1 | MSE 2 | MSE 4 | MSE 10 |')
    print('|---|---|---:|---:|---:|---:|---:|')
    for key, check in checks.items():
        if check['backbone'] != 'SmolVLM2':
            continue
        group = rows[key].values()
        assert {(r['suite'], r['task'], r['episode']) for r in group} == val
        for horizon in (8, 6):
            scores = [mean(float(r[f'mse{horizon}_n{n}']) for r in group) for n in (1, 2, 4, 10)]
            print(
                f'| {check["model"]} | {check["selection"]} | {horizon} | '
                + ' | '.join(f'{v:.5f}' for v in scores)
                + ' |'
            )
    print('\n## Sensitivity to initial noise on SmolVLM2\n')
    print('| Policy | N | Mean MSE | MSE of mean prediction | Output variance |')
    print('|---|---:|---:|---:|---:|')
    draws = defaultdict(dict)
    for r in read(TABLES / 'euler-noise.csv'):
        key, i = r['sha256'], int(r['phase_row'])
        assert checks[key]['backbone'] == 'SmolVLM2' and checks[key]['selection'] == 'min'
        assert i in common and i not in draws[key]
        assert all(r[k] == rows[key][i][k] for k in ('suite', 'task', 'episode', 'step', 'trial'))
        for n in (1, 10):
            parts = float(r[f'mean_error_n{n}']) + float(r[f'spread_n{n}'])
            assert abs(float(r[f'mse8_n{n}']) - parts) < 1e-5
        draws[key][i] = r
    assert len(draws) == 2
    for key, group in draws.items():
        assert group.keys() == common
        for n in (1, 10):
            values = [
                mean(float(r[f'{k}_n{n}']) for r in group.values())
                for k in ('mse8', 'mean_error', 'spread')
            ]
            print(
                f'| {checks[key]["model"]} | {n} | ' + ' | '.join(f'{v:.5f}' for v in values) + ' |'
            )


if __name__ == '__main__':
    paired_rollouts()
    endpoint_scores()
