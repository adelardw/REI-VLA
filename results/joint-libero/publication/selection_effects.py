"""Reproduce the selection comparisons from b1d77d5. Run from the REI-VLA root."""
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path.cwd() / 'reproduction'), str(Path.cwd())]
import followup as f

out = Path(__file__).resolve().parent
with gzip.open(f.OUTPUT / 'measurements.json.gz', 'rt') as fp:
    curves, tests = f.collect(json.load(fp))
with gzip.open(f.TABLES / 'final/checks.json.gz', 'rt') as fp:
    extra = json.load(fp)
for item in extra['valsr'].values():
    m = item['done']
    k, step = m['key'], m['step']
    assert m['sha256'] == curves[k][step]['sha256'] and (k, step) not in tests
    tests[k, step] = f.outcomes(item['test'], 'test', step, m['sha256'])
assert len(curves) == 18


def save(name, rows):
    with (out / name).open('w', newline='') as fp:
        wr = csv.DictWriter(fp, fieldnames=rows[0], lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)


def select(c):
    prefix = sorted(s for s in c if s <= f.STEP)
    assert len(prefix) == 8 and prefix[-1] == 114819
    def least_loss(s):
        return float(c[s]['val_fm']), s
    return dict(full_min=min(c, key=least_loss), capped_min=min(prefix, key=least_loss),
                fixed=f.STEP, best_sr=min(prefix, key=lambda s: (-float(c[s]['val_sr_pct']), s)))


arms = ['dense', 'lora']
pairs = [(b, s) for b in f.BACKBONES for s in f.SEEDS]
keys = [f.INDEX[b, s, a] for b, s in pairs for a in arms]
chosen = {k: select(curves[k]) for k in keys}
assert len({(k, s) for k in keys for s in chosen[k].values()}) == 34
rows = []
rates = {}
for rule in chosen[keys[0]]:
    scores = []
    for k in keys:
        s = chosen[k][rule]
        ep = tests[k, s]
        assert ep.keys() == f.REF['test'].keys()
        scores.append([sum(ep[d, t, i] for i in range(50)) * 2 for d in f.SUITES for t in range(10)])
    a = rates[rule] = np.asarray(scores).reshape(9, 2, 40)
    for subset, keep in [('all', np.ones(9, bool)), ('without_401', np.array([s != 401 for _, s in pairs]))]:
        for i, d in enumerate([*f.SUITES, 'all']):
            z = a[keep, :, i*10:i*10+10] if d != 'all' else a[keep]
            avg = z.mean(axis=(0, 2))
            rows.append(dict(rule=rule, subset=subset, domain=d, dense=avg[0], rei=avg[1],
                             gap=avg[1]-avg[0], pairs_rei_wins=(z[:, 1].mean(1)>z[:, 0].mean(1)).sum()))
save('suite_effects.csv', rows)
draws = np.random.default_rng(8149).integers(10, size=(50000, 4, 10))
draws = (draws + 10*np.arange(4)[None, :, None]).reshape(-1, 40)
contrasts = []
for left, right in [('full_min', 'capped_min'), ('capped_min', 'fixed'),
                    ('full_min', 'fixed'), ('fixed', 'best_sr'), ('capped_min', 'best_sr')]:
    diff = rates[right] - rates[left]
    gap = diff[:, 1] - diff[:, 0]
    lo, hi = np.quantile(gap.mean(0)[draws].mean(1), [.025, .975])
    contrasts.append(dict(before=left, after=right, dense_changed=sum(chosen[k][left]!=chosen[k][right] for k in keys[::2]),
                          rei_changed=sum(chosen[k][left]!=chosen[k][right] for k in keys[1::2]),
                          dense_delta=diff[:, 0].mean(), rei_delta=diff[:, 1].mean(), gap_change=gap.mean(),
                          low=lo, high=hi, positive_pairs=(gap.mean(1)>0).sum()))
save('paired_contrasts.csv', contrasts)
checks = []
for b in ('smol', 'qwen', 'pali'):
    reports = {m:extra['isolated'][b+'/'+m]['report'] for m in ['dense','original','merged','reverse']}
    base = reports['original']['generations']
    for m, r in reports.items():
        assert len(base) == len(r['generations']) == 20
        assert [(a['frame'], a['question']) for a in base] == [(a['frame'], a['question']) for a in r['generations']]
        same = sum(x['tokens'] == y['tokens'] for x,y in zip(base,r['generations']))
        checks.append(dict(backbone=b, mode=m, equal_tokens_to_original=same, prompts=len(base)))
save('isolated_text.csv', checks)
controls = []
for label, records in sorted(extra['scenes'].items()):
    index = {(r['condition'], r['task'], r['init']): r for r in records}
    pairs_ok = both_grasps = 0
    assert len(index) == len(records) == 400
    for t in range(10):
        for i in range(10):
            x, y = [index[d,t,i] for d in ('control','change_goal')]
            assert x['frame_sha256'] == y['frame_sha256'] and x['noise_seed'] == y['noise_seed']
            assert x['target'] != y['target']
            pairs_ok += int(x['success'] and y['success'])
            both_grasps += int(x['first_correct'] and y['first_correct'])
    controls.append(dict(policy=label, both_success=pairs_ok, both_first_grasps=both_grasps, n=100))
save('two_commands.csv', controls)
shared = sorted(set.intersection(*(set(curves[k]) for k in keys)))
assert len(shared) == 12 and shared[-1] == 172228
trajectory = []
for step in shared:
    record = dict(step=step)
    for metric in ('train_fm', 'val_fm', 'val_sr_pct'):
        values = np.asarray([float(curves[k][step][metric]) for k in keys]).reshape(9, 2)
        for i, arm in enumerate(arms):
            record[arm+'_'+metric] = values[:, i].mean()
        if metric == 'val_fm':
            fm = values[:, 0] < values[:, 1]
        if metric == 'val_sr_pct':
            sr = values[:, 0] < values[:, 1]
    record.update(dense_lower_val_fm=int(fm.sum()), rei_higher_val_sr=int(sr.sum()),
                  jointly=int((fm & sr).sum()))
    trajectory.append(record)
save('common_history.csv', trajectory)
rank = []
for i, (b, seed) in enumerate(pairs):
    a, r = [curves[f.INDEX[b, seed, m]] for m in arms]
    d, l = a[f.STEP], r[f.STEP]
    gaps = [float(r[s]['val_sr_pct']) - float(a[s]['val_sr_pct']) for s in shared]
    rank.append(dict(backbone=f.BACKBONES[b], seed=seed, step=f.STEP,
                     dense_val_fm=d['val_fm'], rei_val_fm=l['val_fm'],
                     dense_test=rates['fixed'][i, 0].mean(), rei_test=rates['fixed'][i, 1].mean(),
                     avg_val_sr_diff_all_12=np.mean(gaps), avg_val_sr_diff_last_8=np.mean(gaps[-8:])))
save('fixed_pair_audit.csv',rank)
print('Last eight checks, Dense FM lower and REI Val SR higher',
      sum(r['jointly'] for r in trajectory[-8:]), 'of 72 repeated comparisons')
print('Verified all four rules on 34 distinct snapshots and 40 shared tasks.')
