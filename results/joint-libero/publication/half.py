"""Stability of retrospective validation SR selection, using only the 80 validation starts."""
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
    new = json.load(fp)['trials']
old = {}
with gzip.open(f.TABLES / 'validation-episodes.csv.gz', 'rt') as fp:
    for r in csv.DictReader(fp):
        trial = r['trial']
        if trial not in f.TRIALS:
            continue
        scores = old.setdefault((trial, int(r['step'])), {})
        assert f.start(r) not in scores
        scores[f.start(r)] = int(r['success'])

with (f.OUTPUT / 'history.csv').open() as fp:
    val = {(r['trial'], int(r['step'])): float(r['val_sr_pct']) for r in csv.DictReader(fp)}
with (f.TABLES / 'final/best_val_sr.csv').open() as fp:
    chosen = {r['trial']:int(r['step']) for r in csv.DictReader(fp)}
assert len(chosen) == 18
grid = [(d,t,i) for d in f.SUITES for t in range(10) for i in [0,1]]
assert set(grid) == set(f.REF['validation'])
draws = np.random.default_rng(8149).integers(0, 2, size=(10000, 40))
idx = np.arange(10000)
stats = []
disagreements = []
for trial, best in chosen.items():
    steps = sorted(s for k,s in val if k==trial and s<=f.STEP)
    assert len(steps) == 8
    data = []
    for s in steps:
        if trial in new:
            rows = new[trial]['history'][str(s)]['validation']
            ep = f.outcomes(rows, 'validation', s, rows[0]['checkpoint_sha256'])
        else:
            ep = old[trial, s]
        assert len(ep)==80 and sum(ep.values())*1.25==val[trial,s]
        data.append([ep[k] for k in grid])
    a = np.asarray(data).reshape(8,40,2)
    assert steps[a.sum((1,2)).argmax()]==best
    left = a[:,np.arange(40),draws].sum(2)
    right = a.sum((1,2))[:,None] - left
    pick_a, pick_b = left.argmax(0), right.argmax(0)
    dis = pick_a != pick_b
    disagreements.append(dis)
    # Select on one half and score on its complement, then swap sides.
    held = (right[pick_a,idx] + left[pick_b,idx]) * 1.25
    stats.append(dict(trial=trial, disagreement_pct=dis.mean()*100, full_best=val[trial,best],
                      crossfit_sr=held.mean(), fixed_step_sr=val[trial,f.STEP]))

with (out/'split_half.csv').open('w',newline='') as fp:
    wr=csv.DictWriter(fp,fieldnames=stats[0],lineterminator='\n')
    wr.writeheader()
    wr.writerows(stats)
different=np.sum(disagreements,axis=0)
print('Mean number of differing selections out of 18, 2.5/97.5% quantiles of splits',
      different.mean(), np.quantile(different,[.025,.975]))
for arm in ['dense','lora']:
    sub=[r for r in stats if '/'+arm+'/' in r['trial']]
    print(arm, 'full choice, held complementary halves, fixed checkpoint',
          [np.mean([r[key] for r in sub]) for key in ('full_best','crossfit_sr','fixed_step_sr')])
