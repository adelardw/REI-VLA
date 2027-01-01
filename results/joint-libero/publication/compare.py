"""Run from the root of REI-VLA (Python 3.11+, NumPy). The additional analysis is retrospective."""
import csv
import gzip
import json
import sys
from pathlib import Path
import numpy as np

repo = Path.cwd()
sys.path[:0] = [str(repo / 'reproduction'), str(repo)]
import followup as f
with gzip.open(f.OUTPUT / 'measurements.json.gz', 'rt') as fp:
    curves, tests = f.collect(json.load(fp))
assert len(curves)==18
dest = Path(__file__).resolve().parent
def table(filename, rows):
    with (dest/filename).open('w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def best(c, steps):
    return min(steps, key=lambda s: (float(c[s]['val_fm']), s))
def paired_score(k, s):
    if (k,s) not in tests:
        return None
    t = tests[k,s]
    assert set(t)==set(f.REF['test'])
    return np.array([sum(t[suite,j,i] for i in range(50))*2
                     for suite in f.SUITES for j in range(10)],dtype=float)

rows=[]
m={}
for bb,title in f.BACKBONES.items():
    for seed in f.SEEDS:
        for arm in ['dense','lora']:
            key=f.INDEX[bb,seed,arm]
            c=curves[key]
            prefix=sorted(s for s in c if s<=114819)
            assert len(prefix)==8 and prefix[-1]==114819
            for rule,s in [('fixed',114819),('capped_min',best(c,prefix)),('full_min',best(c,c))]:
                ev=paired_score(key,s)
                m[bb,seed,rule,arm]=ev
                rows.append(dict(backbone=title,seed=seed,arm=arm,selection=rule,
                    step=s,train_fm=c[s]['train_fm'],val_fm=c[s]['val_fm'],
                    test_sr_pct='' if ev is None else float(ev.mean()),sha256=c[s]['sha256']))
table('checkpoint_audit.csv',rows)
rules=['fixed','capped_min','full_min']
complete=[(bb,s) for bb in f.BACKBONES for s in f.SEEDS
          if all(m[bb,s,rule,arm] is not None for rule in rules for arm in ['dense','lora'])]
assert len(complete) == 9
rng=np.random.default_rng(8149)
idx = rng.integers(10, size=(50000,4,10)) + 10*np.arange(4)[None,:,None]
idx = idx.reshape(-1,40)
report=[]
for name,group in [('all',complete), ('without_401',[p for p in complete if p[1]!=401])]+[
    (title, [p for p in complete if p[0]==bb]) for bb,title in f.BACKBONES.items()]:
    if not group:continue
    for rule in rules:
        mat=np.array([[m[bb,s,rule,arm] for arm in ['dense','lora']] for bb,s in group])
        gap=mat[:,1]-mat[:,0]
        lo,hi=np.quantile(gap.mean(axis=0)[idx].mean(axis=1),[.025,.975])
        row=dict(subset=name,rule=rule,pairs=len(group),dense_pct=mat[:,0].mean(),
                 rei_pct=mat[:,1].mean(),delta_pp=gap.mean(),task_low_pp=lo,task_high_pp=hi,
                 pairs_rei_wins=int((gap.mean(axis=1)>0).sum()),
                 tasks_rei_wins=int((gap.sum(axis=0)>0).sum()))
        report.append(row)
        print(name,rule,*[round(float(x),3) for x in list(row.values())[2:]])
table('selection_sensitivity.csv',report)

# The difference of gaps uses one joint draw for all selections within a task.
paired=[]
for bb,s in complete:
    item=dict(backbone=f.BACKBONES[bb],seed=s)
    for rule in rules:
        d0,r0=(m[bb,s,rule,arm].mean() for arm in ['dense','lora'])
        item[rule+'_dense']=d0
        item[rule+'_rei']=r0
        item[rule+'_delta']=r0-d0
    item['change_in_gap']=item['fixed_delta']-item['full_min_delta']
    paired.append(item)
table('pairs_by_rule.csv',paired)
shifts=[]
for label,chosen in [('all',complete),('without_401',[p for p in complete if p[1]!=401])]:
    def diffs(rule):
        return np.array([m[b,s,rule,'lora']-m[b,s,rule,'dense'] for b,s in chosen])
    before,after=diffs('full_min'),diffs('fixed')
    diff=after-before
    lo,hi=np.quantile(diff.mean(axis=0)[idx].mean(axis=1),[.025,.975])
    shifts.append(dict(subset=label,change_pp=diff.mean(),task_low_pp=lo,task_high_pp=hi,
      pairs=len(chosen),positive=int((diff.mean(axis=1)>0).sum()),
      sign_changed=int((before.mean(axis=1)*after.mean(axis=1)<0).sum())))
print(shifts)
table('change_in_gap.csv',shifts)
