"""Audit the recorded updates and export one row per selected adapter."""
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent


def read(name):
    with (root / name).open() as fp:
        return list(csv.DictReader(fp))


# A new segment begins when the training log returns to a lower update.
# Keep both segments. Only the matching checkpoint enters model selection.
checks = {}
for r in read('curves.csv') + read('followup/history.csv'):
    key = r['trial'], int(r['step'])
    if key in checks:
        assert checks[key]['sha256'] == r['sha256']
    checks[key] = r

stats = {}
seen = set()
with gzip.open(here / 'online_train.csv.gz', 'rt') as fp:
    for row in csv.DictReader(fp):
        trial, step = row['trial'], int(row['step'])
        s = stats.setdefault(trial, dict(trial=trial, rows=0, segments=1, last_logged_step=0))
        s['rows'] += 1
        if step < s['last_logged_step']:
            s['segments'] += 1
        assert s['rows'] == int(row['log_row']) and s['segments'] == int(row['segment'])
        assert all(math.isfinite(float(row[k])) for k in ('loss', 'elapsed_s', 'peak_mib', 'lr', 'grad_norm'))
        s['last_logged_step'] = step
        key = trial, step
        if key in checks and math.isclose(float(row['lr']), float(checks[key]['lr']), rel_tol=1e-6):
            seen.add(key)
assert len(stats) == 24 and seen == set(checks)
for trial, s in stats.items():
    s['last_validation_step'] = max(step for k, step in checks if k == trial)

tags = defaultdict(set)
tested = {}


def record(row, label, sr=None):
    key = row['trial'], int(row['step'])
    assert row['sha256'] == checks[key]['sha256']
    tags[key].add(label)
    if sr is not None:
        assert float(sr) == tested.setdefault(key, float(sr))


for r in read('followup/tests.csv'):
    record(r, 'final_test', r['test_sr_pct'])
for r in read('final/best_val_sr.csv'):
    record(r, 'final_test', r['test_sr_pct'])
    record(r, 'best_sr_4_epochs')
for r in read('publication/checkpoint_audit.csv'):
    key = r['sha256']
    trial, step = next(k for k in tested if checks[k]['sha256'] == key)
    assert step == int(r['step']) and float(r['test_sr_pct']) == tested[trial, step]
    tags[trial, step].add(r['selection'])
assert len(tags) == 34 and all(len(v) >= 2 for v in tags.values())

for r in read('tests.csv'):
    record(r, 'earlier_export', r['test_SR_pct'])
for trial in stats:
    rows = (r for (k, _), r in checks.items() if k == trial)
    peak = min(rows, key=lambda x: (-float(x['val_sr_pct']), int(x['step'])))
    record(peak, 'peak_val_sr_full_run')

adapters = []
for k, labels in sorted(tags.items()):
    x = checks[k]
    adapters.append(dict(trial=k[0], step=k[1], roles='|'.join(sorted(labels)),
                         train_fm=x['train_fm'], val_fm=x['val_fm'], val_sr_pct=x['val_sr_pct'],
                         test_sr_pct=tested.get(k, ''), sha256=x['sha256']))
assert len(adapters) == len({x['sha256'] for x in adapters}) == 69
assert len(tested) == 46
for name, rows in [('adapters.csv', adapters), ('training_summary.csv', list(stats.values()))]:
    with (here / name).open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
print(len(checks), 'validation checkpoints matched,', len(adapters), 'distinct adapters indexed')
