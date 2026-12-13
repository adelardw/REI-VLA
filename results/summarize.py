"""Recompute paired results from the public episode export. Python stdlib only."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

root = Path(__file__).parent
groups = defaultdict(list)
keys = ['suite', 'dataset', 'model', 'split', 'euler', 'checkpoint']
with (root / 'pairs.csv').open() as f:
    for row in csv.DictReader(f):
        groups[tuple(row[k] for k in keys)].append(row)

summary = []
for key, rows in groups.items():
    out = dict(zip(keys, key))
    n = len(rows)
    assert len({(r['task'], r['start']) for r in rows}) == n
    out['n'] = n
    for method in ('rei', 'ae'):
        hits = sum(int(r[method + '_success']) for r in rows)
        times = [float(t) for r in rows for t in r[method + '_chunk_ms'].split()]
        out[method + '_wins'] = hits
        out[method + '_pct'] = round(100 * hits / n, 2)
        out[method + '_ms'] = round(median(times), 1)
        out[method + '_chunks'] = len(times)
        for field in ('length', 'first_lift'):
            col = method + '_' + field
            vals = [int(r[col]) for r in rows if r[col] != '']
            out[col] = ''
            if vals:
                assert len(vals) == n
                out[col] = round(sum(vals) / n, 4) if field == 'length' else sum(vals)
    out['delta_pp'] = round(100 * (out['rei_wins'] - out['ae_wins']) / n, 2)
    for name, pair in [('both', '11'), ('rei_only', '10'), ('ae_only', '01'), ('neither', '00')]:
        out[name] = sum(r['rei_success'] + r['ae_success'] == pair for r in rows)
    assert sum(out[k] for k in ('both', 'rei_only', 'ae_only', 'neither')) == n
    summary.append(out)

with (root / 'summary.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=summary[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(summary)
print(sum(r['n'] for r in summary), 'paired comparisons in', len(groups), 'groups')
