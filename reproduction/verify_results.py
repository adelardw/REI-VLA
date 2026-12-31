"""Recompute the published Joint LIBERO comparison using Python alone."""

import csv
import gzip
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from examples.schedule import learning_rate

from selection import select

if not __debug__:
    raise SystemExit('Run without -O so validation checks are enabled')
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parent / 'results'
TABLES = RESULTS / 'joint-libero'
SUITES = ('libero-spatial', 'libero-object', 'libero-goal', 'libero-10')


def read(file):
    reader = gzip.open if file.suffix == '.gz' else open
    with reader(file, 'rt', newline='') as stream:
        return list(csv.DictReader(stream))


def close(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-10), (a, b)


def start(row):
    return row['domain'], int(row['task']), int(row['init'])


def verify_validation(curves):
    split = json.loads((ROOT / 'fixtures/split.json').read_text())
    train = {s: set(v['train_ids']) for s, v in split.items()}
    val = {s: set(v['validation_ids']) for s, v in split.items()}
    assert all(not train[s] & val[s] for s in SUITES)
    expected = {(s, ep) for s in SUITES for ep in val[s]}
    assert len(expected) == 200
    pairs, outcomes = defaultdict(dict), defaultdict(dict)
    for row in read(TABLES / 'loss-pairs.csv.gz'):
        group = pairs[row['trial'], row['step']]
        suite, ep = row['suite'], int(row['val_episode'])
        assert (suite, ep) not in group and int(row['train_episode']) in train[suite]
        group[suite, ep] = row
    starts = read(TABLES / 'validation-starts.csv')
    refs = {start(row) for row in starts}
    assert len(refs) == len(starts) == 80
    for row in starts:
        s, t, i = start(row)
        assert int(row['seed']) == 920000 + 1000 * SUITES.index(s) + 50 * t + i
    for row in read(TABLES / 'validation-episodes.csv.gz'):
        group = outcomes[row['trial'], row['step']]
        assert start(row) not in group and row['success'] in ('0', '1')
        group[start(row)] = int(row['success'])
    assert pairs.keys() == outcomes.keys() == {(k, r['step']) for k, v in curves.items() for r in v}
    reference = None
    for key, checks in curves.items():
        for row in checks:
            p = pairs[key, row['step']]
            assert set(p) == expected
            ids = {k: (r['task'], r['train_episode']) for k, r in p.items()}
            if reference is None:
                reference = ids
            assert ids == reference
            for field in ('train_fm', 'val_fm'):
                close(row[field], math.fsum(float(r[field]) for r in p.values()) / 200)
            v = outcomes[key, row['step']]
            assert set(v) == refs
            for suite in SUITES:
                close(row[suite], sum(x for (s, _, _), x in v.items() if s == suite) * 5)
    print(
        f'Verified {len(pairs) * 200:,} paired loss rows and {len(outcomes) * 80:,} validation rollouts'
    )


def verify():
    trials = json.loads((ROOT / 'trials.json').read_text())
    ends = json.loads((ROOT / 'recorded_401.json').read_text())
    curves = defaultdict(list)
    for row in read(TABLES / 'curves.csv'):
        key = row['trial']
        c = trials[key]
        step = int(row['step'])
        assert int(row['examples']) == c['batch'] * step
        lr = learning_rate(
            min(step, c['steps']), c['steps'], c['warmup_steps'], c['peak_lr'], c['final_lr']
        )
        close(row['lr'], lr)
        close(row['val_sr_pct'], sum(float(row[s]) for s in SUITES) / 4)
        assert all(math.isfinite(float(row[k])) for k in ('online_train_fm', 'train_fm', 'val_fm'))
        curves[key].append(row)
    for key, rows in curves.items():
        steps = [int(r['step']) for r in rows]
        assert steps == trials[key]['checks'][: len(rows)], key
        if key in ends:
            assert steps[-1] == ends[key]
    verify_validation(curves)
    tests = read(TABLES / 'tests.csv')
    assert len(tests) == 27 and len(curves) == 21 and len(trials) == 24
    lookup = {
        (r['backbone'], r['model'], r['step']): r['trial'] for r in tests if r['seed'] == '401'
    }
    starts = read(TABLES / 'test-starts.csv')
    common = {start(r): r for r in starts}
    assert len(starts) == len(common) == 2000
    assert set(common) == {(s, t, i) for s in SUITES for t in range(10) for i in range(50)}
    for (_, task, i), row in common.items():
        assert int(row['seed']) == 710000 + 50 * task + i
        assert re.fullmatch('[a-f0-9]{64}', row['start_sha256'])
    episodes = defaultdict(dict)
    for path in (RESULTS / 'libero-401/episodes.csv', TABLES / 'repeat-episodes.csv'):
        for row in read(path):
            if 'trial' in row:
                key = row['trial']
            else:
                key = lookup[row['backbone'], row['model'], row['step']]
                assert row['seed'] == common[start(row)]['seed']
            group = episodes[key, row['step']]
            assert start(row) not in group and int(row['steps']) > 0
            group[start(row)] = {'True': 1, 'False': 0, '1': 1, '0': 0}[row['success']]
    assert len(episodes) == len(tests)
    assert set(episodes) == {(r['trial'], r['step']) for r in tests}
    pairs = defaultdict(dict)
    for row in tests:
        key = row['trial']
        c = trials[key]
        assert row['seed'] == str(c['seed']) and int(row['params']) == c['budget']
        assert c['backbone'].startswith(row['backbone'])
        assert re.fullmatch('[a-f0-9]{64}', row['sha256'])
        close(row['lr'], c['peak_lr'])
        close(row['warmup'], c['warmup_steps'])
        close(row['dropout'], c.get('lora_dropout', 0))
        selected = select(curves[key], row['selection'])
        assert row['step'] == selected['step'], (key, row['step'], selected['step'])
        assert row['sha256'] == selected['sha256']
        close(row['val_FM'], selected['val_fm'])
        close(row['train_FM'], selected['train_fm'])
        close(row['val_SR_training_pct'], selected['val_sr_pct'])
        outcomes = episodes[key, row['step']]
        assert set(outcomes) == set(common) and len(outcomes) == int(row['n'])
        assert sum(outcomes.values()) == int(row['correct'])
        close(row['test_SR_pct'], sum(outcomes.values()) / 20)
        for suite in SUITES:
            close(row[suite], sum(v for (s, _, _), v in outcomes.items() if s == suite) / 5)
        if row['selection'] == 'min' and row['model'] in ('Dense AE', 'ReiVLA + FFN'):
            pairs[row['backbone'], row['seed']][row['model']] = outcomes
    for row in read(TABLES / 'merge-validation.csv'):
        (selected,) = (r for r in curves[row['trial']] if r['step'] == row['step'])
        assert row['sha256'] == selected['sha256']
        close(selected['val_sr_pct'], 100 * int(row['original_success']) / int(row['n']))
        close(
            row['original_minus_merged_pp'],
            100 * (int(row['original_success']) - int(row['merged_success'])) / int(row['n']),
        )
        if row['selection'] == 'min':
            assert any(r['trial'] == row['trial'] and r['sha256'] == row['sha256'] for r in tests)
    print(
        f'Verified {sum(map(len, curves.values()))} validation points, {len(tests)} tests,'
        f' {sum(map(len, episodes.values())):,} episodes'
    )
    print('| Backbone | Seed | Dense AE | ReiVLA + FFN | Delta (pp) | Rei wins | Dense wins |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for (model, seed), pair in sorted(pairs.items()):
        dense = pair['Dense AE']
        ds = sum(dense.values()) / 20
        if len(pair) < 2:
            print(f'| {model} | {seed} | {ds:.2f}% | — | — | — | — |')
            continue
        rei = pair['ReiVLA + FFN']
        rs = sum(rei.values()) / 20
        rw = sum(rei[s] > dense[s] for s in common)
        dw = sum(rei[s] < dense[s] for s in common)
        print(f'| {model} | {seed} | {ds:.2f}% | {rs:.2f}% | {rs - ds:+.2f} | {rw} | {dw} |')
    texts = read(RESULTS / 'inference/reverse-lora.csv')
    assert len(texts) == 20
    print(
        'Qwen3-VL text agreement out of 20',
        {k: sum(r[k] == 'True' for r in texts) for k in ('exact', 'first')},
    )

    action = json.loads((RESULTS / 'inference/action-text.json').read_text())
    assert len(action) == 10
    print(
        'Qwen action LoRA vs merged, same decoded string',
        sum(r['lora'] == r['merged'] for r in action),
        'of 10',
    )
    for key in ('base', 'lora', 'merged'):
        print('EOS', key, sum(r[key + '_end'] for r in action), 'of 10')
    grounding = read(RESULTS / 'grounding.csv')
    for model in ('smolvlm2', 'qwen3-vl', 'paligemma'):
        for mode in ('off', 'prefill', 'on'):
            values = [
                int(r['correct'])
                for r in grounding
                if r['test'] in ('frame_choice', 'crop_choice')
                and r['mode'] == mode
                and r['model'] == model
            ]
            assert len(values) == 12
            print('Historical noun choice', model, mode, sum(values), 'of 12')


if __name__ == '__main__':
    verify()
