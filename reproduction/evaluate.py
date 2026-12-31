"""Re-evaluate a selected training snapshot without modifying its run directory."""

import argparse
import csv
import fcntl
import json
from pathlib import Path

from checkpoints import archive_path, verified_load
from epochs.worker import rollout, write
from full.data import training_data
from inputs import validate_inputs, validate_official
from phase_loss import measure
from selection import select
from study import model, suites, trials


def checkpoint(args):
    folder = Path('full/runs') / args.key
    if args.published:
        # External files are accepted only if the hash is in the public results.
        tables = Path('../results/joint-libero')
        names = ('curves.csv',) if args.step else ('tests.csv',)
        additional = 'followup/history.csv' if args.step else 'followup/tests.csv'
        if (tables / additional).exists():
            names += (additional,)
        matches = set()
        for name in names:
            with (tables / name).open() as stream:
                for row in csv.DictReader(stream):
                    if row['trial'] != args.key:
                        continue
                    step = int(row['step'])
                    if args.step is not None and step != args.step:
                        continue
                    if args.step is None and row['selection'] != args.selection:
                        continue
                    matches.add((step, row['sha256']))
        if len(matches) != 1:
            raise ValueError('Expected one recorded digest for this trial and selection')
        step, digest = matches.pop()
        return args.published, {'step': step, 'sha256': digest}
    metrics = json.loads((folder / 'metrics.json').read_text())
    step = args.step or select(metrics.values(), args.selection)['step']
    if str(step) not in metrics:
        raise ValueError('Requested step has no recorded validation')
    path = archive_path(folder, step)
    if args.selection == 'min' and not args.step:
        path = folder / 'best_loss.pt'
    rows = (folder / f'validation-{step}.jsonl').read_text().splitlines()
    if len(rows) != 80:
        raise ValueError('Incomplete training validation')
    (digest,) = {json.loads(r)['checkpoint_sha256'] for r in rows}
    return path, {'step': step, 'sha256': digest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('key', choices=sorted(trials))
    parser.add_argument(
        '--split', choices=['validation', 'test', 'loss', 'text', 'timing'], default='validation'
    )
    parser.add_argument('--mode', choices=['unmerged', 'merged', 'reverse'], default='unmerged')
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument('--selection', choices=['min', 'later'], default='min')
    choices.add_argument('--step', type=int)
    parser.add_argument('--published', type=Path, help='Local original snapshot listed by digest')
    parser.add_argument(
        '--repeat', type=int, default=1, help='Use a new number to repeat a completed replay'
    )
    args = parser.parse_args()
    c = trials[args.key]
    if args.mode != 'unmerged' and c['method'] != 'ReiVLA':
        parser.error('Merging here is supported only for ReiVLA')
    if args.split in ('text', 'timing') and (c['method'] != 'ReiVLA' or args.mode != 'unmerged'):
        parser.error('This comparison loads ReiVLA once and builds the reverse model internally')
    if args.step is not None and args.step <= 0:
        parser.error('Supply a positive validation step')
    if args.repeat < 1:
        parser.error('The repeat number must be positive')
    path, selected = checkpoint(args)
    step, digest = selected['step'], selected['sha256']
    validate_official()
    data = {s: training_data(s) for s in suites}
    fingerprint = validate_inputs(c, data)
    policy, proc = model(c)
    params = {name: p for name, p in policy.named_parameters() if p.requires_grad}
    weights = verified_load(path, selected, c, params, fingerprint)
    policy.load_state_dict(weights, strict=False)
    del weights, params
    folder = Path('evaluation') / args.key / f'{step}-{digest}' / args.mode / str(args.repeat)
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode != 'unmerged':
            policy = policy.merged_for_inference(reverse_lora=args.mode == 'reverse')
        if args.split == 'loss':
            metrics = measure(policy, proc, folder, step)
        elif args.split == 'timing':
            from timing import benchmark

            metrics = benchmark(policy, proc)
        elif args.split == 'text':
            from language import compare

            metrics = compare(policy, proc, folder)
        else:
            final = args.split == 'test'
            counts = rollout(policy, proc, data, c, folder, step, digest, final=final)
            n = 2000 if final else 80
            metrics = {'episodes': n, 'counts': counts, 'sr': sum(counts.values()) / n}
        report = dict(
            trial=args.key,
            mode=args.mode,
            split=args.split,
            inputs_sha256=fingerprint,
            **selected,
            **metrics,
        )
        write(folder / (args.split + '.json'), report)
        print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
