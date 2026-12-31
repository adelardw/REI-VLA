import fcntl
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from examples.schedule import learning_rate

from checkpoints import archive_path, select_checkpoints, snapshot_hash, verified_load
from convergence import progress
from epochs.worker import rollout, save, write
from full.batches import TrainingBatches, slice_inputs
from full.data import training_data
from full.loss import flow_loss, probe, record
from full.monitor import check_actions
from phase_loss import measure
from study import model, paused, suites, trials


def set_lr(opt, c, step):
    lr = learning_rate(
        min(step, c['steps']), c['steps'], c['warmup_steps'], c['peak_lr'], c['final_lr']
    )
    for group in opt.param_groups:
        group['lr'] = lr
    return lr


def backward_batch(policy, method, inputs, arrays, microbatch, device):
    count = len(arrays[0])
    total = torch.zeros((), device=device)
    for start in range(0, count, microbatch):
        stop = min(start + microbatch, count)
        subset = slice_inputs(inputs, start, stop)
        batch = {name: value.to(device, non_blocking=True) for name, value in subset.items()}
        values = [value[start:stop].to(device, non_blocking=True) for value in arrays]
        loss = flow_loss(policy, batch, *values, method).mean() * ((stop - start) / count)
        loss.backward()
        total += loss.detach()
    return total.item()


def accumulate(policy, method, inputs, arrays, opt, microbatch, device='cuda'):
    # Retry the same CPU examples and time/noise draws. AdamW runs once after success.
    while True:
        opt.zero_grad(set_to_none=True)
        try:
            return backward_batch(policy, method, inputs, arrays, microbatch, device), microbatch
        except torch.cuda.OutOfMemoryError:
            if microbatch == 1:
                raise
        # Release the failed forward/backward frame before clearing the allocator.
        opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        microbatch = max(1, microbatch // 2)
        print(
            'CUDA OOM, retrying same batch of',
            len(arrays[0]),
            'with microbatch',
            microbatch,
            flush=True,
        )


def review_validation(folder, history, last_step, recorded):
    step = history[-1]['step']
    trend = progress(folder, history)
    write(folder / f'convergence-{step}.json', trend)
    # Seed 401 was interrupted or reviewed on a different schedule. Replay its
    # actual validation horizon, never using test scores to determine a stop.
    stop = step == last_step or (not recorded and trend['status'] in ('overfitting', 'plateau'))
    if stop:
        write(folder / 'training-complete.json', dict(step=step, **trend))
    return stop


def train(key):
    c = trials[key]
    checks = c['checks']
    recorded = c['seed'] == 401
    if recorded:
        final = json.loads(Path('recorded_401.json').read_text())[key]
        checks = checks[: checks.index(final) + 1]
    folder = Path('full/runs') / key
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(key, c, checks, recorded, folder)


def run(key, c, checks, recorded, folder):
    if (folder / 'done.json').exists():
        return
    from inputs import validate_official

    validate_official()
    if 'REI_GPU_FRACTION' in os.environ:
        torch.cuda.set_per_process_memory_fraction(float(os.environ['REI_GPU_FRACTION']))
    data = {s: training_data(s) for s in suites}
    from inputs import validate_inputs

    inputs_sha = validate_inputs(c, data)
    size = sum(len(a['ix']) for a in data.values())
    assert size == 229637 and c['batch'] == 8 and c['steps'] == c['review_steps'][0]
    policy, proc = model(c)
    from vla_rei0 import LoRAE

    drops = []
    if c.get('lora_dropout'):
        drops = [m.dropout for m in policy.decoder.modules() if isinstance(m, LoRAE)]
        assert len(drops) == 6 * len(policy.decoder.layers)
    for drop in drops:
        drop.p = c.get('lora_dropout', 0.0)
    params = {k: p for k, p in policy.named_parameters() if p.requires_grad}
    assert sum(p.numel() for p in params.values()) == c['budget']
    settings = c['optimizer']
    assert all(v.dtype == torch.float32 for v in params.values())
    opt = torch.optim.AdamW(
        params.values(),
        lr=0.0,
        betas=tuple(settings['betas']),
        eps=settings['eps'],
        weight_decay=settings['weight_decay'],
    )
    last = folder / 'last.pt'
    microbatch = int(os.environ.get('REI_MICROBATCH', c['batch']))
    if not 1 <= microbatch <= c['batch']:
        raise ValueError(f'REI_MICROBATCH must be between 1 and {c["batch"]}')
    step = 0
    history = []
    running = [0.0, 0]
    if last.exists():
        ck = torch.load(last, map_location='cpu', weights_only=True)
        if (
            ck['config'] != c
            or ck['inputs_sha256'] != inputs_sha
            or set(ck['weights']) != set(params)
        ):
            raise ValueError('Checkpoint configuration or trainable tensors differ')
        policy.load_state_dict(ck['weights'], strict=False)
        opt.load_state_dict(ck['optimizer'])
        step, history, running = ck['step'], ck['history'], ck['running']
        microbatch = min(microbatch, ck.get('microbatch', microbatch))
        del ck

    def snapshot():
        return {
            'config': c,
            'step': step,
            'inputs_sha256': inputs_sha,
            'weights': {k: p.detach().cpu() for k, p in params.items()},
        }

    def checkpoint():
        save(
            last,
            dict(
                snapshot(),
                history=history,
                optimizer=opt.state_dict(),
                running=running,
                microbatch=microbatch,
            ),
        )

    if [r['step'] for r in history] != c['checks'][: len(history)]:
        raise ValueError('Inconsistent validation history')
    previous = history[-1]['step'] if history else 0
    upcoming = checks[len(history)] if len(history) < len(checks) else checks[-1]
    if not previous <= step <= upcoming:
        raise ValueError('Checkpoint step outside current validation interval')
    print(
        key,
        'start',
        step,
        'trainable',
        c['budget'],
        'samples/epoch',
        size,
        'checks',
        checks,
        flush=True,
    )
    clock = time.monotonic()
    batches = TrainingBatches(data, c, policy, proc)
    print(
        'execution: global batch',
        c['batch'],
        'microbatch',
        microbatch,
        'one CPU batch prefetched',
        flush=True,
    )
    diagnostics = (0, 1, 100, 1000, 4096, c['warmup_steps'], *checks)

    def diagnose():
        for validation in (False, True):
            check_actions(policy, proc, c, folder, step, opt.param_groups[0]['lr'], validation)
        if step == c['warmup_steps']:
            path = archive_path(folder, step)
            if not path.exists():
                save(path, snapshot())

    if step in diagnostics:
        diagnose()
    # A restart during final testing must resume the same selected weights and stop point.
    decision = folder / 'training-complete.json'
    if not decision.exists() and history and step == history[-1]['step']:
        review_validation(folder, history, checks[-1], recorded)
    for end in [] if decision.exists() else checks[len(history) :]:
        assert step <= end
        for cpu_inputs, cpu_arrays in batches.interval(step, end):
            if paused():
                checkpoint()
                sys.exit(75)
            if drops:
                torch.cuda.manual_seed(c['seed'] * 1000000 + step)
                for drop in drops:
                    drop.train()
            total, microbatch = accumulate(
                policy, c['method'], cpu_inputs, cpu_arrays, opt, microbatch
            )
            if drops:
                if step == 0:
                    assert all(drop.training for drop in drops)
                    print('LoRA dropout active', len(drops), drops[0].p, flush=True)
                for drop in drops:
                    drop.eval()
            if not np.isfinite(total):
                raise FloatingPointError(f'Non-finite training loss at {step + 1}')
            if step == 0:
                assert all(p.grad is not None for p in params.values())
            grad_norm = torch.nn.utils.clip_grad_norm_(
                list(params.values()), settings['clip_norm'], error_if_nonfinite=True
            )
            lr = set_lr(opt, c, step + 1)
            opt.step()
            step += 1
            running[0] += total * 8
            running[1] += 8
            if step % 25 == 0 or step in (1, c['warmup_steps'], end):
                print(
                    'step',
                    step,
                    'loss',
                    total,
                    'elapsed',
                    round(time.monotonic() - clock, 2),
                    'peak MiB',
                    torch.cuda.max_memory_reserved() // 2**20,
                    'lr',
                    lr,
                    'grad_norm',
                    float(grad_norm),
                    flush=True,
                )
            if step % 1024 == 0 or step in diagnostics:
                checkpoint()
            if step in diagnostics:
                diagnose()
        opt.zero_grad(set_to_none=True)
        current = snapshot()
        epoch_file = archive_path(folder, step)
        digest = snapshot_hash(epoch_file, current)
        historical = probe(policy, proc, c)
        metrics = measure(policy, proc, folder, step)
        metrics['historical_train_fm'] = historical['train_fm']
        metrics['historical_val_fm'] = historical['val_fm']
        metrics['lr'] = opt.param_groups[0]['lr']
        metrics.update(online_train_fm=running[0] / running[1], online_examples=running[1])
        with torch.random.fork_rng(devices=[0]):
            counts = rollout(policy, proc, data, c, folder, step, digest)
        result = {'step': step, 'score': sum(counts.values()) / 80, 'counts': counts}
        record(folder, step, result, metrics)
        select_checkpoints(folder)
        history.append(result)
        running = [0.0, 0]
        write(folder / 'history.json', history)
        checkpoint()
        if review_validation(folder, history, checks[-1], recorded):
            break
    trend = json.loads(decision.read_text())
    assert trend['step'] == step
    assert history and history[-1]['step'] == trend.get('last_validation', step)
    assert [r['step'] for r in history] == checks[: len(history)]
    selection = select_checkpoints(folder)
    selected = selection['best_loss']
    weights = verified_load(folder / 'best_loss.pt', selected, c, params, inputs_sha)
    policy.load_state_dict(weights, strict=False)
    ten = rollout(policy, proc, data, c, folder, selected['step'], selected['sha256'], euler=10)
    counts = rollout(
        policy, proc, data, c, folder, selected['step'], selected['sha256'], final=True
    )
    write(
        folder / 'done.json',
        dict(
            step=step,
            criterion='min_val_fm',
            history=history,
            convergence=trend['status'],
            val_euler10={'counts': ten, 'episodes': 80},
            test={'counts': counts, 'episodes': 2000, 'sr': sum(counts.values()) / 2000},
            **selection,
        ),
    )


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train or resume exactly one Joint LIBERO run.')
    parser.add_argument('key', choices=sorted(trials))
    train(parser.parse_args().key)
