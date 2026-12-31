import hashlib
import json
import sys

import numpy as np
import torch
from PIL import Image

from epochs.protocol import ROOT
from epochs.starts import initial_states, make_env
from inference import chunk
from policy import reset_env, state_from_obs
from study import encode, paused, suites


def write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def save(path, obj):
    tmp = path.with_suffix('.next')
    torch.save(obj, tmp)
    tmp.replace(path)


@torch.inference_mode()
def rollout(policy, proc, data, c, folder, step, checkpoint_sha256, final=False, euler=1):
    from libero.libero import benchmark

    nstarts = 50 if final else 2
    split = 'test' if final else f'validation-{step}'
    if euler != 1:
        split += f'-euler{euler}'
    episodes = folder / 'episodes' / split
    episodes.mkdir(parents=True, exist_ok=True)
    results = {}
    rows = []
    for d, domain in enumerate(suites):
        stats = data[domain]
        suite = benchmark.get_benchmark_dict()[domain.replace('-', '_')]()
        assert suite.n_tasks == 10
        for t in range(10):
            if paused():
                sys.exit(75)
            task = suite.get_task(t)
            starts = (
                initial_states(suite, t)
                if final
                else np.load(ROOT / 'starts' / f'{domain}-{t}.npy', allow_pickle=False)
            )
            env = None
            try:
                for i in range(nstarts):
                    if paused():
                        sys.exit(75)
                    seed = 710000 + t * 50 + i if final else 920000 + d * 1000 + t * 50 + i
                    start_sha = hashlib.sha256(
                        np.asarray(starts[i], dtype='<f8').tobytes()
                    ).hexdigest()
                    identity = {
                        'domain': domain,
                        'task': t,
                        'init': i,
                        'seed': seed,
                        'step': step,
                        'euler': euler,
                        'start_sha256': start_sha,
                        'checkpoint_sha256': checkpoint_sha256,
                    }
                    outcome = episodes / f'{domain}-{t}-{i}.json'
                    if outcome.exists():
                        row = json.loads(outcome.read_text())
                        if (
                            any(row[k] != value for k, value in identity.items())
                            or type(row['success']) is not bool
                        ):
                            raise ValueError(f'Incompatible evaluation record {outcome}')
                        results[domain, t, i] = row['success']
                        rows.append(row)
                        continue
                    if env is None:
                        env = make_env(suite, t)
                    torch.manual_seed(seed)
                    obs = reset_env(env, np.asarray(starts[i]), 7)
                    count = 0
                    ok = stop = False
                    while count < suites[domain] and not stop and not ok:
                        rgb = obs['agentview_image'][::-1, ::-1].copy()
                        s = (state_from_obs(obs) - stats['state_mean']) / stats['state_std']
                        s = torch.tensor(
                            np.pad(s, (0, c['state_dim'] - len(s))),
                            device='cuda',
                            dtype=torch.float32,
                        )[None]
                        prompt = (
                            f'[{domain}] {task.language}'
                            if c['dataset'] == 'mixed'
                            else task.language
                        )
                        x = encode(policy, proc, [Image.fromarray(rgb)], [prompt])
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            a = chunk(policy, s, x, steps=euler)[0].float().cpu().numpy()
                        a = a * stats['action_std'] + stats['action_mean']
                        assert np.isfinite(a).all() and a.shape == (8, 7)
                        a[:, -1] = np.where(a[:, -1] >= 0.5, -1.0, 1.0)
                        for act in a[: min(6, suites[domain] - count)].clip(-1, 1):
                            obs, _, stop, _ = env.step(act)
                            count += 1
                            ok = bool(env.check_success())
                            if ok or stop:
                                break
                    results[domain, t, i] = ok
                    row = dict(identity, success=ok, steps=count)
                    write(outcome, row)
                    rows.append(row)
            finally:
                if env is not None:
                    env.close()
    assert set(results) == {(d, t, i) for d in suites for t in range(10) for i in range(nstarts)}
    target = folder / (split + '.jsonl')
    tmp = target.with_suffix('.jsonl.tmp')
    with tmp.open('w') as stream:
        for row in rows:
            print(json.dumps(row), file=stream)
    tmp.replace(target)
    return {d: sum(v for k, v in results.items() if k[0] == d) for d in suites}
