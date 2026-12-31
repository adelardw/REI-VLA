from pathlib import Path

import numpy as np
import torch

from policy import reset_env
from study import suites


def initial_states(suite, t):
    # LIBERO stores NumPy arrays inside the simulator reset files.
    from numpy.core.multiarray import _reconstruct

    allowed = [
        (_reconstruct, 'numpy.core.multiarray._reconstruct'),
        np.ndarray,
        np.dtype,
        type(np.dtype('float64')),
        type(np.dtype('float32')),
    ]
    with torch.serialization.safe_globals(allowed):
        starts = suite.get_task_init_states(t)
    assert len(starts) >= 50 and np.isfinite(np.asarray(starts[:50])).all()
    return starts


def make_env(suite, t):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task = suite.get_task(t)
    bddl = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
    return OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)


if __name__ == '__main__':
    from libero.libero import benchmark

    folder = Path('epochs/starts')
    folder.mkdir(exist_ok=True)
    for d, domain in enumerate(suites):
        suite = benchmark.get_benchmark_dict()[domain.replace('-', '_')]()
        for t in range(10):
            path = folder / f'{domain}-{t}.npy'
            if path.exists():
                continue
            official = np.asarray(initial_states(suite, t), dtype=np.float64)
            env = make_env(suite, t)
            starts = []
            try:
                nq = env.env.sim.model.nq
                for j in range(50):
                    env.seed(880001 + d * 10000 + t * 100 + j)
                    env.reset()
                    x = env.get_sim_state().copy()
                    assert x.shape == official.shape[1:] and np.isfinite(x).all()
                    # Compare object poses, excluding time and the first nine robot joints.
                    refs = np.vstack([official, *starts])
                    if np.any(np.max(abs(refs[:, 10 : nq + 1] - x[10 : nq + 1]), axis=1) < 1e-4):
                        continue
                    reset_env(env, x, 7)
                    starts.append(x)
                    if len(starts) == 2:
                        break
                assert len(starts) == 2, (domain, t, nq)
                with path.with_suffix('.tmp').open('wb') as f:
                    np.save(f, starts)
                path.with_suffix('.tmp').replace(path)
                print(domain, t, len(starts), flush=True)
            finally:
                env.close()
    Path('epochs/starts.ready').touch()
