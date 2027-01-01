"""Generate and validate fresh, paired LIBERO-Object resets before scoring any policy."""

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

DOMAIN = "libero-object"
MODES = ("control", "target_shift", "distractor_shift", "change_goal")
DISTANCE = 0.05
N = 10


def digest(state):
    return hashlib.sha256(np.asarray(state, dtype="<f8").tobytes()).hexdigest()


def positions(env):
    return {
        name: 1 + env.sim.model.get_joint_qpos_addr(obj.joints[0])[0]
        for name, obj in env.env.objects_dict.items()
    }


def adjacent(mode, row):
    x = np.asarray(row["state"], dtype=np.float64).copy()
    if mode in ("target_shift", "distractor_shift"):
        offset, dx, dy = row[mode]
        assert abs(np.hypot(dx, dy) - DISTANCE) < 1e-10
        x[offset : offset + 2] += [dx, dy]
    return x


def target_name(text):
    before, after = "pick up the ", " and place it in the basket"
    assert text.startswith(before) and text.endswith(after)
    return text[len(before) : -len(after)].replace(" ", "_") + "_1"


def set_goal(env, name):
    (goal,) = env.env.parsed_problem["goal_state"]
    assert goal[0].lower() == "in" and goal[2] == "basket_1_contain_region"
    assert name in env.env.objects_dict
    env.env.parsed_problem["goal_state"] = [[goal[0], name, goal[2]]]


def shift(x, indexes, key, rng):
    i = indexes[key]
    p = x[i : i + 2]
    choices = ((1, 0), (-1, 0), (0, 1), (0, -1))
    for j in rng.permutation(4):
        delta = np.asarray(choices[j]) * DISTANCE
        q = p + delta
        if not (-0.26 <= q[0] <= 0.24 and -0.29 <= q[1] <= 0.10):
            continue
        if all(
            np.linalg.norm(q - x[k : k + 2]) >= 0.112
            for k in indexes.values()
            if k != i
        ):
            return [int(i), *delta.tolist()]
    return None


def fresh(x, refs, nq):
    # Compare object poses separately from time, robot joints and velocities.
    return (
        np.min(np.max(abs(np.asarray(refs)[:, 10 : 1 + nq] - x[10 : 1 + nq]), axis=1))
        >= 1e-4
    )


def stable(env, x, indexes):
    from policy import reset_env

    reset_env(env, x, 7)
    y = env.get_sim_state()
    obj = env.env.objects_dict
    names = list(obj)
    for n, a in enumerate(names):
        i = indexes[a]
        if np.linalg.norm(y[i : i + 2] - x[i : i + 2]) > 0.012:
            return False
        for b in names[:n]:
            if env.env.check_contact(obj[a].contact_geoms, obj[b].contact_geoms):
                return False
    return True


def generate(path):
    from epochs.starts import initial_states, make_env
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()["libero_object"]()
    prompts = {
        target_name(suite.get_task(t).language): suite.get_task(t).language
        for t in range(10)
    }
    assert len(prompts) == 10
    rows = []
    for t in range(10):
        target = target_name(suite.get_task(t).language)
        val = np.load(f"epochs/starts/{DOMAIN}-{t}.npy", allow_pickle=False)
        refs = list(np.vstack((initial_states(suite, t), val)))
        env = make_env(suite, t)
        try:
            assert env.env.parsed_problem["goal_state"][0][1] == target
            indexes = positions(env)
            other = sorted(set(indexes) - {target, "basket_1"})
            assert len(other) == 5 and not set(other) - set(prompts)
            n = 0
            for j in range(300):
                seed = 5490000 + 1000 * t + j
                env.seed(seed)
                random.seed(seed)
                np.random.seed(seed)
                env.reset()
                x = env.get_sim_state().copy()
                distractor = other[n % 5]
                rng = np.random.default_rng(seed)
                row = {
                    "task": t,
                    "init": n,
                    "seed": seed,
                    "noise_seed": 6480000 + t * 100 + n,
                    "target": target,
                    "other": distractor,
                    "prompt": prompts[target],
                    "alternate": prompts[distractor],
                    "state": x.tolist(),
                    "target_shift": shift(x, indexes, target, rng),
                    "distractor_shift": shift(x, indexes, distractor, rng),
                }
                if not row["target_shift"] or not row["distractor_shift"]:
                    continue
                variants = [adjacent(m, row) for m in MODES[:3]]
                if not all(fresh(v, refs, env.sim.model.nq) for v in variants):
                    continue
                if not all(stable(env, v, indexes) for v in variants):
                    continue
                row["digests"] = {m: digest(adjacent(m, row)) for m in MODES}
                rows.append(row)
                refs.extend(variants)
                n += 1
                if n == N:
                    break
            assert n == N, (t, n)
            print("verified scenes", t, n, flush=True)
        finally:
            env.close()
    validate(rows)
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(rows, sort_keys=True, allow_nan=False, separators=(",", ":"))
    )
    temp.replace(path)


def validate(rows):
    assert len(rows) == 10 * N
    assert {(r["task"], r["init"]) for r in rows} == {
        (t, i) for t in range(10) for i in range(N)
    }
    assert len({r["noise_seed"] for r in rows}) == len(rows)
    assert len({h for r in rows for h in r["digests"].values()}) == len(rows) * 3
    for r in rows:
        assert (
            target_name(r["prompt"])
            == r["target"]
            != r["other"]
            == target_name(r["alternate"])
        )
        assert r["digests"]["control"] == r["digests"]["change_goal"]
        for m in MODES:
            assert r["digests"][m] == digest(adjacent(m, r))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    p = parser.parse_args().manifest
    if not p.exists():
        generate(p)
    validate(json.loads(p.read_bytes()))
    print("verified paired inputs", hashlib.sha256(p.read_bytes()).hexdigest())
