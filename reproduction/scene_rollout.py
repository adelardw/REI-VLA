"""One-step closed-loop evaluation on a fixed paired scene manifest, separate from LIBERO SR."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import torch
from checkpoints import sha256
from epochs.starts import initial_states, make_env
from epochs.worker import write
from inference import chunk
from PIL import Image
from policy import reset_env, state_from_obs
from profile_policy import CHECKPOINTS, STEP, prepare
from scene_pairs import (
    DOMAIN,
    MODES,
    adjacent,
    digest,
    fresh,
    positions,
    set_goal,
    target_name,
    validate,
)
from study import encode, paused, suites


def run_id(row, mode, report, manifest):
    alternate = mode == "change_goal"
    return {
        "key": report["key"],
        "checkpoint_sha256": report["checkpoint_sha256"],
        "step": STEP,
        "manifest_sha256": manifest,
        "task": row["task"],
        "init": row["init"],
        "condition": mode,
        "target": row["other" if alternate else "target"],
        "start_sha256": row["digests"][mode],
        "noise_seed": row["noise_seed"],
        "euler": 1,
    }


@torch.inference_mode()
def episode(policy, proc, stats, config, env, row, identity):
    mode = identity["condition"]
    text = row["alternate" if mode == "change_goal" else "prompt"]
    assert target_name(text) == identity["target"]
    # Change the simulator's success predicate together with the requested object.
    set_goal(env, identity["target"])
    start = adjacent(mode, row)
    assert digest(start) == identity["start_sha256"]
    torch.manual_seed(identity["noise_seed"])
    obs = reset_env(env, start, 7)
    count = 0
    grasp = None
    fingers = env.env.robots[0].gripper
    products = {
        k: o.contact_geoms for k, o in env.env.objects_dict.items() if k != "basket_1"
    }
    first_frame = digest(obs["agentview_image"])
    while count < suites[DOMAIN]:
        rgb = obs["agentview_image"][::-1, ::-1].copy()
        s = (state_from_obs(obs) - stats["state_mean"]) / stats["state_std"]
        state = torch.tensor(
            np.pad(s, (0, config["state_dim"] - len(s))),
            device="cuda",
            dtype=torch.float32,
        )[None]
        inputs = encode(policy, proc, [Image.fromarray(rgb)], [text])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            action = chunk(policy, state, inputs, steps=1)[0].float().cpu().numpy()
        action = action * stats["action_std"] + stats["action_mean"]
        assert np.isfinite(action).all() and action.shape == (8, 7)
        action[:, -1] = np.where(action[:, -1] >= 0.5, -1.0, 1.0)
        for act in action[: min(6, suites[DOMAIN] - count)].clip(-1, 1):
            obs, _, stop, _ = env.step(act)
            count += 1
            if grasp is None:
                held = [
                    name
                    for name, geoms in products.items()
                    if env.env._check_grasp(fingers, geoms)
                ]
                if held:
                    grasp = held[0] if len(held) == 1 else "ambiguous"
            ok = bool(env.check_success())
            if ok or stop or count >= suites[DOMAIN]:
                return {
                    **identity,
                    "steps": count,
                    "success": ok,
                    "first_grasp": grasp,
                    "first_correct": grasp == identity["target"],
                    "frame_sha256": first_frame,
                }
    raise RuntimeError("Missing simulator outcome")


def score(args, folder):
    from libero.libero import benchmark

    rows = json.loads(args.manifest.read_bytes())
    validate(rows)
    checksum = sha256(args.manifest)
    if checksum != args.digest:
        raise ValueError("The fixed evaluation manifest changed")
    policy, processor, config, data, report = prepare(args)
    suite = benchmark.get_benchmark_dict()["libero_object"]()
    all_rows = []
    for task in range(10):
        env = make_env(suite, task)
        try:
            refs = np.vstack(
                (
                    initial_states(suite, task),
                    np.load(f"epochs/starts/{DOMAIN}-{task}.npy", allow_pickle=False),
                )
            )
            offsets = positions(env)
            for row in rows:
                if row["task"] != task:
                    continue
                assert row["prompt"] == suite.get_task(task).language
                assert offsets[row["target"]] == row["target_shift"][0]
                assert offsets[row["other"]] == row["distractor_shift"][0]
                images = {}
                for mode in MODES:
                    if paused() or (args.output.parent / "PAUSE").exists():
                        raise SystemExit(75)
                    assert fresh(adjacent(mode, row), refs, env.sim.model.nq)
                    info = run_id(row, mode, report, checksum)
                    part = folder / f"{task}-{row['init']}-{mode}.json"
                    if not part.exists():
                        result = episode(
                            policy, processor, data[DOMAIN], config, env, row, info
                        )
                        write(part, result)
                    out = json.loads(part.read_bytes())
                    assert all(out[k] == v for k, v in info.items())
                    assert (
                        type(out["success"]) is bool
                        and 0 < out["steps"] <= suites[DOMAIN]
                    )
                    assert out["first_correct"] == (out["target"] == out["first_grasp"])
                    images[mode] = out["frame_sha256"]
                    all_rows.append(out)
                assert (
                    images["control"] == images["change_goal"]
                    and len(set(images.values())) == 3
                )
            print("verified task", task, len(all_rows), flush=True)
        finally:
            env.close()
    assert len(all_rows) == len(rows) * len(MODES)
    write(folder / "complete.json", all_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=CHECKPOINTS)
    parser.add_argument("mode", choices=["dense", "original"])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("digest")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output", type=Path, default=Path("evaluation/paired-scenes"))
    parser.set_defaults(local=False)
    args = parser.parse_args()
    folder = args.output / args.backbone / args.mode
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        score(args, folder)


if __name__ == "__main__":
    main()
