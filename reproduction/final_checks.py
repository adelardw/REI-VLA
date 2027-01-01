"""Recompute the bounded Val SR selection, held-out scenes and isolated inference."""

import csv
import gzip
import json
from statistics import median

import followup as f
import numpy as np
from isolated import MODES as PROFILE_MODES
from scene_pairs import MODES as CONDITIONS
from scene_pairs import N, validate

OUT = f.TABLES / "final"


def save(name, rows):
    if rows:
        with (OUT / name).open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def selections(curves):
    picks = {}
    for key, c in curves.items():
        steps = sorted(s for s in c if s <= f.STEP)
        assert steps == f.TRIALS[key]["checks"][:8] and steps[-1] == f.STEP
        picks[key] = max(steps, key=lambda s: (float(c[s]["val_sr_pct"]), -s))
    assert len(picks) == 18
    return picks


def scores(curves, picks, tests, more):
    outputs = dict(tests)
    for name, item in more.items():
        meta = item["done"]
        key = meta["key"]
        step = picks[key]
        digest = curves[key][step]["sha256"]
        assert name == "-".join(key.split("/")[1:3] + [key.split("/")[3].split("-")[0]])
        assert meta["sha256"] == digest and meta["step"] == step and meta["n"] == 2000
        assert (
            meta["criterion"] == "max_val_sr_through_114819_earliest"
            and meta["euler"] == 1
        )
        assert (key, step) not in outputs
        ep = f.outcomes(item["test"], "test", step, digest)
        f.close(sum(ep.values()) / 2000, meta["sr"])
        assert all(
            meta["suites"][d] == sum(v for k, v in ep.items() if k[0] == d)
            for d in f.SUITES
        )
        outputs[key, step] = ep
    minimum_loss = {
        k: min(c, key=lambda s: (float(c[s]["val_fm"]), s))
        for k, c in curves.items()
    }
    summaries = []
    for rule, chosen in (
        ("min_val_fm", minimum_loss),
        ("equal_114819", {k: f.STEP for k in curves}),
        ("max_val_sr_through_114819", picks),
    ):
        rows = summarize(curves, chosen, outputs, rule == "max_val_sr_through_114819")
        summaries.extend({"selection": rule, **row} for row in rows)
    save("selection_summary.csv", summaries)


def summarize(curves, picks, outputs, best_sr):
    selection = []
    pairs = []
    per_task = []
    for b, title in f.BACKBONES.items():
        for seed in f.SEEDS:
            results = []
            for arm, model in f.METHOD.items():
                key = f.INDEX[b, seed, arm]
                step = picks[key]
                r = curves[key][step]
                ep = outputs.get((key, step))
                results.append(ep)
                selection.append(
                    {
                        "trial": key,
                        "backbone": title,
                        "seed": seed,
                        "model": model,
                        "step": step,
                        "val_sr_pct": r["val_sr_pct"],
                        "val_fm": r["val_fm"],
                        "train_fm": r["train_fm"],
                        "test_sr_pct": sum(ep.values()) / 20 if ep else "",
                        "sha256": r["sha256"],
                    }
                )
            if all(results):
                d, l = results
                per_task.append(
                    [
                        [
                            sum(ep[domain, t, i] for i in range(50)) * 2
                            for domain in f.SUITES
                            for t in range(10)
                        ]
                        for ep in (d, l)
                    ]
                )
                wins = sum(l[s] > d[s] for s in d)
                losses = sum(l[s] < d[s] for s in d)
                pairs.append(
                    {
                        "backbone": title,
                        "seed": seed,
                        "dense_pct": sum(d.values()) / 20,
                        "rei_pct": sum(l.values()) / 20,
                        "delta_pp": (wins - losses) / 20,
                        "rei_only": wins,
                        "dense_only": losses,
                        "ties": len(d) - wins - losses,
                    }
                )
    if best_sr:
        save("best_val_sr.csv", selection)
        save("val_sr_pairs.csv", pairs)
        print(
            "Best Val SR:",
            sum(r["test_sr_pct"] != "" for r in selection),
            "/18 snapshots;",
            len(pairs),
            "/9 pairs",
        )
    summaries = []
    if len(pairs) == 9:
        # Draw the same tasks in every pair, stratified by suite. Weights stay fixed.
        rng = np.random.default_rng(8149)
        draws = rng.integers(10, size=(50000, 4, 10)) + 10 * np.arange(4)[None, :, None]
        draws = draws.reshape(-1, 40)
        for name in [*f.BACKBONES.values(), "all", "without_401"]:
            a = np.asarray(
                [
                    v
                    for p, v in zip(pairs, per_task, strict=True)
                    if name in ("all", p["backbone"])
                    or (name == "without_401" and p["seed"] != 401)
                ]
            )
            gap = a[:, 1] - a[:, 0]
            lo, hi = np.quantile(gap.mean(axis=0)[draws].mean(axis=1), [0.025, 0.975])
            summaries.append(
                {
                    "group": name,
                    "pairs": len(a),
                    "dense_pct": a[:, 0].mean(),
                    "rei_pct": a[:, 1].mean(),
                    "delta_pp": gap.mean(),
                    "task_ci95_low": lo,
                    "task_ci95_high": hi,
                    "pairs_rei_wins": int((gap.mean(axis=1) > 0).sum()),
                    "tasks_rei_wins": int((gap.mean(axis=0) > 0).sum()),
                }
            )
        if best_sr:
            save("val_sr_summary.csv", summaries)
    return summaries


def scenes(curves, manifest, raw, checksum):
    validate(manifest)
    blocked = {h for split in f.REF.values() for _, h in split.values()}
    assert not {h for row in manifest for h in row["digests"].values()} & blocked
    rows = []
    for b, title in f.BACKBONES.items():
        frames = {}
        for mode, arm in [("dense", "dense"), ("original", "lora")]:
            if b + "/" + mode not in raw:
                continue
            key = f.INDEX[b, 503, arm]
            ep = raw[b + "/" + mode]
            idx = {(e["task"], e["init"], e["condition"]): e for e in ep}
            assert len(idx) == len(ep) == 10 * N * len(CONDITIONS)
            for x in manifest:
                first = {}
                for condition in CONDITIONS:
                    ident = x["task"], x["init"], condition
                    e = idx[ident]
                    assert e["manifest_sha256"] == checksum and e["key"] == key
                    assert e["checkpoint_sha256"] == curves[key][f.STEP]["sha256"]
                    assert (
                        e["noise_seed"] == x["noise_seed"]
                        and e["step"] == f.STEP
                        and e["euler"] == 1
                    )
                    assert e["start_sha256"] == x["digests"][condition]
                    assert (
                        e["target"]
                        == x["other" if condition == "change_goal" else "target"]
                    )
                    assert type(e["success"]) is bool and 0 < e["steps"] <= 280
                    assert e["first_correct"] == (e["first_grasp"] == e["target"])
                    first[condition] = e["frame_sha256"]
                    assert (
                        frames.setdefault(ident, e["frame_sha256"]) == e["frame_sha256"]
                    )
                assert (
                    first["control"] == first["change_goal"]
                    and len(set(first.values())) == 3
                )
            base = sum(e["success"] for e in ep if e["condition"] == "control")
            for condition in CONDITIONS:
                cases = [e for e in ep if e["condition"] == condition]
                successes = sum(e["success"] for e in cases)
                rows.append(
                    {
                        "backbone": title,
                        "model": f.METHOD[arm],
                        "condition": condition,
                        "n": len(cases),
                        "sr_pct": 100 * successes / len(cases),
                        "delta_from_control_pp": 100 * (successes - base) / len(cases),
                        "first_correct_pct": 100
                        * sum(e["first_correct"] for e in cases)
                        / len(cases),
                        "no_grasp_pct": 100
                        * sum(e["first_grasp"] is None for e in cases)
                        / len(cases),
                    }
                )
    save("scenes.csv", rows)
    print("Paired scenes:", len(rows) // len(CONDITIONS), "/6 evaluations")


def profiles(curves, raw):
    rows = []
    for b, title in f.BACKBONES.items():
        frames = None
        for mode in PROFILE_MODES:
            if b + "/" + mode not in raw:
                continue
            entry = raw[b + "/" + mode]
            r = entry["report"]
            audit = entry["isolation"]
            key = f.INDEX[b, 503, "dense" if mode == "dense" else "lora"]
            assert (
                r["key"] == key
                and r["mode"] == mode
                and r["step"] == f.STEP
                and r["euler"] == 1
            )
            assert r["checkpoint_sha256"] == curves[key][f.STEP]["sha256"]
            assert audit["contended_samples"] == 0 and audit["own_samples"] > 0
            assert r["other_gpu_processes"] == [0, 0, 0]
            assert len(r["actions"]) == 30 and len(r["generations"]) == 20
            keys = [(a["frame"], a["noise_seed"]) for a in r["actions"]]
            if frames is None:
                frames = keys
            assert keys == frames
            for field in ("full_ms", "prefill_ms", "cached_ms"):
                f.close(median(a[field] for a in r["actions"]), r["median_ms"][field])
            p95 = sorted(a["full_ms"] for a in r["actions"])[28]
            f.close(p95, audit["p95_nearest_rank_ms"])
            rows.append(
                {
                    "backbone": title,
                    "mode": mode,
                    "gpu": r["gpu"],
                    "n": 30,
                    **r["median_ms"],
                    "p95_full_ms": p95,
                    "peak_action_gib": r["action_memory"]["peak"] / 2**30,
                    "peak_merge_gib": r["merge_memory"]["peak"] / 2**30
                    if "merge_memory" in r
                    else "",
                }
            )
    save("isolated.csv", rows)
    print("Isolated profiles:", len(rows), "/12 modes")


def main():
    import hashlib

    if not __debug__:
        raise RuntimeError("Assertions required")
    with gzip.open(f.OUTPUT / "measurements.json.gz", "rt") as fp:
        curves, tests = f.collect(json.load(fp))
    picks = selections(curves)
    raw = {}
    if (OUT / "checks.json.gz").exists():
        with gzip.open(OUT / "checks.json.gz", "rt") as fp:
            raw = json.load(fp)
    scores(curves, picks, tests, raw.get("valsr", {}))
    if (OUT / "scenes.json").exists():
        packed = (OUT / "scenes.json").read_bytes()
        scenes(
            curves,
            json.loads(packed),
            raw.get("scenes", {}),
            hashlib.sha256(packed).hexdigest(),
        )
    profiles(curves, raw.get("isolated", {}))


if __name__ == "__main__":
    main()
