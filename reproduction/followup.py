"""Audit the fixed-budget comparison, loss histories and public inference checks."""

import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

from convergence import progress
from verify_results import RESULTS, ROOT, SUITES, TABLES, close, read, start

OUTPUT = TABLES / "followup"
STEP = 114819
BACKBONES = {"smol": "SmolVLM2", "qwen": "Qwen3-VL", "pali": "PaliGemma"}
SEEDS = (401, 503, 607)
METHOD = {"dense": "Dense AE", "lora": "REI-VLA + FFN"}
TRIALS = {
    k: c
    for k, c in json.loads((ROOT / "trials.json").read_text()).items()
    if "r64" not in k
}
INDEX = {(k.split("/")[1], c["seed"], k.split("/")[2]): k for k, c in TRIALS.items()}
assert len(INDEX) == len(TRIALS) == 18
REF = {
    name: {
        start(r): (int(r["seed"]), r["start_sha256"])
        for r in read(TABLES / f"{name}-starts.csv")
    }
    for name in ("test", "validation")
}
assert len(REF["test"]) == 2000 and len(REF["validation"]) == 80
assert set(REF["test"]) == {
    (suite, task, init) for suite in SUITES for task in range(10) for init in range(50)
}
assert not (
    {v[1] for v in REF["test"].values()} & {v[1] for v in REF["validation"].values()}
)


def save(name, rows):
    if not rows:
        return
    with (OUTPUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def outcomes(rows, split, step, digest):
    ref = REF[split]
    result = {}
    for r in rows:
        k = start(r)
        assert k not in result and (r["seed"], r["start_sha256"]) == ref[k]
        assert (
            r["step"] == step and r["euler"] == 1 and r["checkpoint_sha256"] == digest
        )
        assert type(r["success"]) is bool and r["steps"] > 0
        result[k] = int(r["success"])
    assert result.keys() == ref.keys()
    return result


def collect(extra):
    curves = defaultdict(dict)
    tests = defaultdict(dict)
    for r in read(TABLES / "curves.csv"):
        if r["trial"] in TRIALS:
            curves[r["trial"]][int(r["step"])] = r
    lookup = {
        (r["backbone"], r["model"], r["step"]): r["trial"]
        for r in read(TABLES / "tests.csv")
        if r["seed"] == "401"
    }
    for f in (RESULTS / "libero-401/episodes.csv", TABLES / "repeat-episodes.csv"):
        for r in read(f):
            key = (
                r["trial"]
                if "trial" in r
                else lookup[r["backbone"], r["model"], r["step"]]
            )
            if key not in TRIALS:
                continue
            k = start(r)
            ep = tests[key, int(r["step"])]
            assert k not in ep and k in REF["test"]
            if "seed" in r:
                assert int(r["seed"]) == REF["test"][k][0]
            ep[k] = {"True": 1, "False": 0, "0": 0, "1": 1}[r["success"]]
    for r in read(TABLES / "tests.csv"):
        key = r["trial"]
        if key not in TRIALS:
            continue
        s = int(r["step"])
        assert curves[key][s]["sha256"] == r["sha256"]
        assert tests[key, s].keys() == REF["test"].keys() and sum(
            tests[key, s].values()
        ) == int(r["correct"])
    for key, run in extra["trials"].items():
        assert key in TRIALS and key not in curves
        for step, h in run["history"].items():
            s = int(step)
            v = h["validation"]
            digest = v[0]["checkpoint_sha256"]
            counts = outcomes(v, "validation", s, digest)
            m = h["metrics"]
            close(sum(counts.values()) / 80, m["val_sr"])
            assert m["step"] == s and m["episodes_per_split"] == 200
            assert m["phases"] == m["noise_draws_per_phase"] == 4
            curves[key][s] = {
                "sha256": digest,
                "online_train_fm": m["online_train_fm"],
                "train_fm": m["train_fm"],
                "val_fm": m["val_fm"],
                "val_sr_pct": sum(counts.values()) * 1.25,
                "lr": m["lr"],
            }
        if "test" in run:
            selected = run["done"]["best_loss"]
            s = selected["step"]
            assert s == min(curves[key], key=lambda t: (curves[key][t]["val_fm"], t))
            assert selected["sha256"] == curves[key][s]["sha256"]
            tests[key, s] = outcomes(run["test"], "test", s, selected["sha256"])
            close(sum(tests[key, s].values()) / 2000, run["done"]["test"]["sr"])
    for run in extra["matched"].values():
        meta = run["done"]
        key = meta["key"]
        assert meta["step"] == STEP and (key, STEP) not in tests
        assert meta["sha256"] == curves[key][STEP]["sha256"]
        tests[key, STEP] = outcomes(run["test"], "test", STEP, meta["sha256"])
        close(sum(tests[key, STEP].values()) / 2000, meta["sr"])
        for suite in SUITES:
            assert meta["suites"][suite] == sum(
                v for k, v in tests[key, STEP].items() if k[0] == suite
            )
    return curves, tests


def loss_report(extra, curves):
    bydemo = defaultdict(list)
    for r in read(TABLES / "loss-pairs.csv.gz"):
        key = r.pop("trial")
        if key not in TRIALS:
            continue
        s = int(r.pop("step"))
        for f in ("task", "train_episode", "val_episode"):
            r[f] = int(r[f])
        for f in ("train_fm", "val_fm"):
            r[f] = float(r[f])
        bydemo[key, s].append(r)
    for key, run in extra["trials"].items():
        for step, h in run["history"].items():
            bydemo[key, int(step)] = h["fm"]
    split = json.loads((ROOT / "fixtures/split.json").read_text())
    reference = None
    stop = {}
    result = []
    for key, curve in sorted(curves.items()):
        c = TRIALS[key]
        steps = sorted(curve)
        assert steps == c["checks"][: len(steps)] and c["batch"] == 8
        minimum = min(steps, key=lambda s: float(curve[s]["val_fm"]))
        peak = max(steps, key=lambda s: float(curve[s]["val_sr_pct"]))
        history = []
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "metrics.json").write_text(
                json.dumps({s: {"val_fm": float(curve[s]["val_fm"])} for s in steps})
            )
            for s in steps:
                r = curve[s]
                demo = bydemo[key, s]
                ids = {
                    (p["suite"], p["task"], p["train_episode"], p["val_episode"])
                    for p in demo
                }
                if reference is None:
                    reference = ids
                assert len(ids) == len(demo) == 200 and ids == reference
                for d, _, train, val in ids:
                    assert (
                        train in split[d]["train_ids"]
                        and val in split[d]["validation_ids"]
                        and train != val
                    )
                for f in ("train_fm", "val_fm"):
                    close(mean(v[f] for v in demo), r[f])
                (folder / f"loss-by-episode-{s}.json").write_text(json.dumps(demo))
                history.append({"step": s})
                status = progress(folder, history)["status"]
                if status in ("overfitting", "plateau"):
                    stop.setdefault(key, (s, status))
                result.append(
                    {
                        "trial": key,
                        "step": s,
                        "examples": 8 * s,
                        "epochs": round(s * 8 / 229637, 6),
                        "online_train_fm": r["online_train_fm"],
                        "train_fm": r["train_fm"],
                        "val_fm": r["val_fm"],
                        "val_sr_pct": r["val_sr_pct"],
                        "lr": r["lr"],
                        "trainable": c["budget"],
                        "dropout": c.get("lora_dropout", 0),
                        "min_val_step": minimum,
                        "peak_val_sr_step": peak,
                        "rise_from_min_pct": round(
                            100
                            * (
                                float(r["val_fm"]) / float(curve[minimum]["val_fm"]) - 1
                            ),
                            5,
                        )
                        if s >= minimum
                        else "",
                        "stop_rule": status,
                        "sha256": r["sha256"],
                    }
                )
    save("history.csv", result)
    return stop


def paired(curves, tests, stop):
    rows = []
    snapshots = {}
    for rule in ("min_val_fm", "equal_114819"):
        for b, title in BACKBONES.items():
            for seed in SEEDS:
                row = {"selection": rule, "backbone": title, "seed": seed}
                episodes = []
                for arm, policy in METHOD.items():
                    key = INDEX[b, seed, arm]
                    curve = curves[key]
                    low = min(curve, key=lambda s: (float(curve[s]["val_fm"]), s))
                    s = low if rule == "min_val_fm" else STEP
                    ep = tests.get((key, s))
                    episodes.append(ep)
                    r = curve.get(s, {})
                    if ep and (key, s) not in snapshots:
                        assert ep.keys() == REF["test"].keys()
                        rates = {
                            domain: sum(v for k, v in ep.items() if k[0] == domain) / 5
                            for domain in SUITES
                        }
                        close(mean(rates.values()), sum(ep.values()) / 20)
                        snapshots[key, s] = {
                            "trial": key,
                            "backbone": title,
                            "seed": seed,
                            "policy": policy,
                            "step": s,
                            "selection": "min" if s == low else "equal_114819",
                            "at_equal_step": int(s == STEP),
                            **rates,
                            "test_sr_pct": sum(ep.values()) / 20,
                            "correct": sum(ep.values()),
                            "sha256": r["sha256"],
                        }
                    row.update(
                        {
                            arm + "_step": s if r else "",
                            arm + "_val_fm": r.get("val_fm", ""),
                            arm + "_train_fm": r.get("train_fm", ""),
                            arm + "_val_sr_pct": r.get("val_sr_pct", ""),
                            arm + "_test_sr_pct": sum(ep.values()) / 20 if ep else "",
                            arm + "_min_step": low,
                            arm + "_last": max(curve),
                            arm + "_first_flag": stop.get(key, ("", ""))[0],
                            arm + "_flag": stop.get(key, ("", ""))[1],
                        }
                    )
                row.update(difference_pp="", rei_only="", dense_only="", ties="")
                if all(episodes):
                    dense, rei = episodes
                    wins = sum(rei[i] > dense[i] for i in rei)
                    losses = sum(rei[i] < dense[i] for i in rei)
                    row.update(
                        difference_pp=(wins - losses) / 20,
                        rei_only=wins,
                        dense_only=losses,
                        ties=2000 - wins - losses,
                    )
                rows.append(row)
    save("pairs.csv", rows)
    save("tests.csv", list(snapshots.values()))
    return rows


def inference(extra, curves):
    timings = []
    comparisons = []
    for b, title in BACKBONES.items():
        original = extra["profiles"].get(b + "/original")
        if not original:
            continue
        baseline = original["report"]
        baseline_rollouts = {}
        for mode in ("original", "repeat", "dense", "merged", "reverse"):
            profile = extra["profiles"].get(b + "/" + mode)
            if not profile:
                continue
            r = profile["report"]
            arm = "dense" if mode == "dense" else "lora"
            key = INDEX[b, 503, arm]
            assert (
                r["mode"] == mode
                and r["key"] == key
                and r["step"] == STEP
                and r["euler"] == 1
            )
            assert r["checkpoint_sha256"] == curves[key][STEP]["sha256"]
            assert r["gpu"] == baseline["gpu"] and r["revision"] == baseline["revision"]
            a, g = r["actions"], r["generations"]
            assert len(a) == 30 and len(g) == 20
            for field in (
                "full_ms",
                "prefill_ms",
                "cached_ms",
                "first_token_ms",
                "next_token_ms",
                "generation_ms",
            ):
                vals = [
                    x[field]
                    for x in (a if field in a[0] else g)
                    if x[field] is not None
                ]
                if vals:
                    close(median(vals), r["median_ms"][field])
            delta = []
            same = 0
            for u, v in zip(a, baseline["actions"], strict=True):
                assert u["frame"] == v["frame"] and u["noise_seed"] == v["noise_seed"]
                assert u["frame"] % 2 == 1 and len(u["action"]) == 56
                delta.extend(
                    abs(x - y) for x, y in zip(u["action"], v["action"], strict=True)
                )
            for u, v in zip(g, baseline["generations"], strict=True):
                assert u["frame"] == v["frame"] and u["question"] == v["question"]
                same += u["tokens"] == v["tokens"]

            merged = extra["profiles"].get(b + "/merged")
            match = ""
            if mode == "reverse" and merged:
                match = sum(
                    x["action"] == y["action"]
                    for x, y in zip(a, merged["report"]["actions"], strict=True)
                )

            def mem(k, sample=r):
                return round(sample[k]["peak"] / 2**30, 5) if k in sample else ""

            timings.append(
                dict(
                    backbone=title,
                    mode=mode,
                    gpu=r["gpu"],
                    other_processes_min=min(r["other_gpu_processes"]),
                    other_processes_max=max(r["other_gpu_processes"]),
                    **{
                        f: round(t, 4) if t is not None else ""
                        for f, t in r["median_ms"].items()
                    },
                    params_GiB=round(r["parameter_bytes"] / 2**30, 5),
                    resident_GiB=round(r["resident_memory"]["allocated"] / 2**30, 5),
                    load_peak_GiB=mem("load_memory"),
                    merge_peak_GiB=mem("merge_memory"),
                    action_peak_GiB=mem("action_memory"),
                    text_peak_GiB=mem("text_memory"),
                    text_exact_of_20=same,
                    same_as_merged_of_30=match,
                    mean_action_delta=mean(delta),
                    max_action_delta=max(delta),
                    max_cache_delta=max(x["cached_max_delta"] for x in a),
                )
            )
            if "outcomes" in profile:
                v = outcomes(
                    profile["outcomes"], "validation", STEP, r["checkpoint_sha256"]
                )
                close(profile["summary"]["sr"], sum(v.values()) / 80)
                if mode == "original":
                    baseline_rollouts = v
                if not baseline_rollouts:
                    continue
                differences = sum(v[k] != baseline_rollouts[k] for k in v)
                comparisons.append(
                    {
                        "backbone": title,
                        "mode": mode,
                        "successes": sum(v.values()),
                        "sr_pct": sum(v.values()) * 1.25,
                        "changed_vs_first": differences,
                        "gained": sum(v[k] > baseline_rollouts[k] for k in v),
                        "lost": sum(v[k] < baseline_rollouts[k] for k in v),
                    }
                )
    save("inference.csv", timings)
    save("repeatability.csv", comparisons)
    return timings, comparisons


def show(x, n=2):
    return "—" if x in (None, "") else f"{float(x):.{n}f}"


def report(rows, timing, repeats):
    snapshots = read(OUTPUT / "tests.csv")
    lines = [
        "# Joint LIBERO follow-up",
        "",
        "See the [final checks](../final/README.md) for all checkpoint selection rules, paired scene changes and isolated inference on the RTX 5090.",
        "",
        "The two comparisons use the same trained policies. Each complete pair uses the same 2,000 official starts across 40 familiar tasks. Each call predicts eight actions with one Euler update and executes six. A test reused in both tables counts once in the underlying records.",
        "",
        "Each difference is REI-VLA + FFN minus Dense AE in percentage points. The two win counts are successes exclusive to that policy on paired starts. Dashes mark results that have not completed verification.",
        "",
        f"The [test table](tests.csv) contains {len(snapshots)} distinct checkpoints and {len(snapshots) * 2000:,} test episodes. Spatial, Object, Goal and Long (libero-10) each contribute 500 starts per checkpoint. Suite scores are percentages. The at_equal_step column identifies all checkpoints at 114,819 updates, including those also selected by minimum loss.",
        "",
    ]
    for rule, title in [
        ("min_val_fm", "Minimum validation flow matching loss"),
        ("equal_114819", "Equal exposure at 114,819 updates"),
    ]:
        lines += ["## " + title, ""]
        if rule == "min_val_fm":
            lines += [
                "Each policy uses its own lowest recorded validation FM. The selection excludes test SR.",
                "",
            ]
        else:
            lines += [
                "Both policies saw 918,552 examples. This comparison was added after the initial minimum-loss results. A checkpoint may already be past its validation minimum.",
                "",
            ]
        lines += [
            "| Backbone | Seed | Dense step | REI step | Dense SR (%) | REI SR (%) | Difference (pp) | REI only | Dense only |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        chosen = [r for r in rows if r["selection"] == rule]
        for r in chosen:
            lines.append(
                f"| {r['backbone']} | {r['seed']} | {r['dense_step'] or '—'} | {r['lora_step'] or '—'} | {show(r['dense_test_sr_pct'])} | {show(r['lora_test_sr_pct'])} | {show(r['difference_pp'])} | {show(r['rei_only'], 0)} | {show(r['dense_only'], 0)} |"
            )
        lines += [""]
        count = sum(r["difference_pp"] != "" for r in chosen)
        if count < len(chosen):
            lines += [
                f"Verified {count} of {len(chosen)} pairs. For policies still training, the minimum refers to the latest available history.",
                "",
            ]
        for b in BACKBONES.values():
            sample = [
                r for r in chosen if r["backbone"] == b and r["difference_pp"] != ""
            ]
            if len(sample) == 3:
                lines += [
                    f"- {b} averaged {mean(r['dense_test_sr_pct'] for r in sample):.2f}% for Dense AE and {mean(r['lora_test_sr_pct'] for r in sample):.2f}% for REI-VLA over three seeds."
                ]
        lines += [""]
        if all(r["difference_pp"] != "" for r in chosen):
            lines.append(
                f"The nine pairs average {mean(r['dense_test_sr_pct'] for r in chosen):.2f}% for Dense AE and {mean(r['lora_test_sr_pct'] for r in chosen):.2f}% for REI-VLA. Each backbone and training seed receives equal weight."
            )
            lines.append("")
    lines += [
        "## Learning curves and stopping",
        "",
        "Loss uses 200 fixed demonstration pairs. Each pair contributes four phases and four noise draws per phase. The last column shows the earliest validation step that meets the current stopping rule when replayed offline. Increases relative to a minimum alone do not trigger it.",
        "",
        "| Backbone | Seed | Policy | Min step | Last step | Train FM at min → last | Val FM at min → last | Val SR at min → last | First flag |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    histories = defaultdict(list)
    for r in read(OUTPUT / "history.csv"):
        histories[r["trial"]].append(r)
    for (b, seed, arm), key in sorted(INDEX.items()):
        h = histories[key]
        first = min(h, key=lambda r: (float(r["val_fm"]), int(r["step"])))
        last = h[-1]
        flag = next(
            (
                x["stop_rule"] + " " + x["step"]
                for x in h
                if x["stop_rule"] in ("overfitting", "plateau")
            ),
            "—",
        )
        lines.append(
            f"| {BACKBONES[b]} | {seed} | {METHOD[arm]} | {first['step']} | {last['step']} | {show(first['train_fm'], 5)} → {show(last['train_fm'], 5)} | {show(first['val_fm'], 5)} → {show(last['val_fm'], 5)} | {show(first['val_sr_pct'])}% → {show(last['val_sr_pct'])}% | {flag} |"
        )
    lines += [
        "",
        "## Training and selection",
        "",
        "The [history](history.csv) records online and fixed train FM, validation FM, validation SR, the minimum, peak SR and the stopping decision at each check. The [pair table](pairs.csv) lists individual losses and the first flag under the current rule. A flag can precede the historical training stop. See the [stopping function](../../../reproduction/convergence.py) for the four consecutive paired intervals and 1% plateau criterion.",
        "",
        "Seed 401 used no LoRA dropout. Seeds 503 and 607 used 5%. Dense AE and REI-VLA used different learning rates, warmup schedules and parameter counts. Results compare complete training recipes. Repeated starts across seeds are dependent, and these scores do not measure transfer to unseen tasks.",
        "",
        "## Public inference API",
        "",
        "Measurements use seed 503 at 114,819 updates. Each mode runs in a fresh process. Times are synchronized medians for batch size one. Thirty action calls reuse ten held-out scenes with matched noise. Prefill and cached decoding were timed separately. Cached decoding assumes the observation is unchanged. The text test compares exact greedy token sequences on 20 prompts with the first unmerged run.",
        "",
        "Peak memory is the per-process PyTorch CUDA allocation, including model parameters. Setup and merge peaks are separate from steady inference. Other processes shared the GPUs, so timings reflect contention. Compare modes within a backbone. See [measurements](inference.csv) for hardware, process counts and action differences.",
        "",
        "| Backbone | Mode | Full action (ms) | Prefill (ms) | Cached (ms) | First text token (ms) | Action peak (GiB) | Merge peak (GiB) | Same text / 20 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in timing:
        lines.append(
            f"| {r['backbone']} | {r['mode']} | {show(r['full_ms'])} | {show(r['prefill_ms'])} | {show(r['cached_ms'])} | {show(r['first_token_ms'])} | {show(r['action_peak_GiB'], 3)} | {show(r['merge_peak_GiB'], 3)} | {r['text_exact_of_20']} |"
        )
    for r in timing:
        if r["mode"] == "reverse" and r["same_as_merged_of_30"] != "":
            lines += [
                "",
                f"On {r['backbone']}, {r['same_as_merged_of_30']}/30 normalized action sequences matched the ordinary merge exactly. The reverse text correction matched the unmerged output on {r['text_exact_of_20']}/20 prompts. These comparisons measure agreement.",
            ]
    lines += [
        "",
        "## Simulator repeatability",
        "",
        "Each row replays 80 fixed validation starts. Repeat is a second unmerged run. Merged keeps the original text projections. Reverse uses the public inverse correction for text. Counts of changed outcomes refer to the first unmerged run. These checks are separate from the 2,000-episode tests.",
        "",
        "| Backbone | Mode | Successes / 80 | SR (%) | Changed | Gained | Lost |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in repeats:
        lines.append(
            f"| {r['backbone']} | {r['mode']} | {r['successes']} | {show(r['sr_pct'])} | {r['changed_vs_first']} | {r['gained']} | {r['lost']} |"
        )
    lines += [
        "",
        "## Reproduce",
        "",
        "Run `bash reproduction/run.sh verify` for the [original export](../README.md), then `bash reproduction/run.sh followup` for the additional [records](measurements.json.gz) and tables. The scripts validate the start identifiers, hashes, loss pairs, checkpoint steps and rollout settings. See the [reproduction guide](../../../reproduction/README.md) for profiling.",
        "",
    ]
    (OUTPUT / "README.md").write_text("\n".join(lines))


def main():
    if not __debug__:
        raise SystemExit("Validation requires assertions enabled")
    with gzip.open(OUTPUT / "measurements.json.gz", "rt") as f:
        extra = json.load(f)
    curves, tests = collect(extra)
    stop = loss_report(extra, curves)
    rows = paired(curves, tests, stop)
    timing, repeats = inference(extra, curves)
    report(rows, timing, repeats)
    print(
        "Training histories",
        len(curves),
        "validation checks",
        sum(map(len, curves.values())),
    )
    for rule in ["min_val_fm", "equal_114819"]:
        print(
            rule,
            sum(r["difference_pp"] != "" for r in rows if r["selection"] == rule),
            "/9",
        )
    print(
        "Inference profiles", len(timing), "/15, validation runs", len(repeats), "/12"
    )


if __name__ == "__main__":
    main()
