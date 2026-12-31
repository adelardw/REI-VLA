"""Evaluate the public policy at one fixed exposure. Run each mode in its own process."""

import argparse
import csv
import fcntl
import gc
import json
import os
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
import transformers
from checkpoints import sha256, verified_load
from epochs.worker import rollout, write
from full.data import training_data
from inference import chunk, velocity_field
from inputs import validate_inputs
from language import first_action, prompt
from PIL import Image
from study import encode, model, suites
from timing import timer

# All runs have a checkpoint at 114,819 updates (918,552 observations).
# These hashes identify the original seed 503 snapshots at that step.
CHECKPOINTS = {
    "smol": (
        "172b1688e9a51cb9ed8cc5bad46f71443e0db5236b0ec38405a6526fb5e0125e",
        "743dc283052fced53bce0ea7f17b109fbe37f6aca92f16de9fb110ff1bbfa79f",
    ),
    "qwen": (
        "a4dc75dad4134859931d276ff5167ab8450ca36eb9e7d46931555d3910c3a724",
        "b5ee48bbdf7005ff0b482635f0456fe4d62641d59245a5781f58498608aae3ed",
    ),
    "pali": (
        "9b13cca35bc95f70485465830e3c9967494ea2f9428419cfe6ea76b6354c7fe6",
        "ac0ade718ecff1d68aae40842a63d6c8ec809c98c4cabbc903cc877345ba65ed",
    ),
}
FINGERPRINT = "9b47fdd19e9236535d75718a60b4f6064220de31f5617b1b715709d1a74621ba"
STEP = 114819


def now():
    torch.cuda.synchronize()
    return perf_counter() * 1000


def memory():
    torch.cuda.synchronize()
    return {
        "allocated": torch.cuda.memory_allocated(),
        "peak": torch.cuda.max_memory_allocated(),
        "reserved_peak": torch.cuda.max_memory_reserved(),
    }


def other_gpu_processes():
    cmd = ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"]
    ids = subprocess.check_output(cmd, text=True).split()
    return sum(s.isdigit() and int(s) != os.getpid() for s in ids)


def prepare(args):
    dense = args.mode == "dense"
    key = f"libero-joint/{args.backbone}/" + (
        "dense/503-pi05-state" if dense else "lora/503-r24-ffn24-drop05"
    )
    path = (
        args.weights
        or Path(os.environ.get("REI_EPOCH_ARCHIVE", "."))
        / "full/runs"
        / key
        / f"epoch_{STEP}.pt"
    )
    digest = CHECKPOINTS[args.backbone][int(not dense)]
    if args.local:
        recorded = Path("full/runs") / key / f"validation-{STEP}.jsonl"
        rows = [json.loads(row) for row in recorded.read_text().splitlines()]
        assert len(rows) == 80 and all(
            r["step"] == STEP and r["euler"] == 1 for r in rows
        )
        (digest,) = {r["checkpoint_sha256"] for r in rows}
    if sha256(path) != digest:
        raise ValueError(f"Unexpected checkpoint for {key}")
    c = torch.load(path, map_location="cpu", weights_only=True)["config"]
    assert (c["seed"], c["batch"], c["horizon"], c["execute"], c["euler"]) == (
        503,
        8,
        8,
        6,
        1,
    )
    assert c["method"] == ("ActionExpert" if dense else "ReiVLA")
    assert list(suites) == c["suites"] and c["dataset"] == "libero-joint"
    data = {s: training_data(s) for s in suites}
    fingerprint = validate_inputs(c, data)
    if fingerprint != FINGERPRINT:
        raise ValueError("Inputs differ from the reference run")
    torch.cuda.reset_peak_memory_stats()
    policy, processor = model(c)
    params = {k: v for k, v in policy.named_parameters() if v.requires_grad}
    weights = verified_load(
        path, {"step": STEP, "sha256": digest}, c, params, fingerprint
    )
    policy.load_state_dict(weights, strict=False)
    del params, weights
    policy.eval()
    report = {
        "key": key,
        "mode": args.mode,
        "step": STEP,
        "seed": 503,
        "euler": 1,
        "revision": c["revision"],
        "checkpoint_sha256": digest,
        "inputs_sha256": fingerprint,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(),
        "load_memory": memory(),
    }
    torch.cuda.reset_peak_memory_stats()
    if args.mode in ("merged", "reverse"):
        start = now()
        policy = policy.merged_for_inference(reverse_lora=args.mode == "reverse")
        report["merge_ms"] = now() - start
        report["merge_memory"] = memory()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    report["resident_memory"] = memory()
    report["parameter_bytes"] = sum(
        p.numel() * p.element_size() for p in policy.parameters()
    )
    return policy, processor, c, data, report


@torch.inference_mode()
def measure(policy, processor, report):
    with np.load("full/libero-joint-loss.npz", allow_pickle=False) as archive:
        images, texts, states = (archive[k] for k in ("images", "prompts", "states"))
    held = list(texts[1::2])
    names = list(dict.fromkeys(held))
    scenes = [
        1 + 2 * held.index(names[i])
        for i in np.linspace(0, len(names) - 1, 10, dtype=int)
    ]
    assert len(set(scenes)) == 10 and all(n % 2 == 1 for n in scenes)
    calls, generations = [], []
    report["other_gpu_processes"] = [other_gpu_processes()]
    # The full timed call includes prefill and one Euler update. The second
    # pass measures the two stages separately with exactly the same noise.
    torch.cuda.reset_peak_memory_stats()
    for i, n in enumerate(scenes[:4] + scenes * 3):
        frame = Image.fromarray(images[n])
        inputs = encode(policy, processor, [frame], [str(texts[n])])
        state = torch.as_tensor(states[n : n + 1], dtype=torch.float32, device="cuda")
        torch.manual_seed(401 + n)
        start = now()
        action = chunk(policy, state, inputs, steps=1)
        total = now() - start
        torch.manual_seed(401 + n)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            start = now()
            velocity, _cache = velocity_field(policy, state, inputs, 8)
            split = now()
            noise = state.new_empty((1, 8, 7)).normal_()
            action_cached = noise + velocity(noise, noise.new_zeros(1))
            end = now()
        assert tuple(action.shape) == (1, 8, 7) and torch.isfinite(action).all()
        delta = (action_cached - action).abs().max().item()
        if i >= 4:
            calls.append(
                {
                    "frame": n,
                    "noise_seed": 401 + n,
                    "full_ms": total,
                    "prefill_ms": split - start,
                    "cached_ms": end - split,
                    "cached_max_delta": delta,
                    "action": action.flatten().float().tolist(),
                }
            )
        del velocity, _cache, inputs, state, noise, action, action_cached
    report["action_memory"] = memory()
    report["other_gpu_processes"].append(other_gpu_processes())
    torch.cuda.reset_peak_memory_stats()
    for q in range(2):
        for i, n in enumerate(scenes[:1] + scenes):
            question = (
                "Describe the objects in this scene in one short sentence."
                if q
                else first_action(texts[n])
            )
            inputs = prompt(policy, processor, Image.fromarray(images[n]), question).to(
                "cuda"
            )
            stamps = []

            with torch.autocast("cuda", dtype=torch.bfloat16):
                start = now()
                tokens = policy.generate_text(
                    inputs,
                    do_sample=False,
                    max_new_tokens=40,
                    logits_processor=[timer(stamps)],
                )
                end = now()
            ids = tokens[0].tolist()
            if i:
                generations.append(
                    {
                        "frame": n,
                        "question": q,
                        "tokens": ids,
                        "first_token_ms": stamps[0] - start,
                        "generation_ms": end - start,
                        "next_token_ms": (stamps[-1] - stamps[0]) / (len(stamps) - 1)
                        if len(stamps) > 1
                        else None,
                        "text": processor.tokenizer.decode(
                            ids, skip_special_tokens=True
                        ),
                    }
                )
            del inputs, tokens
    report["text_memory"] = memory()
    report["other_gpu_processes"].append(other_gpu_processes())
    report["median_ms"] = {}
    for rows, fields in (
        (calls, ["full_ms", "prefill_ms", "cached_ms"]),
        (generations, ["first_token_ms", "next_token_ms", "generation_ms"]),
    ):
        for field in fields:
            values = [r[field] for r in rows if r[field] is not None]
            report["median_ms"][field] = median(values) if values else None
    report.update(actions=calls, generations=generations)


def validate(policy, processor, c, data, report, folder):
    digest = report["checkpoint_sha256"]
    counts = rollout(
        policy, processor, data, c, folder, STEP, digest, final=False, euler=1
    )
    file = folder / f"validation-{STEP}.jsonl"
    records = [json.loads(line) for line in file.read_text().splitlines()]
    reference = (
        Path(__file__).resolve().parent.parent
        / "results/joint-libero/validation-starts.csv"
    )
    with reference.open() as stream:
        starts = {
            (x["domain"], int(x["task"]), int(x["init"])): (
                int(x["seed"]),
                x["start_sha256"],
            )
            for x in csv.DictReader(stream)
        }
    assert len(starts) == len(records) == 80
    for r in records:
        assert (
            r["step"] == STEP and r["euler"] == 1 and r["checkpoint_sha256"] == digest
        )
        assert starts.pop((r["domain"], r["task"], r["init"])) == (
            r["seed"],
            r["start_sha256"],
        )
    assert not starts
    write(
        folder / "validation.json",
        {
            "counts": counts,
            "n": 80,
            "sha256": sha256(file),
            "sr": sum(counts.values()) / 80,
            "checkpoint_sha256": digest,
            "euler": 1,
            "mode": report["mode"],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=CHECKPOINTS)
    parser.add_argument(
        "mode", choices=["dense", "original", "repeat", "merged", "reverse"]
    )
    parser.add_argument("--weights", type=Path)
    parser.add_argument(
        "--local",
        action="store_true",
        help="Read the digest from the local training validation",
    )
    parser.add_argument("--output", type=Path, default=Path("evaluation/profile"))
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--memory-mib", type=int)
    args = parser.parse_args()
    folder = args.output / args.backbone / args.mode
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.memory_mib:
            torch.cuda.set_per_process_memory_fraction(
                args.memory_mib
                * 2**20
                / torch.cuda.get_device_properties(0).total_memory
            )
        policy, proc, c, data, report = prepare(args)
        output = folder / "profile.json"
        if not output.is_file():
            measure(policy, proc, report)
            write(output, report)
            print("profile", args.mode, report["median_ms"], flush=True)
        else:
            assert (
                json.loads(output.read_text())["checkpoint_sha256"]
                == report["checkpoint_sha256"]
            )
        if args.validation and not (folder / "validation.json").is_file():
            validate(policy, proc, c, data, report, folder)
            print("validated", args.mode, flush=True)


if __name__ == "__main__":
    main()
