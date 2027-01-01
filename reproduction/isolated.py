"""Measure the public profile one process at a time and discard any shared-GPU attempt."""

import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

MODES = ("dense", "original", "merged", "reverse")


def processes():
    result = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
        timeout=12,
    )
    return {int(p) for p in result.split()}


def monitor(args):
    device = args.backbone
    out = args.output
    root = out / device
    candidates = Path(__file__).with_name("profile_policy.py")
    executable = args.profile or candidates
    assert executable.is_file()
    for mode in MODES:
        final = root / mode
        if final.exists():
            audit = json.loads((final / "isolation.json").read_text())
            assert audit["contended_samples"] == 0
            continue
        print("waiting for idle GPU", device, mode, flush=True)
        while True:
            if any(
                (p / f).exists()
                for p in (out.parent, Path.cwd(), Path.cwd().parent)
                for f in ("STOP", "PAUSE", "YIELD")
            ):
                raise SystemExit(75)
            if processes():
                time.sleep(20)
                continue
            time.sleep(5)
            if processes():
                continue
            partial = out / ("trial-" + str(time.time_ns()))
            command = [
                sys.executable,
                "-B",
                "-u",
                str(executable),
                device,
                mode,
                "--output",
                str(partial),
            ]
            print("profiling", device, mode, flush=True)
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL)
            count = contended = seen = 0
            start = time.time()
            while proc.poll() is None:
                active = processes()
                count += 1
                seen += int(proc.pid in active)
                contended += int(bool(active - {proc.pid}))
                time.sleep(0.5)
            status = proc.wait()
            if status:
                raise RuntimeError(f"profile failed, exit {status}")
            folder = partial / device / mode
            data = json.loads((folder / "profile.json").read_text())
            if not seen:
                raise RuntimeError("Unable to confirm GPU process identity")
            if contended or any(data["other_gpu_processes"]):
                print("discarding concurrent measurement", mode, flush=True)
                # Retain this attempt outside the accepted series.
                continue
            assert (
                len(data["actions"]) == 30
                and data["step"] == 114819
                and data["euler"] == 1
            )
            samples = sorted(row["full_ms"] for row in data["actions"])
            report = {
                "samples": count,
                "own_samples": seen,
                "contended_samples": contended,
                "start_utc": start,
                "end_utc": time.time(),
                "p95_nearest_rank_ms": samples[28],
            }
            (folder / "isolation.json").write_text(json.dumps(report))
            folder.rename(final)
            print("accepted", device, mode, report, flush=True)
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbone", choices=("qwen", "smol", "pali"))
    parser.add_argument("--output", type=Path, default=Path("evaluation/isolated"))
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    folder = args.output / args.backbone
    folder.mkdir(parents=True, exist_ok=True)
    with (args.output / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor(args)


if __name__ == "__main__":
    main()
