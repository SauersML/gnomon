"""Times `gnomon score` builds against each other on synthetic cohorts and checks that they
write the same bytes.

  compare.py FIXTURE WORKDIR NAME=BINARY [NAME=BINARY ...] [--only CASE,CASE] [--repeats N]

FIXTURE is the program built from fixture.rs. Every case runs each binary once with no saved
plan (`first`) and N times more with it (`again`), the binaries taking turns, all with the
genotypes in the page cache. `cold` drops the genotypes from the page cache before a run.
"""
import argparse
import os
import re
import shutil
import statistics
import subprocess
import sys
import time

COHORTS = {
    # name: people, rows, lowest and highest minor allele frequency
    "mid": (20_000, 500_000, 0.005, 0.5),
    "small": (3_200, 500_000, 0.005, 0.5),
    "single": (1, 10_000_000, 0.005, 0.5),
    "biobank": (500_000, 20_000, 0.005, 0.5),
    "rare": (500_000, 20_000, 0.00001, 0.01),
}
CASES = {
    # name: cohort, kind of score, scores, rows a score (at most), people kept
    "one-score": ("mid", "panel", 1, 500_000, None),
    "panel-32": ("mid", "panel", 32, 100_000, None),
    "catalog-5000": ("small", "catalog", 5_000, 20_000, None),
    "one-person": ("single", "panel", 1, 1_000_000, None),
    "keep-one": ("mid", "panel", 1, 500_000, 1),
    "biobank-1": ("biobank", "panel", 1, 20_000, None),
    "biobank-32": ("biobank", "panel", 32, 2_000, None),
    "biobank-rare": ("rare", "panel", 1, 20_000, None),
}
STAGES = (
    ("prepare", r"Preparation complete in ([\d.]+)(\S+)"),
    ("compute", r"Computation finished\. Total pipeline time: ([\d.]+)(\S+)"),
    ("output", r"Final output written in ([\d.]+)(\S+)"),
)
UNITS = {"ns": 1e-9, "µs": 1e-6, "ms": 1e-3, "s": 1.0}


def forget(path):
    with open(path, "rb") as f:
        os.fsync(f.fileno())
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def warm(path):
    with open(path, "rb", buffering=0) as f:
        block = bytearray(1 << 24)
        while f.readinto(block):
            pass


def run(binary, score, genotypes, keep, out):
    command = [binary, "score", score, genotypes, "--out", out]
    if keep:
        command += ["--keep", keep]
    began = time.monotonic()
    with open(out + ".log", "wb") as log:
        child = subprocess.Popen(command, stdout=log, stderr=log)
        _, status, usage = os.wait4(child.pid, 0)
        child.returncode = os.WEXITSTATUS(status) if os.WIFEXITED(status) else -os.WTERMSIG(status)
    wall = time.monotonic() - began
    text = open(out + ".log", errors="replace").read()
    if child.returncode != 0:
        raise RuntimeError(f"{command} exited {child.returncode}\n{text[-4000:]}")
    stages = {}
    for name, pattern in STAGES:
        found = re.search(pattern, text)
        if found:
            stages[name] = float(found[1]) * UNITS[found[2].rstrip(".,")]
    return wall, usage.ru_utime + usage.ru_stime, usage.ru_maxrss / 1024, stages


def same(a, b):
    return subprocess.run(["cmp", a, b]).returncode == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture")
    parser.add_argument("work")
    parser.add_argument("builds", nargs="+")
    parser.add_argument("--only")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cold", action="store_true", help="also time runs with the genotypes out of the page cache")
    args = parser.parse_args()
    builds = [build.split("=", 1) for build in args.builds]
    chosen = args.only.split(",") if args.only else list(CASES)
    os.makedirs(args.work, exist_ok=True)
    print(f"{'case':14} {'run':6} {'build':8} {'wall s':>8} {'cpu s':>8} {'peak MB':>8}  prepare / compute / output s")
    different = False
    for case in chosen:
        cohort, kind, scores, rows, kept = CASES[case]
        prefix = os.path.join(args.work, cohort)
        if not os.path.exists(prefix + ".done"):
            people, variants, low, high = COHORTS[cohort]
            subprocess.run([args.fixture, "cohort", prefix, str(people), str(variants), str(low), str(high)], check=True)
            open(prefix + ".done", "w").close()
        score = os.path.join(args.work, case + ("" if kind == "catalog" else ".tsv"))
        subprocess.run([args.fixture, kind, prefix, score, str(scores), str(rows)], check=True)
        keep = None
        if kept:
            keep = os.path.join(args.work, case + ".keep")
            with open(keep, "w") as f:
                f.writelines(f"I{p * 7 + 3}\n" for p in range(kept))
        warm(prefix + ".bed")
        reference = None
        for turn_kind, repeats in (("first", 1), ("again", args.repeats)) + ((("cold", args.repeats),) if args.cold else ()):
            measured = {name: [] for name, _ in builds}
            began = time.monotonic()
            for turn in range(repeats):
                if turn and time.monotonic() - began > 90:
                    break
                for name, binary in builds:
                    folder = os.path.join(args.work, "out", case, name)
                    os.makedirs(folder, exist_ok=True)
                    out = os.path.join(folder, f"{turn_kind}{turn}")
                    if turn_kind == "cold":
                        forget(prefix + ".bed")
                    try:
                        measured[name].append(run(binary, score, prefix, keep, out))
                    except RuntimeError as failure:
                        print(f"FAILED: {case} {turn_kind} {name}: {failure}", flush=True)
                        different = True
                        continue
                    if reference is None:
                        reference = os.path.join(args.work, "out", case, "reference")
                        os.rename(out + ".sscore", reference)
                    else:
                        if not same(out + ".sscore", reference):
                            print(f"DIFFERENT OUTPUT: {case} {turn_kind} {name}")
                            different = True
                        os.remove(out + ".sscore")
            for name, _ in builds:
                if not measured[name]:
                    continue
                walls, cpus, peaks, stages = zip(*measured[name])
                parts = " / ".join(
                    f"{statistics.median(s[stage] for s in stages):.3f}" if all(stage in s for s in stages) else "-"
                    for stage, _ in STAGES
                )
                print(
                    f"{case:14} {turn_kind:6} {name:8} {statistics.median(walls):8.3f} {statistics.median(cpus):8.2f}"
                    f" {max(peaks):8.0f}  {parts}",
                    flush=True,
                )
        shutil.rmtree(os.path.join(args.work, "out", case))
        if kind == "catalog":
            shutil.rmtree(score)
        else:
            os.remove(score)
    sys.exit(1 if different else 0)


if __name__ == "__main__":
    main()
