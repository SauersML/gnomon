#!/usr/bin/env python3
"""Time `gnomon-calibrate train` on fixed synthetic tables and compare the builds' predictions.

    calibrate_speed.py WORKDIR NAME=BINARY [NAME=BINARY ...] [--cases a,b] [--rounds N] [--timeout S]

Each case is fitted by every build in turn, `--rounds` times, so slow drift of the machine falls on
all of them. A line gives the wall time, the processor time, the peak memory and how the fit ended;
the last lines give the largest difference between the builds' predictions on the training rows.
Rows come from a fixed seed, so a case is the same table everywhere. Standard library only.
Every BINARY must be a file called gnomon-calibrate: gnomon picks its mode from the program's name.
"""

import argparse
import math
import os
import random
import statistics
import subprocess
import sys
import threading
import time

NORMAL = statistics.NormalDist()


def write_table(path, header, rows):
    """`rows` with the `sample_id` column that `infer` needs in front."""
    with open(path, "w") as out:
        out.write("\t".join(["sample_id", *header]) + "\n")
        for person, row in enumerate(rows):
            out.write("\t".join([f"p{person}", *map(repr, row)]) + "\n")


def ancestry(rng, pcs, scales):
    """One person's PCs: a cluster centre plus spread, column `j` with standard deviation `scales[j]`."""
    centre = random.Random(rng.randrange(5))
    return [scale * (0.9 * centre.gauss(0, 1) + 0.45 * rng.gauss(0, 1)) for scale in scales[:pcs]]


def skewed_64(path):
    """The table of `binary_train_anchors_on_the_training_score_law_and_replays_single_rows` (#2405)."""
    n = 64
    scores = [math.exp((i + 0.5) / n * 2.5) - 4.0 for i in range(n)]
    signal = [0.6 * scores[i] + 1.3 * math.sin(i * 2.3) for i in range(n)]
    median = sorted(signal)[n // 2]
    write_table(
        path,
        ["phenotype", "score", "sex"],
        [[float(signal[i] > median), scores[i], float(i % 2)] for i in range(n)],
    )


def binary(n, pcs, prevalence=0.4, raw=False):
    """A probit phenotype whose score effect varies with ancestry. `raw` records the score and the PCs
    in the units of #2402: a score with standard deviation 4.5e-4 beside PCs of up to 99."""

    def make(path):
        rng = random.Random(f"binary {n} {pcs} {raw}")
        scales = [98.7, 82.2, 54.4, 29.4, 4.9, 35.2] + [20.0] * 10 if raw else [1.0] * 16
        rows = []
        for _ in range(n):
            pc = ancestry(rng, pcs, scales)
            unit = [value / scale for value, scale in zip(pc, scales)]
            shift, tilt = (unit[0], unit[1]) if pcs > 1 else (0.0, 0.0)
            z, sex = rng.gauss(0, 1), float(rng.random() < 0.45)
            slope = 0.55 * math.exp(0.25 * tilt)
            index = NORMAL.inv_cdf(prevalence) + 0.2 * (sex - 0.45) + 0.3 * shift
            event = rng.gauss(0, 1) < index * math.sqrt(1 + slope * slope) + slope * z
            rows.append([float(event), -7.55e-4 + 4.51e-4 * z if raw else z, sex, *pc])
        write_table(path, ["phenotype", "score", "sex", *(f"PC{j + 1}" for j in range(pcs))], rows)

    return make


def continuous(n, pcs):
    """A continuous phenotype whose mean and spread follow the score, sex and ancestry."""

    def make(path):
        rng = random.Random(f"continuous {n} {pcs}")
        rows = []
        for _ in range(n):
            pc = ancestry(rng, pcs, [1.0] * 16)
            z, sex = rng.gauss(0, 1), float(rng.random() < 0.45)
            mean = 2.0 + 0.7 * z + 0.3 * sex + 0.4 * math.tanh(pc[0])
            rows.append([mean + 0.5 * math.exp(0.15 * z) * rng.gauss(0, 1), z, sex, *pc])
        write_table(path, ["phenotype", "score", "sex", *(f"PC{j + 1}" for j in range(pcs))], rows)

    return make


def survival(n, pcs, target_median, competing_median):
    """People seen from a random age for up to 12 years, with a target and a competing event. Each
    cause has exp(-H(t)) = Phi(-eta(t)), the law calibrate fits; a later median age is a rarer event."""

    def make(path):
        rng = random.Random(f"survival {n} {pcs}")
        rows = []
        for _ in range(n):
            pc, z = ancestry(rng, pcs, [1.0] * 16), rng.gauss(0, 1)
            sex, entry = float(rng.random() < 0.45), rng.uniform(35, 70)
            shift = pc[0] if pcs else 0.0
            ages = []
            for slope, steepness, median in [(0.5, 2.2, target_median), (0.1, 4.0, competing_median)]:
                scale, context = math.sqrt(1 + slope * slope), 0.15 * sex + 0.1 * shift

                def survived(age):
                    eta = scale * (steepness * math.log(age / median) + context) + slope * z
                    return NORMAL.cdf(-eta)

                quantile = survived(entry) * (1.0 - rng.random())
                if quantile <= 0.0:
                    ages.append(entry + 0.01)
                    continue
                eta = -NORMAL.inv_cdf(quantile)
                log_ratio = ((eta - slope * z) / scale - context) / steepness
                ages.append(max(entry + 0.01, median * math.exp(log_ratio)))
            leave = entry + rng.uniform(2, 12)
            leave = min(leave, *ages)
            rows.append([entry, leave, int(ages[0] == leave), int(ages[1] == leave), z, sex, *pc])
        header = ["age_entry", "age_exit", "event_target", "event_competing", "pgs", "sex"]
        write_table(path, header + [f"PC{j + 1}" for j in range(pcs)], rows)

    return make


# name: (number of PCs, table maker)
CASES = {
    "skewed64": (0, skewed_64),
    "bin50": (0, binary(50, 0)),
    "bin200": (0, binary(200, 0)),
    "bin200pc2": (2, binary(200, 2)),
    "bin2000": (0, binary(2_000, 0)),
    "bin2000pc2": (2, binary(2_000, 2)),
    "bin2000pc6": (6, binary(2_000, 6)),
    "bin20000pc6": (6, binary(20_000, 6)),
    "raw200pc6": (6, binary(200, 6, 0.195, raw=True)),
    "raw200pc16": (16, binary(200, 16, 0.195, raw=True)),
    "raw10000pc6": (6, binary(10_000, 6, 0.18, raw=True)),
    "gauss500pc2": (2, continuous(500, 2)),
    "gauss2000pc6": (6, continuous(2_000, 6)),
    "surv500": (0, survival(500, 0, 95, 88)),
    "surv2000pc6": (6, survival(2_000, 6, 95, 88)),
    "surv20000pc6": (6, survival(20_000, 6, 105, 115)),
    "surv195780pc6": (6, survival(195_780, 6, 105, 115)),
}


def timed(command, directory, log, timeout):
    """Wall and processor seconds, peak memory in GiB, and the exit code or 'timeout'."""
    start = time.monotonic()
    with open(log, "w") as out:
        process = subprocess.Popen(command, cwd=directory, stdout=out, stderr=subprocess.STDOUT)
        stop = threading.Timer(timeout, process.kill)
        stop.start()
        _, status, usage = os.wait4(process.pid, 0)
        stop.cancel()
    wall = time.monotonic() - start
    process.returncode = os.waitstatus_to_exitcode(status)
    ended = "timeout" if wall >= timeout else process.returncode
    # Linux reports the peak in KiB.
    return wall, usage.ru_utime + usage.ru_stime, usage.ru_maxrss / 2**20, ended


def predictions(path):
    """The numeric columns of a prediction table, by name."""
    with open(path) as lines:
        header = next(lines).rstrip("\n").split("\t")
        columns = list(zip(*(line.rstrip("\n").split("\t") for line in lines)))
    return {
        name: [float(value) for value in column]
        for name, column in zip(header, columns)
        if name != "sample_id" and "NA" not in column
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("workdir")
    parser.add_argument("builds", nargs="+", metavar="NAME=BINARY")
    parser.add_argument("--cases", default="skewed64,bin50,bin200,raw200pc6,surv500")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()
    builds = dict(build.split("=", 1) for build in args.builds)
    print("case\tround\tbuild\ttrain_s\tcpu_s\tpeak_gib\tended\tinfer_s", flush=True)
    for case in args.cases.split(","):
        pcs, make = CASES[case]
        table = os.path.abspath(os.path.join(args.workdir, f"{case}.tsv"))
        make(table)
        results = {}
        for turn in range(args.rounds):
            for name, binary_path in builds.items():
                directory = os.path.join(args.workdir, f"{case}.{name}.{turn}")
                os.makedirs(directory)
                log = os.path.join(directory, "train.log")
                train = [os.path.abspath(binary_path), "train", table, "--num-pcs", str(pcs)]
                wall, cpu, peak, ended = timed(train, directory, log, args.timeout)
                infer_wall = float("nan")
                if ended == 0:
                    infer = [os.path.abspath(binary_path), "infer", table, "--model", "model.json"]
                    log = os.path.join(directory, "infer.log")
                    infer_wall, _, _, ended = timed(infer, directory, log, args.timeout)
                    if ended == 0:
                        ended = "ok"
                        results[name] = predictions(os.path.join(directory, "predictions.tsv"))
                    else:
                        ended = f"infer: {ended}"
                print(
                    f"{case}\t{turn}\t{name}\t{wall:.2f}\t{cpu:.1f}\t{peak:.2f}\t{ended}\t{infer_wall:.2f}",
                    flush=True,
                )
                if ended != "ok":
                    with open(log, errors="replace") as lines:
                        reason = [line.strip() for line in lines if "rror" in line][-1:]
                    print(f"#   {reason[0][:600] if reason else 'no error line'}", flush=True)
        first, *others = [name for name in builds if name in results] or [None]
        for name in others:
            for column in results[first].keys() & results[name].keys():
                gap = max(abs(a - b) for a, b in zip(results[first][column], results[name][column]))
                print(f"#   {case}: {name} against {first}, largest difference in {column}: {gap:.3e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
