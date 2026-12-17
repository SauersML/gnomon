"""interval_coverage.py PEOPLE PCS FIRST LAST NAME=PROGRAM...: do the 95 % intervals of a yes-or-no trait hold the truth?

Simulates one table for each seed from FIRST to LAST, with a probit model whose probabilities are known, trains
every program on it and counts how often the interval of a person holds that person's true probability. A plain
probit regression with the same columns, and the usual interval around its linear predictor, is the yardstick.
With 64 people the score is as skewed as in the harness's table `skewed`, which seed 0 trains as it is.
"""
import math
import os
import random
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, "benches")
import parity_data

people, pcs, first, last = map(int, sys.argv[1:5])
programs = dict(a.split("=", 1) for a in sys.argv[5:])
cdf = np.vectorize(lambda x: 0.5 * math.erfc(-x / math.sqrt(2)))


def probit(x, y):
    """Coefficients and covariance of a probit regression by Fisher scoring."""
    x = np.column_stack([np.ones(len(y)), x])
    b = np.zeros(x.shape[1])
    for _ in range(100):
        eta = np.clip(x @ b, -7, 7)
        p, d = cdf(eta), np.exp(-eta ** 2 / 2) / math.sqrt(2 * math.pi)
        w = d ** 2 / (p * (1 - p))
        information = x.T @ (x * w[:, None])
        step = np.linalg.solve(information, x.T @ (d * (y - p) / (p * (1 - p))))
        b = b + step
        if np.abs(step).max() < 1e-10:
            break
    eta = x @ b
    se = np.sqrt(np.einsum("ij,jk,ik->i", x, np.linalg.inv(information), x))
    return cdf(eta), cdf(eta - 1.959964 * se), cdf(eta + 1.959964 * se)


def train(program, folder, rows, columns):
    os.makedirs(folder)
    with open(folder + "/t.tsv", "w") as out:
        out.write("\t".join(["phenotype"] + columns) + "\n" + "".join("\t".join(map(repr, r)) + "\n" for r in rows))
    with open(folder + "/p.tsv", "w") as out:
        out.write("\t".join(["sample_id"] + columns) + "\n")
        out.write("".join("\t".join(["T%05d" % i] + [repr(v) for v in r[1:]]) + "\n" for i, r in enumerate(rows)))
    start = time.time()
    for command in (["train", "t.tsv", "--num-pcs", str(pcs)], ["infer", "p.tsv", "--model", "model.json"]):
        try:
            run = subprocess.run([program] + command, cwd=folder, capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            return "not finished after 600 s", time.time() - start
        if run.returncode:
            return (run.stderr.strip().split("\n") or ["?"])[-1][:200], time.time() - start
    lines = [l.rstrip("\n").split("\t") for l in open(folder + "/predictions.tsv")]
    at = [lines[0].index(c) for c in ("prediction", "probability_lower_95", "probability_upper_95")]
    assert [l[0] for l in lines[1:]] == ["T%05d" % i for i in range(len(rows))]
    return np.array([[float(l[i]) for i in at] for l in lines[1:]]).T, time.time() - start


found = {name: [] for name in [*programs, "probit"]}
for seed in range(first, last + 1):
    rng = random.Random(1000 + seed)
    truth, rows = None, []
    if seed == 0:
        os.makedirs("work/hard", exist_ok=True)
        parity_data.hard_calibration("work/hard", random.Random(1))
        lines = open("work/hard/skewed.tsv").read().split("\n")[1:-1]
        rows = [[int(l.split("\t")[0]), float(l.split("\t")[1]), int(l.split("\t")[2])] for l in lines]
    else:
        truth = []
        raw = [math.exp((i + 0.5) / people * 2.5) - 4.0 if people == 64 else rng.gauss(0, 1) for i in range(people)]
        mean, sd = np.mean(raw), np.std(raw)
        for i in range(people):
            sex, pc = rng.randint(0, 1), [rng.gauss(0, 1) for _ in range(pcs)]
            index = -0.1 + 0.2 * sex + 0.6 * (raw[i] - mean) / sd + (0.3 * pc[0] if pcs else 0)
            truth.append(float(cdf(index)))
            rows.append([int(rng.gauss(0, 1) < index), raw[i], sex] + pc)
    columns = ["score", "sex"] + ["PC%d" % (i + 1) for i in range(pcs)]
    results = {name: train(os.path.abspath(p), "work/%s/%d" % (name, seed), rows, columns) for name, p in programs.items()}
    table = np.array(rows, float)
    results["probit"] = np.array(probit(table[:, 1:], table[:, 0])), 0.0
    for name, (values, seconds) in results.items():
        if isinstance(values, str):
            print("seed %d %-6s NO MODEL after %.0f s: %s" % (seed, name, seconds, values), flush=True)
            found[name].append(None)
            continue
        p, low, high = values
        text = "seed %d %-6s %6.1f s, mean width %.3f" % (seed, name, seconds, (high - low).mean())
        if truth is not None:
            inside = (low <= truth) & (truth <= high)
            text += ", holds the truth for %.3f, error %.3f" % (inside.mean(), math.sqrt(((p - truth) ** 2).mean()))
            found[name].append((inside.mean(), (high - low).mean(), math.sqrt(((p - truth) ** 2).mean()), (truth < low).mean(), (truth > high).mean()))
        print(text, flush=True)
    if seed == 0:
        print("the harness's table: phenotype, score, then prediction [lower, upper] of " + ", ".join(results))
        for i in range(0, people, 4):
            print("  %d %7.3f " % (rows[i][0], rows[i][1]) + "  ".join(
                "%.3f [%.3f, %.3f]" % tuple(v[:, i]) if not isinstance(v, str) else "none" for v, _ in results.values()))
print("=== %d people, %d PCs, seeds %d to %d: share of true values inside the 95 %% interval" % (people, pcs, max(first, 1), last))
for name, some in found.items():
    good = np.array([s for s in some if s])
    if len(good):
        print("COVER %-6s tables %d, without a model %d, inside %.3f (standard error %.3f), width %.3f, error %.3f, truth below %.3f, above %.3f" % (
            name, len(good), sum(s is None for s in some), good[:, 0].mean(), good[:, 0].std(ddof=1) / math.sqrt(len(good)), *good[:, 1:].mean(0)))
