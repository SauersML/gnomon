"""How far the fit of a continuous phenotype by `gnomon` is from the true mean, also where no sum of terms follows it.

    python sims/continuous_fits.py path/to/gnomon [--people 500 2000 8000] [--draws 3]
                                                  [--jobs 4] [--threads 4] [--limit 600]

The true mean depends on one index, 0.7 score + 0.3 sex + 0.7 tanh(PC1), in one of three ways. `additive` is the
index itself, which the model can follow. `level` levels off at both ends and `jump` rises steeply in the middle, in
all terms together. The noise has a standard deviation of 0.5 exp(0.15 score). The 5,000 new people of a table are
split into tenths by their true mean; "worst tenth" is the average error of the tenth that is furthest off. Every
table comes from a fixed seed. Needs numpy and scipy.
"""
import argparse
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from survival_fits import NEW_PEOPLE, people, reason, run, write

SHAPES = {
    "additive": lambda index: index,
    "level": lambda index: 1.5 * np.tanh(1.2 * index),
    "jump": lambda index: 0.3 * index + 1.2 * np.tanh(4 * index),
}


def table(n, shape, rng):
    pcs, sex, score, _ = people(n, rng)
    mean = 2 + SHAPES[shape](0.7 * score + 0.3 * sex + 0.7 * np.tanh(pcs[:, 0]))
    return dict(score=score, sex=sex, PC1=pcs[:, 0], PC2=pcs[:, 1]), mean


def case(args, work, n, shape, draw):
    """(signed error of the worst tenth or None, the line to print)"""
    rng, folder = np.random.default_rng([draw, n]), os.path.join(work, f"{n}-{shape}-{draw}")
    os.makedirs(folder)
    columns, mean = table(n, shape, rng)
    phenotype = mean + 0.5 * np.exp(0.15 * columns["score"]) * rng.normal(size=n)
    write(f"{folder}/train.tsv", phenotype=phenotype, **columns)
    columns, mean = table(NEW_PEOPLE, shape, rng)
    write(f"{folder}/new.tsv", sample_id=range(NEW_PEOPLE), **columns)

    line = f"{n:6} {shape:8} {draw:4}  "
    text, trained, seconds = run(args.binary, folder, args.limit, "train", "train.tsv", "--num-pcs", "2",
                                 threads=args.threads)
    if trained:
        text, trained, _ = run(args.binary, folder, args.limit, "infer", "new.tsv", "--model", "model.json",
                               threads=args.threads)
    if not trained:
        return None, line + "FAILED: " + (reason(text, "\nError: ") if "\nError: " in text else text[-150:])
    with open(f"{folder}/predictions.tsv") as file:
        header, *rows = [row.rstrip("\n").split("\t") for row in file]
    error = np.array([float(row[header.index("prediction")]) for row in rows]) - mean
    tenths = [part.mean() for part in np.array_split(error[np.argsort(mean)], 10)]
    worst = max(tenths, key=abs)
    return worst, line + f"{seconds:5.0f} s  error {np.sqrt(np.mean(error**2)):.4f}  worst tenth {worst:+.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("binary", type=os.path.abspath)
    parser.add_argument("--people", type=int, nargs="+", default=(500, 2000, 8000))
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=4, help="tables at a time")
    parser.add_argument("--threads", type=int, default=4, help="for each table")
    parser.add_argument("--limit", type=float, default=600, help="seconds for one training")
    args = parser.parse_args()
    work = tempfile.mkdtemp(prefix="continuous_fits_", dir=".")
    print(f"tables: {work}\npeople shape    draw")
    cases = [(n, shape, draw) for shape in SHAPES for n in args.people for draw in range(1, args.draws + 1)]
    worst = {shape: [] for shape in SHAPES}
    with ThreadPoolExecutor(args.jobs) as pool:
        for (_, shape, _), (off, line) in zip(cases, pool.map(lambda c: case(args, os.path.abspath(work), *c), cases)):
            worst[shape].append(off)
            print(line, flush=True)
    for shape, found in worst.items():
        off = [abs(value) for value in found if value is not None]
        print(f"{shape}: {len(off)} of {len(found)} tables fitted"
              + (f", worst tenth off by {min(off):.2f} to {max(off):.2f}" if off else ""))


if __name__ == "__main__":
    main()
