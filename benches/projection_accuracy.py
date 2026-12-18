#!/usr/bin/env python3
"""How far off a projected person is: makes the tables of "How far off a person is" in map/README.md.

    python3 benches/projection_accuracy.py                      builds this checkout first
    python3 benches/projection_accuracy.py --new REV_OR_BINARY  not this checkout

The people are made up. They come from twelve populations: four far apart (FST 0.08), with three close ones
(0.006) in each. Within ten variants in a row, a haplotype mostly carries on what it had at the one before.
Some of the people make a model, and others, of the same populations, are projected onto it: once with all
of their calls, and again with a share of them missing at random. Where all calls put a person is what the
others are held to. Needs Python 3.6 or later and nothing else, and takes about a minute after the build.
"""
import argparse
import array
import math
import os
import random
import subprocess
import tempfile

import parity
import parity_data

SEED = 1
FAR, NEAR = 4, 3
POPULATIONS = FAR * NEAR
AXES = POPULATIONS - 1
FITTED, NEW, VARIANTS = 2400, 1200, 20000
FEWER = 4  # the smaller model is made of every fourth fitted person
MISSING = (0.05, 0.2, 0.6)
BLOCK, CARRY = 10, 0.8


# ---------------------------------------------------------------------- made-up genotypes

def drift(rng, share, fst):
    """The frequency of an allele in a population that has drifted this far from one where it is `share`."""
    size = (1 - fst) / fst
    return min(0.998, max(0.002, rng.betavariate(share * size, (1 - share) * size)))


def haplotype(rng, people, shares):
    """One allele of everyone, a bit each. The people of a population stand together."""
    each = people // POPULATIONS
    return sum(parity_data.bernoulli(rng, each, share) << k * each for k, share in enumerate(shares))


def write_people(root):
    """`fitted`, `new`, and `new_5`, `new_20` and so on, which lack that percentage of the calls of `new`."""
    rng = random.Random(SEED)
    lacking = [("new_%g" % (100 * share), share) for share in MISSING]
    names = ["fitted", "new"] + [name for name, _ in lacking]
    beds = {name: open("%s/%s.bed" % (root, name), "wb") for name in names}
    for bed in beds.values():
        bed.write(b"\x6c\x1b\x01")
    bim, carried = [], {}
    for v in range(VARIANTS):
        if v % BLOCK == 0:
            far = [drift(rng, start, 0.08) for start in [rng.uniform(0.05, 0.95)] for _ in range(FAR)]
            shares = [drift(rng, share, 0.006) for share in far for _ in range(NEAR)]
        for name, people in [("fitted", FITTED), ("new", NEW)]:
            for strand in range(2):
                carry = parity_data.bernoulli(rng, people, CARRY) if v % BLOCK else 0
                before = carried.get((name, strand), 0)
                carried[name, strand] = before & carry | haplotype(rng, people, shares) & ~carry
            one, other = carried[name, 0], carried[name, 1]
            low, high = one & other, one | other
            beds[name].write(parity_data.interleave(low, high, people))
        for name, share in lacking:
            gone = parity_data.bernoulli(rng, NEW, share)
            beds[name].write(parity_data.interleave(low | gone, high & ~gone, NEW))
        chrom = 1 + 22 * v // VARIANTS
        bim.append("%d\tv%d\t0\t%d\tA\tG\n" % (chrom, v, 10000 + 5000 * v))
    for name, bed in beds.items():
        bed.close()
        people = FITTED if name == "fitted" else NEW
        parity_data.write("%s/%s.bim" % (root, name), "".join(bim))
        parity_data.write("%s/%s.fam" % (root, name), "".join("0 %s%d 0 0 0 -9\n" % (name[0], i) for i in range(people)))
    parity_data.write(root + "/fewer.txt", "".join("f%d\n" % i for i in range(0, FITTED, FEWER)))


# ------------------------------------------------------------------------ what gnomon wrote

def matrix(path):
    """The coordinates in a matrix file, a list for each axis."""
    with open(path, "rb") as data:
        blob = data.read()
    rows, columns = parity.matrix_shape(blob)
    values = array.array("d")
    values.frombytes(blob[32:32 + 8 * rows * columns])
    return [values[rows * c:rows * (c + 1)].tolist() for c in range(columns)]


def table(path):
    with open(path) as lines:
        return [line.rstrip("\n").split("\t") for line in lines][1:]


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def root_mean_square(values):
    return math.sqrt(mean(x * x for x in values))


def populations(values):
    """The values of each population's people."""
    each = len(values) // POPULATIONS
    return [values[k * each:(k + 1) * each] for k in range(POPULATIONS)]


def centres(axes):
    """Where the people of each population are on average, a list for each axis."""
    return [[mean(people) for people in populations(axis)] for axis in axes]


def slope(of, on):
    return sum(x * y for x, y in zip(of, on)) / sum(y * y for y in on)


def at_home(axes, places):
    """The share of people who are nearest to their own population among `places`."""
    people = len(axes[0])
    home = 0
    for i in range(people):
        far = [sum((axis[i] - place[k]) ** 2 for axis, place in zip(axes, places)) for k in range(POPULATIONS)]
        home += far.index(min(far)) == i * POPULATIONS // people
    return home / people


def expected_scale(summary, people):
    """What the fit says of each axis: its share of the variance, and the scale of new people on it."""
    told = {name: value for name, value in table(summary)}
    variances = [float(told["explained_variance_PC%d" % (j + 1)]) for j in range(AXES)]
    total = float(told["total_variance"])
    noise = (total - sum(variances)) / (people - 1 - AXES)
    return [(value / total, 1 - noise / value) for value in variances]


# --------------------------------------------------------------------------------- the tables

def markdown(head, rows):
    print("\n| " + " | ".join(head) + " |\n|" + "---:|" * len(head))
    for row in rows:
        print("| " + " | ".join(row) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new", default=".", metavar="REV_OR_BINARY", help="the gnomon to run [default: this checkout]")
    options = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        gnomon = parity.binary("new", options.new, "release", root)

        def run(*words):
            done = subprocess.run((gnomon,) + words, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  universal_newlines=True)
            if done.returncode:
                raise SystemExit("gnomon %s failed:\n%s" % (" ".join(words), done.stdout))

        write_people(root)
        run("fit", "fitted.bed", "--components", str(AXES), "--out", "many")
        run("fit", "fitted.bed", "--components", str(AXES), "--keep", "fewer.txt", "--out", "few")

        def project(people, model):
            run("project", people + ".bed", "--model", model + ".hwe.json", "--out", "placed")
            noise = sorted(float(row[3]) for row in table(root + "/placed.projection_scores.quality.tsv"))
            return matrix(root + "/placed.projection_scores.bin"), noise[len(noise) // 2]

        whole, noise = project("new", "many")
        places = centres(matrix(root + "/many.hwe_scores.bin"))
        spread = [root_mean_square(x - mean(people) for people in populations(axis) for x in people) for axis in whole]
        rows = [["0 %", "0", "0", "1.000", "%.2f" % noise, "%.1f %%" % (100 * at_home(whole, places))]]
        for share in MISSING:
            axes, noise = project("new_%g" % (100 * share), "many")
            moved = root_mean_square(root_mean_square(x - y for x, y in zip(axis, full)) / size
                                     for axis, full, size in zip(axes, whole, spread))
            rows.append(["%g %%" % (100 * share), "%.2f" % moved, "%.2f" % math.sqrt(share / (1 - share)),
                         "%.3f" % mean(slope(axis, full) for axis, full in zip(axes, whole)),
                         "%.2f" % noise, "%.1f %%" % (100 * at_home(axes, places))])
        markdown(["calls missing", "moved by", "if no sites were linked", "slope", "`noise_factor`", "own population nearest"], rows)

        rows = []
        for model, people in [("few", FITTED // FEWER), ("many", FITTED)]:
            fitted = centres(matrix("%s/%s.hwe_scores.bin" % (root, model)))
            found = centres(project("new", model)[0])
            told = expected_scale("%s/%s.hwe_summary.tsv" % (root, model), people)
            for first, end in [(0, FAR - 1), (FAR - 1, AXES)]:
                axes = range(first, end)
                rows.append(["{:,}".format(people), "PC%d to PC%d" % (first + 1, end),
                             "%.2f %%" % (100 * mean(told[j][0] for j in axes)),
                             "%.2f" % mean(slope(found[j], fitted[j]) for j in axes),
                             "%.2f" % mean(told[j][1] for j in axes)])
        markdown(["people fitted", "axes", "variance of each", "scale of new people", "`1 - noise/variance`"], rows)


if __name__ == "__main__":
    main()
