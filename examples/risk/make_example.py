#!/usr/bin/env python3
"""Makes up a small study for risk.py. Every person, variant and outcome is random; the seed is fixed.

    python3 make_example.py FOLDER

    panel.{bed,bim,fam}   600 people of three ancestries, to fit the principal components on
    train.{bed,bim,fam}   4,500 people with known outcomes: train.outcomes.tsv
    new.{bed,bim,fam}     4,500 other people; new.outcomes.tsv says what became of them, for check.py
    score.tsv             a polygenic score of 1,000 variants

The score predicts well in ancestry A, less in B and little in C, and its mean differs between them, as
real scores do. So one risk per score would be wrong for most people. Needs numpy.
"""
import math
import sys
from pathlib import Path

import numpy as np

PEOPLE = {"panel": 600, "train": 4500, "new": 4500}
SITES = [(str(chrom), 10000 // 22, 40_000_000) for chrom in range(1, 23)] + [("X", 500, 150_000_000), ("Y", 200, 26_000_000)]
LEVEL = np.array([-1.2, -0.9, -1.4])  # probit of the risk at an ancestry's mean score, for a woman
SLOPE = np.array([0.7, 0.45, 0.2])  # what a standard deviation of the score adds to it
MALE = 0.25
CODE = np.array([3, 2, 0, 1], dtype=np.uint8)  # .bed's two bits for 0, 1 and 2 copies of the first allele, and for no call


def write_fileset(prefix, copies, sites, names, male):
    """COPIES has a row for each site and a column for each person; 3 is a missing call."""
    codes = np.pad(CODE[copies], ((0, 0), (0, -copies.shape[1] % 4)))
    packed = codes[:, 0::4] | codes[:, 1::4] << 2 | codes[:, 2::4] << 4 | codes[:, 3::4] << 6
    Path(f"{prefix}.bed").write_bytes(b"\x6c\x1b\x01" + packed.tobytes())
    Path(f"{prefix}.bim").write_text("".join(f"{c}\t{c}:{pos}\t0\t{pos}\t{a}\t{b}\n" for c, pos, a, b in sites))
    Path(f"{prefix}.fam").write_text("".join(f"0\t{name}\t0\t0\t{2 - m}\t-9\n" for name, m in zip(names, male)))


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    sites = []
    for chrom, count, end in SITES:
        for pos in np.sort(rng.choice(end - 3_000_000, count, replace=False)) + 3_000_000:
            sites.append((chrom, int(pos), *rng.choice(list("ACGT"), 2, replace=False)))
    chroms = np.array([site[0] for site in sites])
    shared = rng.uniform(0.05, 0.95, len(sites))
    spread = np.sqrt(0.05 * shared * (1 - shared))
    frequency = np.clip(shared[:, None] + spread[:, None] * rng.normal(size=(len(sites), 3)), 0.01, 0.99)

    scored = np.sort(rng.choice(np.flatnonzero(np.char.isdigit(chroms)), 1000, replace=False))
    weight = rng.normal(0, 0.05, len(scored))
    lines = ["#genome_build=GRCh38\n", "variant_id\teffect_allele\tother_allele\tEXAMPLE\n"]
    lines += [f"{sites[i][0]}:{sites[i][1]}\t{sites[i][2]}\t{sites[i][3]}\t{w:.6f}\n" for i, w in zip(scored, weight)]
    (folder / "score.tsv").write_text("".join(lines))
    # The score's mean and standard deviation in each ancestry, from its allele frequencies.
    mean = 2 * weight @ frequency[scored]
    deviation = np.sqrt(2 * weight**2 @ (frequency[scored] * (1 - frequency[scored])))

    for group, count in PEOPLE.items():
        ancestry, male = rng.integers(0, 3, count), rng.random(count) < 0.5
        chance = frequency[:, ancestry]
        first, second = rng.random(chance.shape) < chance, rng.random(chance.shape) < chance
        one_copy = np.isin(chroms, ["X", "Y"])[:, None] & male  # which a .bed writes as two of the same allele
        copies = first.astype(np.uint8) + np.where(one_copy, first, second)
        value = weight @ copies[scored]
        copies[(rng.random(copies.shape) < 0.005) | ((chroms == "Y")[:, None] & ~male)] = 3
        names = [f"{group}{i:05d}" for i in range(count)]
        write_fileset(folder / group, copies, sites, names, male)
        if group == "panel":
            continue
        index = LEVEL[ancestry] + MALE * male + SLOPE[ancestry] * (value - mean[ancestry]) / deviation[ancestry]
        case = rng.normal(size=count) < index
        risk = [0.5 * math.erfc(-x / math.sqrt(2)) for x in index]
        header, extra = ("sample_id\tphenotype\n", [""] * count) if group == "train" else (
            "sample_id\tphenotype\tancestry\ttrue_risk\n", [f"\t{'ABC'[a]}\t{r:.6f}" for a, r in zip(ancestry, risk)])
        rows = "".join(f"{name}\t{int(c)}{more}\n" for name, c, more in zip(names, case, extra))
        (folder / f"{group}.outcomes.tsv").write_text(header + rows)


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
