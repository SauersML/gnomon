#!/usr/bin/env python3
"""Write the fileset PREFIX.{bed,bim,fam} whose components PLINK 2 gives in data/testdata/pca.eigenvec.

240 people in four groups and 2,000 variants on chromosomes 1 to 22. Every call is present, so PLINK's
relationship matrix and the covariance of a fit are the same up to a factor. Only random.random() is
drawn from, so every Python writes the same bytes.
"""
import random
import sys

PEOPLE, VARIANTS, GROUPS, SPREAD = 240, 2_000, 4, 0.12
prefix = sys.argv[1]
draw = random.Random(20_261_216).random

with open(prefix + ".fam", "w") as fam:
    for person in range(PEOPLE):
        fam.write(f"g{person % GROUPS} p{person} 0 0 0 -9\n")

with open(prefix + ".bed", "wb") as bed, open(prefix + ".bim", "w") as bim:
    bed.write(bytes([0x6C, 0x1B, 1]))
    for variant in range(VARIANTS):
        common = 0.1 + 0.8 * draw()
        frequency = [min(max(common + SPREAD * (2 * draw() - 1), 0.02), 0.98) for _ in range(GROUPS)]
        row = bytearray((PEOPLE + 3) // 4)
        for person in range(PEOPLE):
            p = frequency[person % GROUPS]
            copies = (draw() < p) + (draw() < p)
            row[person // 4] |= (0b11, 0b10, 0b00)[copies] << 2 * (person % 4)
        bed.write(row)
        chromosome = 1 + variant * 22 // VARIANTS
        bim.write(f"{chromosome}\tv{variant}\t0\t{10_000 + 5_000 * variant}\tA\tG\n")
