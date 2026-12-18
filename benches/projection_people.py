#!/usr/bin/env python3
"""Whether new people land where a fit expects them to: makes the table of real people in map/README.md.

    python3 benches/projection_people.py                      builds this checkout first
    python3 benches/projection_people.py --new REV_OR_BINARY  not this checkout

The people are 2,492 of the 1000 Genomes Project, from 26 populations, with their calls on an Affymetrix 6.0
array. Each population is split at random into two halves. A model is fitted to one half, and to 600 people of
it, and the other half is projected onto both. Then the halves change places.

On each axis the fit says how far from zero new people land, compared with the fitted ones: its
new_person_scale. What is measured is the slope of where the new people of each population are on average on
where the fitted ones are. The fitted averages have errors of their own, which would flatten the slope, and what
these add to its denominator is taken out. The standard error is from drawing people anew within populations.

An axis counts where that error is at most .015, so that a difference of .03 can be told from none. Needs Python
3.6 or later, the net and 2 GB of disk.
"""
import argparse
import collections
import gzip
import operator
import random
import statistics
import subprocess
import tempfile
import urllib.request

import parity
from projection_accuracy import markdown, matrix, mean, table

SITE = "https://1000genomes.s3.amazonaws.com/release/20130502/"
PANEL = SITE + "integrated_call_samples_v3.20130502.ALL.panel"
ARRAY = SITE + "supporting/hd_genotype_chip/ALL.wgs.nhgri_coriell_affy_6.20140825.genotypes_has_ped.vcf.gz"
SEED = 1
FEW = 600
AXES = 20
DRAWS = 200
TELLING = 0.015
QUALITY = ("--maf", "0.01", "--geno", "0.02")
# An allele as a number, and what the sum of two is as a .bed code. A missing one makes the sum 4 or more.
ALLELES = bytes.maketrans(b"01.", bytes([0, 1, 4]))
CODES = bytes.maketrans(bytes(range(9)), bytes([0, 2, 3, 1, 1, 1, 1, 1, 1]))


# ----------------------------------------------------------------------------------- the people

def halves(have):
    """Two lists of (person, population), each population split at random. Those of one stand together."""
    with urllib.request.urlopen(PANEL) as net:
        rows = [line.split("\t") for line in net.read().decode().splitlines()[1:]]
    members = collections.defaultdict(list)
    for row in rows:
        if row[0] in have:
            members[row[1]].append(row[0])
    rng = random.Random(SEED)
    sides = [], []
    for population in sorted(members):
        people = sorted(members[population])
        rng.shuffle(people)
        for person in people:
            # The smaller side next, so that both end up with as many people.
            min(sides, key=len).append((person, population))
    return sides


def bed_row(codes):
    codes += bytes(-len(codes) % 4)
    packed = sum(int.from_bytes(codes[place::4], "little") << 2 * place for place in range(4))
    return packed.to_bytes(len(codes) // 4, "little")


def write_halves(root):
    """`0` and `1`, a fileset each, and the people of each."""
    with urllib.request.urlopen(ARRAY) as net, gzip.GzipFile(fileobj=net) as lines:
        names = next(line for line in lines if line.startswith(b"#CHROM")).decode().split()[9:]
        sides = halves(set(names))
        place = {name: at for at, name in enumerate(names)}
        picks = [operator.itemgetter(*(place[person] for person, _ in side)) for side in sides]
        beds = [open("%s/%d.bed" % (root, side), "wb") for side in range(2)]
        for bed in beds:
            bed.write(b"\x6c\x1b\x01")
        bim, before = [], None
        for line in lines:
            chrom, pos, name, first, second, _, _, _, form, calls = line.split(b"\t", 9)
            site = chrom, pos
            if not chrom.isdigit() or int(chrom) > 22 or len(first) != 1 or len(second) != 1 or site == before:
                continue
            before = site
            calls = calls.rstrip()
            if form != b"GT" or len(calls) != 4 * len(names) - 1:
                raise SystemExit("%s:%s does not have a plain genotype for everyone" % (chrom.decode(), pos.decode()))
            one, other = (int.from_bytes(calls[start::4].translate(ALLELES), "little") for start in (0, 2))
            codes = (one + other).to_bytes(len(names), "little").translate(CODES)
            for bed, pick in zip(beds, picks):
                bed.write(bed_row(bytes(pick(codes))))
            bim.append(b"\t".join([chrom, name, b"0", pos, first, second]).decode())
    for side, bed in enumerate(beds):
        bed.close()
        with open("%s/%d.bim" % (root, side), "w") as out:
            out.write("\n".join(bim) + "\n")
        with open("%s/%d.fam" % (root, side), "w") as out:
            out.writelines("0 %s 0 0 0 -9\n" % person for person, _ in sides[side])
    return sides


# ------------------------------------------------------------------------------ the measurement

def groups(people, axis):
    """The coordinates of each population's people."""
    found = collections.defaultdict(list)
    for (_, population), value in zip(people, axis):
        found[population].append(value)
    return found


def slope(fitted, new):
    """Of the new people's averages on the fitted ones', a population counting by its new people."""
    top = bottom = 0
    for population, values in fitted.items():
        here, there, size = mean(values), mean(new[population]), len(new[population])
        top += size * here * there
        bottom += size * (here * here - statistics.variance(values, here) / len(values))
    return top / bottom


def measured(fitted, new, rng):
    """The slope and its standard error."""
    def anew(sides):
        return {population: rng.choices(values, k=len(values)) for population, values in sides.items()}

    draws = [slope(anew(fitted), anew(new)) for _ in range(DRAWS)]
    return slope(fitted, new), statistics.stdev(draws)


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

        sides = write_halves(root)
        rng = random.Random(SEED)
        rows, off = [], []
        for size in (FEW, None):
            for side in range(2):
                here, there = sides[side], sides[1 - side]
                chosen = here if size is None else [here[at * len(here) // size] for at in range(size)]
                with open(root + "/keep.txt", "w") as keep:
                    keep.writelines(person + "\n" for person, _ in chosen)
                run("fit", "%d.bed" % side, "--keep", "keep.txt", "--components", str(AXES), "--out", "map", *QUALITY)
                run("project", "%d.bed" % (1 - side), "--model", "map.hwe.json", "--out", "placed")
                told = {name: float(value) for name, value in table(root + "/map.hwe_summary.tsv")
                        if name.startswith(("new_person_scale", "explained_variance_ratio"))}
                axes = zip(matrix(root + "/map.hwe_scores.bin"), matrix(root + "/placed.projection_scores.bin"))
                for number, (fitted, new) in enumerate(axes, 1):
                    expected = told.get("new_person_scale_PC%d" % number)
                    found, error = measured(groups(chosen, fitted), groups(there, new), rng)
                    counts = expected is not None and error <= TELLING
                    if counts:
                        off.append((abs(found - expected), len(chosen), side + 1, number))
                    rows.append(["{:,}".format(len(chosen)), str(side + 1), "PC%d" % number,
                                 "%.2f %%" % (100 * told["explained_variance_ratio_PC%d" % number]),
                                 "none" if expected is None else "%.3f" % expected, "%.3f" % found, "%.3f" % error,
                                 "%+.3f" % (found - expected) if counts else ""])
    markdown(["people fitted", "half", "axis", "share of the variance", "expected", "measured", "its error",
              "measured - expected"], rows)
    if not off:
        raise SystemExit("\nno axis was measured to %g" % TELLING)
    print("\n%d axes count. The largest difference is %.3f: %d people, half %d, PC%d." % ((len(off),) + max(off)))
    print("%d of them differ by more than .03." % sum(difference > 0.03 for difference, *_ in off))


if __name__ == "__main__":
    main()
