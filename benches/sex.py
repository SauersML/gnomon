#!/usr/bin/env python3
"""How often `gnomon sex` is right on two arrays: makes the counts in terms/README.md and terms/sex_call.rs.

    python3 benches/sex.py                      builds this checkout first
    python3 benches/sex.py --new REV_OR_BINARY  not this checkout

The people are those of the 1000 Genomes Project, and the sex recorded for them is taken to be true. Each
array is read whole, and thinned to what a smaller one might hold: X and Y variants drawn at random, or
neighbouring X variants beside the whole Y. Each of these files is read with its Y and without. Needs
Python 3.6 or later, the net and 2 GB of disk.
"""
import argparse
import csv
import gzip
import random
import subprocess
import tempfile
import urllib.request

import parity

SITE = "https://1000genomes.s3.amazonaws.com/"
PEOPLE = SITE + "technical/working/20130606_sample_info/20130606_g1k.ped"
CHIPS = SITE + "release/20130502/supporting/hd_genotype_chip/"
ARRAYS = [  # and which share of the autosomal variants is kept: one in this many
    ("Affymetrix 6.0", CHIPS + "ALL.wgs.nhgri_coriell_affy_6.20140825.genotypes_has_ped.vcf.gz", 400),
    ("Omni 2.5", CHIPS + "ALL.chip.omni_broad_sanger_combined.20140818.snps.genotypes.vcf.gz", 1000),
]
SEX_CHROMOSOMES = {"X", "Y", "XY", "23", "24", "25"}
BODY = {"X": (2699521, 154931043), "Y": (2649521, 59034049)}  # GRCh37 without the pseudoautosomal regions
DRAWN = [3, 3, 5, 5, 10, 10, 20, 20, 50, 50, 100, 300]
NEIGHBOURS = [50, 200, 1000]
NEIGHBOURS_FROM = 30000000


def recorded_sex():
    with urllib.request.urlopen(PEOPLE) as net:
        rows = [line.split("\t") for line in net.read().decode().splitlines()]
    return {row[1]: {"1": "male", "2": "female"}[row[4]] for row in rows if row[4] in ("1", "2")}


def keep(url, every, path):
    """Writes the header, the X, the Y and a share of the autosomes of an array. Returns the length of the
    header, and (start, length, chromosome, position) of each record."""
    records, autosomal, header = [], 0, 0
    with urllib.request.urlopen(url) as net, gzip.GzipFile(fileobj=net) as lines, open(path, "wb") as kept:
        for line in lines:
            if line.startswith(b"#"):
                header += kept.write(line)
                continue
            chromosome, position = line.split(b"\t", 2)[:2]
            chromosome = chromosome.decode().replace("chr", "", 1)
            if chromosome not in SEX_CHROMOSOMES:
                if not chromosome.isdigit() or int(chromosome) > 22:
                    continue
                autosomal += 1
                if autosomal % every:
                    continue
            records.append((kept.tell(), len(line), chromosome, int(position)))
            kept.write(line)
    return header, records


def thinned(records):
    """(what a file holds, its records) for the whole array and each smaller one."""
    body = {name: [record for record in records if record[2] == name and first <= record[3] <= last]
            for name, (first, last) in BODY.items()}
    rest = [record for record in records if record[2] not in BODY]
    yield "everything", records
    for seed, count in enumerate(DRAWN):
        rng = random.Random(seed)
        drawn = [record for name in "XY" for record in sorted(body[name], key=lambda _: rng.random())[:count]]
        yield "%d X and %d Y" % (count, count), sorted(rest + drawn)
    for count in NEIGHBOURS:
        near = [record for record in body["X"] if record[3] >= NEIGHBOURS_FROM][:count]
        yield "%d neighbours on X, all Y" % count, sorted(rest + near + body["Y"])


def write(source, header, records, path):
    with open(source, "rb") as whole, open(path, "wb") as out:
        out.write(whole.read(header))
        for start, length, _, _ in records:
            whole.seek(start)
            out.write(whole.read(length))


def read_sex(gnomon, path, truth):
    """The rows of `gnomon sex`, by the recorded sex."""
    done = subprocess.run([gnomon, "sex", path, "--out", path], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True)
    if done.returncode:
        raise SystemExit("gnomon sex failed:\n" + done.stdout)
    people = {"male": [], "female": []}
    with open(path + ".sex.tsv") as table:
        for row in csv.DictReader(table, delimiter="\t"):
            if row["IID"] in truth:
                people[truth[row["IID"]]].append(row)
    return people


def number(rows, column, value):
    return sum(row[column] == value for row in rows)


def within(rows, column, share):
    """The value that this share of the people do not exceed."""
    values = sorted(float(row[column]) for row in rows if row[column] != "NA")
    return values[max(0, round(share * len(values)) - 1)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--new", default=".", metavar="REV_OR_BINARY", help="the gnomon to run [default: this checkout]")
    options = parser.parse_args()
    truth = recorded_sex()
    with tempfile.TemporaryDirectory() as root:
        gnomon = parity.binary("new", options.new, "release", root)
        for array, url, every in ARRAYS:
            header, records = keep(url, every, root + "/array.vcf")
            calls = wrong = unknown = 0
            notes = []
            print("\n%s\n\n| variants on X and Y | Y | men called male | female | unknown | women called female | male | unknown |" % array)
            print("| --- | --- |" + " ---: |" * 6)
            for name, chosen in thinned(records):
                for with_y in (True, False):
                    write(root + "/array.vcf", header, [record for record in chosen if with_y or record[2] != "Y"],
                          root + "/thin.vcf")
                    people = read_sex(gnomon, root + "/thin.vcf", truth)
                    men, women = people["male"], people["female"]
                    counts = [number(rows, "Sex", sex) for rows, right, other in
                              [(men, "male", "female"), (women, "female", "male")] for sex in (right, other, "unknown")]
                    print("| %s | %s | %s |" % (name, "read" if with_y else "left out", " | ".join(map(str, counts))), flush=True)
                    calls += sum(counts)
                    wrong += counts[1] + counts[4]
                    unknown += counts[2] + counts[5]
                    if name == "everything" and with_y:
                        notes += ["{:,} men and {:,} women.".format(len(men), len(women)),
                                  "Men without a Y: %d." % number(men, "Y_Chromosome", "absent"),
                                  "X_AutoHet_Ratio: 99.7 %% of men up to %.3f, 99 %% of women from %.3f."
                                  % (within(men, "X_AutoHet_Ratio", 0.997), within(women, "X_AutoHet_Ratio", 0.01)),
                                  "Y_Density: women up to %.3f, 99 %% of men from %.3f."
                                  % (within(women, "Y_Density", 1), within(men, "Y_Density", 0.01))]
                    elif name == "everything":
                        notes.append("Women called male without the Y: %d." % counts[4])
            print("\n" + "\n".join(notes))
            print("Of {:,} calls {:,} are wrong and {:,} unknown.".format(calls, wrong, unknown), flush=True)


if __name__ == "__main__":
    main()
