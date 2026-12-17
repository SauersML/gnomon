#!/usr/bin/env python3
"""Build gnomon, run it on synthetic data, and check every result against something independent.

    python3 benches/parity.py --size small         this checkout; correctness only, a few minutes
    python3 benches/parity.py                      and larger data, with time and memory
    python3 benches/parity.py --old REV_OR_BINARY  the same, next to another version
    python3 benches/parity.py --new REV_OR_BINARY  not this checkout
    python3 benches/parity.py --only 'score.*bcf'  some cases
    python3 benches/parity.py --size huge          500,000 people
    python3 benches/parity.py --list               the cases
    python3 benches/parity.py --compare A.sscore B.sscore    two outputs you already have

Scores must equal the exact answers that parity_data.py works out, and agree with plink2. So must the PCs
of some small fits, with --ld and --markers too, as far as the solver promises. Other
results are held to plink2, to what the data was made from, or to another run that must give the same:
another format, one thread, one person alone. Projections must be the least squares over the calls of
each person, worked out again here from the model file. Nothing excuses a case. The exit code is 1 if one fails.
A case is "right" only if something independent checked it. One that nothing checks has only "ran".

With --old, the report also has that version's time and memory, and names the results that changed. A
change fails only where nothing independent checks the case.

Times are measured one program at a time on the same processors, in the order old, new, plink2, plink2,
new, old, and so on. The report has the processor type, the median and every single time.

When you change the command line or an output file, change COMMANDS or OUTPUTS in the same commit, and
put the old form in OLD_WORDS or OLD_OUTPUTS. An input that must be refused is a case with
refuses=True. Needs Python 3.6 or later and nothing else; plink2 is downloaded on Linux when it is not
on PATH, and so are three score files of the PGS Catalog. Without them their cases have "not run".
"""
import argparse
import array
import filecmp
import gzip
import hashlib
import itertools
import json
import math
import operator
import os
import platform
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile

import parity_data

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# ------------------------------------------------------------------ what the program is told

COMMANDS = {
    "score": "score {score} {geno} --build 38 --out out",
    "fit": "fit {geno} --build 38",
    "project": "project {geno} --build 38",
    "terms": "sex {geno} --build 38 --out out",
    "all": "all {score} {geno} --build 38 --out out",
    "train": "train {table} --num-pcs {pcs}",
    "infer": "infer {table} --model model.json",
}
OLD_WORDS = {"sex": "terms --sex", "--sites-window": "--sites_window", "--bp-window": "--bp_window"}  # of a command line, that the --old version spells differently: this version's word -> the old one's

# Where each command leaves its results, relative to its working directory. {stem} is the genotype
# path without its format's extension.
OUTPUTS = {
    "score": {"scores": "out.sscore"},
    "fit": {"pcs": "{stem}.hwe_scores.bin", "variance": "{stem}.hwe_summary.tsv"},
    "project": {"pcs": "{stem}.projection_scores.bin", "quality": "{stem}.projection_scores.quality.tsv"},
    "terms": {"sex": "out.sex.tsv"},
    "all": {"scores": "out.sscore", "pcs": "out.projection_scores.bin", "quality": "out.projection_scores.quality.tsv", "sex": "out.sex.tsv"},
    "infer": {"predictions": "predictions.tsv"},
}
OLD_OUTPUTS = {command: {kind: path for kind, path in OUTPUTS[command].items() if kind != "quality"} for command in ("project", "all")}

# Largest difference from the old version that is not a change, relative to the largest magnitude in the column.
TOLERANCE = {"scores": 0.0, "unmatched": 0.0, "blocks": 0.0, "pcs": 1e-6, "quality": 6e-5, "variance": 1e-6, "sex": 1e-9,
             "predictions": 1e-4}
PERCENT_TOLERANCE = 2e-7  # of a percentage, which is worked out and printed in single precision
ALONE_TOLERANCE = 1e-12  # for PCs, with other people in the file or in another format
LEAST_SQUARES_TOLERANCE = 1e-9  # for projected PCs, against the least squares worked out here
PLINK2_TOLERANCE = 2e-5  # plink2 prints six significant digits
DOSAGE_TOLERANCE = 5e-4  # and stores dosages in steps of 1/16384
MODEL_TOLERANCE = 0.5  # typical error of a prediction, as a share of how much the true risks vary
AXIS_TOLERANCE = 1e-8  # share of a PC's variance off the true axis; the solver stops at a residual of 1e-6
PCA_TOLERANCE = 1e-3  # share of a PC's variance outside the space of plink2's PCs; plink2's solver is approximate

# ------------------------------------------------------------------ the cases


class Case(object):
    def __init__(self, name, size, steps, then=(), extra=None, plink2=None, refuses=None, like=None, threads=None,
                 truth=None, says=(), limits=(None, 0), files=()):
        self.name, self.size, self.steps = name, size, steps  # steps: (command, values, flags); the last is timed
        self.then = list(then)        # steps after the timed one, to turn what it wrote into something to compare
        self.like = like              # steps that must give the same people the same result
        self.threads = threads        # for the timed step, when not the usual number
        self.files = files            # (file of the data, where it must be in the empty home)
        self.extra = extra or {}      # further outputs: kind -> path
        self.plink2 = plink2          # (genotype flags, score file or None for a PCA, further flags, tolerance)
        # What is true, as kind of output -> file. A name alone is that of the exact scores.
        self.truth = {"scores": truth} if isinstance(truth, str) else truth or {}
        self.says = says              # phrases the program must tell the user
        self.limits = limits          # seconds and GB, for a case that is known to run away
        self.refuses = refuses        # what the error must say, when a result would be made up


def cases():
    out = []

    def add(name, size, *args, **kwargs):
        assert all((case.name, case.size) != (name, size) for case in out), name
        out.append(Case(name, size, *args, **kwargs))

    def score(geno, table, flags=""):
        return [("score", {"geno": geno, "score": table}, flags)]

    # As the PGS Catalog serves them: one that names no build of its own, one with indels, one with X.
    for name in sorted(REAL):
        add("score/%s.bed" % name, "small", score(name + ".bed", name + ".txt.gz"), truth=name + ".expected")
    formats = ["split.bed", "joined.pgen", "joined.vcf", "joined_bgz.vcf.gz", "joined_gz.vcf.gz", "joined.bcf",
               "split.vcf", "shuffled.bed", "beds"]
    joined = "--pfile joined"
    for geno in formats:
        for table in ["clean.tsv", "wide.tsv"]:
            add("score/%s/%s" % (geno, table[:-4]), "small", score(geno, table),
                plink2=(joined, table, "", PLINK2_TOLERANCE), truth=table[:-4] + ".expected")
        other = "joined.vcf" if geno == "split.bed" else "split.bed"
        for name, flags in [("catalog", ""), ("catalog-keep-sums", "--keep half.txt --emit-components")]:
            add("score/%s/%s" % (geno, name), "small", score(geno, "catalog", flags), like=score(other, "catalog", flags))
        add("terms/%s" % geno, "small", [("terms", {"geno": geno}, "")], truth={"sex": "sex.txt"})
    for kind in ["vcf", "bcf"]:
        add("score/dosage.%s/clean" % kind, "small", score("dosage." + kind, "clean.tsv"),
            plink2=("--%s dosage.%s dosage=DS" % (kind, kind), "clean.tsv", "", DOSAGE_TOLERANCE), truth="dosage.expected")
    add("score/limits.vcf", "small", score("limits.vcf", "limits.tsv"), truth="limits.expected", says=["more than two alleles"])
    add("score/men.vcf", "small", score("men.vcf", "x_site.tsv"), refuses="from 0 to 2", says=["X:5000000"])
    add("score/phred.vcf", "small", score("phred.vcf", "x_site.tsv"), refuses="phred-scaled", says=["X:5000000"])
    add("score/named_phred.vcf", "small", score("named_phred.vcf", "x_site.tsv"), truth="named_phred.expected", says=["calls GP phred-scaled"])
    add("score/par.bed", "small", score("par.bed", "par.tsv"), truth="par.expected")
    add("score/known.bed", "small", score("known.bed", "known_scores"), truth="known.expected", says=["disagree"])
    add("score/folder.bed", "small", score("folder.bed", "known_scores"), truth="known.expected")  # beside folder/, with other calls
    for geno in ["haploid.vcf", "haploid.bed", "haploid_ds.vcf", "haploid_ds_only.vcf"]:
        add("score/" + geno, "small", score(geno, "haploid.tsv"), truth=stem(geno) + ".expected",
            says=["GT"] if "only" in geno else [])
    # The converter looks for GRCh38 in its caches, to tell the build.
    add("score/consumer.txt", "small", score("consumer.txt", "clean.tsv", "--reference reference.fa"), truth="consumer.expected",
        files=[("reference.fa", ".cache/convert_genome/refs/hg38.fa"), ("reference.fa.gz", ".cache/check_build/hg38.fa.gz"),
               ("reference.fa", "Library/Caches/com.convert_genome.convert_genome/refs/hg38.fa")])
    add("score/gvcf.vcf", "small", score("gvcf.vcf", "snps.tsv"), truth="gvcf.expected")
    add("score/gvcf.vcf/genome", "small", score("gvcf.vcf", "snps.tsv", "--reference reference.fa"), truth="consumer.expected")
    # Sites where nobody carries the second allele: named all the same, or as 0 or a dot. For the latter plink2
    # gives the same sums, but leaves weights of the unnamed allele out of its count.
    for geno in ["named.bed", "zero.bed", "dot.vcf"]:
        add("score/" + geno, "small", score(geno, "carried.tsv"), truth="carried.expected")
    for geno in ["listed_twice.vcf", "listed_twice.bed"]:
        add("score/" + geno, "small", score(geno, "listed_twice.tsv"), truth="listed_twice.expected", says=["disagree"])
    add("score/split.bed/keep", "small", score("split.bed", "clean.tsv", "--keep half.txt"),
        plink2=(joined, "clean.tsv", "--keep half.txt", PLINK2_TOLERANCE), like=score("split.bed", "clean.tsv"))
    add("score/alone.bed", "small", score("alone.bed", "catalog"), like=score("split.bed", "catalog"))
    add("score/split.bed/one-thread", "small", score("split.bed", "catalog"), like=score("split.bed", "catalog"), threads=1)
    add("terms/alone.bed", "small", [("terms", {"geno": "alone.bed"}, "")], like=[("terms", {"geno": "split.bed"}, "")])
    add("score/twice.bed/clean", "small", score("twice.bed", "clean.tsv"),
        plink2=(joined, "clean.tsv", "", PLINK2_TOLERANCE))
    add("score/conflict.bed/clean", "small", score("conflict.bed", "clean.tsv"), truth="conflict.expected", says=["disagree"])
    for geno in ["split.bed", "joined.vcf"]:
        add("score/%s/dominance" % geno, "small", score(geno, "dominance.txt"), truth="dominance.expected")
        for table, why in [("compound", "--leave-out-joint-rows"), ("other_build", "is on GRCh37")]:
            add("score/%s/%s" % (geno, table), "small", score(geno, table + ".txt"), refuses=why)
        add("score/%s/without-joint-rows" % geno, "small", score(geno, "compound.txt", "--leave-out-joint-rows"),
            truth="compound.expected")
        add("score/%s/x" % geno, "small", score(geno, "x.tsv"), plink2=(joined, "x.tsv", "", PLINK2_TOLERANCE),
            truth="x.expected")
    for geno, size in [("people256.bed", "small"), ("people256.pgen", "small"), ("phased.vcf", "small"), ("phased.pgen", "small"),
                       ("people65536.bed", "large"), ("people65536.pgen", "large")]:
        add("score/" + geno, size, score(geno, stem(geno) + ".tsv"), truth=stem(geno) + ".expected")
    add("score/beside.pgen", "small", score("beside.pgen", "people256.tsv"), truth="people256.expected",  # beside.bed is of others
        files=[("named." + e, "beside." + e) for e in ("bed", "bim", "fam")])
    add("score/fixed.pgen", "small", score("fixed.pgen", "people256.tsv"), truth="people256.expected")  # of fixed width
    for table in ["few", "clean"]:  # beside a .tbi, so only some of the file need be read
        add("score/indexed.vcf.gz/" + table, "small", score("indexed.vcf.gz", table + ".tsv"), truth=table + ".expected")
    for geno in ["insertions.vcf", "insertions.pgen"]:
        add("score/" + geno, "small", score(geno, "insertions.tsv"), truth="inserted.expected", limits=(30, 8))
    for geno, limits in [("insertions.bed", (30, 8)), ("either.bed", (None, 0)), ("either.vcf", (None, 0))]:
        # A row that could mean two variants, or whose REF the file leaves open, is left out and reported.
        add("score/" + geno, "small", score(geno, stem(geno) + ".tsv", "--unmatched-report unmatched.tsv"), limits=limits,
            extra={"unmatched": "unmatched.tsv"}, truth={"scores": stem(geno) + ".expected", "unmatched": stem(geno) + ".unmatched"})
    add("score/split.bed/unmatched", "small", score("split.bed", "catalog", "--unmatched-report unmatched.tsv"),
        extra={"unmatched": "unmatched.tsv"}, like=score("split.bed", "catalog"))
    for blocks in ["chrom", "blocks.bed"]:
        add("score/split.bed/blocks-" + blocks, "small", score("split.bed", "clean.tsv", "--blocks " + blocks),
            truth=stem(blocks) + "_blocks.expected")

    fit = lambda geno, flags="": ("fit", {"geno": geno}, "--components 4 " + flags)
    for geno in ["split.bed", "joined.pgen", "joined.vcf", "joined_bgz.vcf.gz", "joined_gz.vcf.gz", "joined.bcf", "vcfs"]:
        other = "joined.vcf" if geno == "split.bed" else "split.bed"
        listed = "--list sites.txt"
        projected = lambda geno: [fit(geno, listed + " --keep half.txt"), ("project", {"geno": geno}, "")]
        add("fit/%s" % geno, "small", [fit(geno, listed)], like=[fit(other, listed)],
            plink2=(joined, None, "--extract sites.ids", PCA_TOLERANCE))
        add("project/%s" % geno, "small", projected(geno), like=projected(other))
        if geno != "vcfs":  # score reads one VCF, not a folder of them
            add("all/%s" % geno, "small", projected(geno)[:1] + [("all", {"geno": geno, "score": "clean.tsv"}, "")],
                like=projected(geno), truth={"scores": "clean.expected", "sex": "sex.txt"})
    for geno, told in [("unread.vcf", "has no data for them"), ("joined_phred.vcf", "GP is not read")]:  # the calls of joined.vcf, written in other ways
        add("score/" + geno, "small", score(geno, "clean.tsv"), truth="clean.expected", says=[told])
        add("terms/" + geno, "small", [("terms", {"geno": geno}, "")], truth={"sex": "sex.txt"})
        for what, steps in [("fit", lambda geno: [fit(geno, listed)]), ("project", projected)]:
            add("%s/%s" % (what, geno), "small", steps(geno), like=steps("joined.vcf"))
    add("fit/split.bed/one-thread", "small", [fit("split.bed")], like=[fit("split.bed")], threads=1)
    # A screen must give what the people and sites give that pass it by counting.
    for name, flags, same in [
            ("screens", "--list sites.txt --maf 0.05 --geno 0.05 --mind 0.2", "--list screened.txt --keep present.txt"),
            ("all-sites", "", None), ("ld", "--ld", None), ("ld-sites", "--ld --sites-window 21", None), ("markers", "--markers 2000", None),
            ("everything", "--keep half.txt --list sites.txt --maf 0.02 --ld --bp-window 100000",
             "--keep half.txt --list half_screened.txt --ld --bp-window 100000")]:
        for what, then in [("fit", []), ("project", [("project", {"geno": "split.bed"}, "")])][:2 if "--ld" in flags else 1]:
            exact = what == "fit" and name in ("all-sites", "ld-sites", "markers", "everything")
            add("%s/split.bed/%s" % (what, name), "small", [fit("split.bed", flags)] + then,
                like=[fit("split.bed", same)] + then if same else None,
                truth={"pcs": name + ".axes", "variance": name + ".variance"} if exact else None)

    # The last fit is on 100 markers, where one person lacks more calls than people do on average.
    project = lambda geno: ("project", {"geno": geno}, "")
    for name, flags in [("", "--keep half.txt"), ("/few-markers", "--keep half.txt --markers 100")]:
        everyone = [fit("split.bed", flags), project("split.bed")]
        add("project/alone.bed" + name, "small", [fit("split.bed", flags + " --out alone"), project("alone.bed")], like=everyone)
        add("project/split.bed%s/one-thread" % name, "small", everyone, like=everyone, threads=1)

    # skewed and raw are the tables of issues 2405 and 2402: 64 people, and a score measured in ten-thousandths.
    for size, name, pcs in [("small", "binary", 2), ("small", "continuous", 2), ("small", "survival", 2),
                            ("large", "skewed", 0), ("large", "raw", 6), ("large", "binary", 6), ("large", "survival", 6)]:
        predict = {"binary": "predict", "continuous": "predict", "survival": "survival_predict"}.get(name, name + "_predict")
        add("train/" + name, size, [("train", {"table": name + ".tsv", "pcs": pcs}, "")],
            then=[("infer", {"table": predict + ".tsv"}, "")],
            truth=None if name in ("skewed", "raw") else {"predictions": name + ".expected"})

    for geno, flag in [("cohort.bed", "--bfile cohort"), ("cohort.pgen", "--pfile cohort")]:
        for table in ["one", "sparse", "hundred"]:
            add("score/%s/%s" % (geno, table), "large", score(geno, table + ".tsv"),
                plink2=(flag, table + ".tsv", "", PLINK2_TOLERANCE))
        add("score/%s/keep-tenth" % geno, "large", score(geno, "one.tsv", "--keep tenth.txt"),
            plink2=(flag, "one.tsv", "--keep tenth.txt", PLINK2_TOLERANCE))
        add("fit/%s" % geno, "large", [fit(geno, "--list autosomes.txt")],
            plink2=(flag, None, "--autosome", PCA_TOLERANCE))
        add("project/%s" % geno, "large", [fit(geno, "--keep tenth.txt"), ("project", {"geno": geno}, "")])
        add("terms/%s" % geno, "large", [("terms", {"geno": geno}, "")], truth={"sex": "sex.txt"})
    add("fit/cohort.bed/ld", "large", [fit("cohort.bed", "--ld")])
    for threads in (1, 4):
        add("fit/cohort.bed/%d-threads" % threads, "large", [fit("cohort.bed")], like=[fit("cohort.bed")], threads=threads)
    for geno, flag in [("tenth.vcf.gz", "--vcf tenth.vcf.gz --update-sex sex.txt"),
                       ("tenth.bcf", "--bcf tenth.bcf --update-sex sex.txt")]:
        for table in ["one", "hundred", "sparse"]:
            add("score/%s/%s" % (geno, table), "large", score(geno, table + ".tsv"),
                plink2=(flag, table + ".tsv", "", PLINK2_TOLERANCE))
        add("terms/%s" % geno, "large", [("terms", {"geno": geno}, "")], truth={"sex": "tenth_sex.txt"})
    add("fit/tenth.vcf.gz", "large", [fit("tenth.vcf.gz")])
    add("score/tenth.bed/5000-scores", "large", score("tenth.bed", "many"),  # plink2 checks the first
        plink2=("--bfile tenth", "many/M0000.tsv", "", PLINK2_TOLERANCE))
    add("score/single.bed/one", "large", score("single.bed", "one.tsv"),
        plink2=("--bfile single", "one.tsv", "", PLINK2_TOLERANCE))
    add("score/cohort.bed/keep-one", "large", score("cohort.bed", "one.tsv", "--keep single.txt"),
        plink2=("--bfile cohort", "one.tsv", "--keep single.txt", PLINK2_TOLERANCE))
    add("score/person.vcf.gz/genome", "large", score("person.vcf.gz", "genome.tsv"),
        plink2=("--vcf person.vcf.gz dosage=DS", "genome.tsv", "", DOSAGE_TOLERANCE))
    for geno in ["single.bed", "person.vcf.gz"]:  # one person against a model of 40,000 markers
        add("project/" + geno, "large", [fit("cohort.bed", "--list autosomes.txt --keep tenth.txt --out " + stem(geno)),
                                         ("project", {"geno": geno}, "")])
    add("score/array.bed/array", "large", score("array.bed", "array.tsv"),
        plink2=("--bfile array", "array.tsv", "", PLINK2_TOLERANCE))
    add("fit/array.bed", "large", [fit("array.bed")])
    add("fit/cohort.bed", "huge", [fit("cohort.bed")], plink2=("--bfile cohort", None, "", PCA_TOLERANCE))
    add("fit/cohort.bed/keep-tenth", "huge", [fit("cohort.bed", "--keep tenth.txt")],
        plink2=("--bfile cohort", None, "--keep tenth.txt", PCA_TOLERANCE))
    for table in ["one", "sparse", "hundred", "common", "rare"]:
        add("score/cohort.bed/" + table, "huge", score("cohort.bed", table + ".tsv"),
            plink2=("--bfile cohort", table + ".tsv", "", PLINK2_TOLERANCE))
    add("score/genome.bed/million", "huge", score("genome.bed", "million.tsv"),
        plink2=("--bfile genome", "million.tsv", "", PLINK2_TOLERANCE))
    add("score/array.bed/14-million-weights", "huge", score("array.bed", "heavy"),
        plink2=("--bfile array", "heavy/S0000.tsv", "", PLINK2_TOLERANCE))
    return out


# ------------------------------------------------------------------ building

def sh(command, **kwargs):
    print("+ " + " ".join(command), flush=True)
    subprocess.check_call(command, **kwargs)


def git(*args):
    return subprocess.check_output(("git", "-C", ROOT) + args, universal_newlines=True).strip()


def cache_dir():
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    path = os.path.join(base, "gnomon-parity")
    os.makedirs(path, exist_ok=True)
    return path


def build_key():
    """A stored binary is for one CPU model, because of target-cpu=native, one compiler and one set of flags."""
    model = platform.processor() or platform.machine()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as info:
            model = next((l.split(":", 1)[1].strip() for l in info if l.startswith("model name")), model)
    flags = [k + v for k, v in sorted(os.environ.items()) if k == "RUSTFLAGS" or k.startswith("CARGO_PROFILE_")]
    compiler = subprocess.check_output(["rustc", "-V"], cwd=ROOT, universal_newlines=True)
    return hashlib.sha256("\n".join([model, compiler] + flags).encode()).hexdigest()[:8]


def cargo_build(source, profile, target):
    command = ["cargo", "build", "--bin", "gnomon", "--profile", profile]
    sh(command, cwd=source)
    shutil.copy2(os.path.join(os.environ.get("CARGO_TARGET_DIR") or os.path.join(source, "target"),
                              profile, "gnomon"), target)


def binary(label, spec, profile, work):
    """A binary from a path, a revision, or `.` for this checkout with its uncommitted changes."""
    if os.path.isfile(spec):
        return os.path.abspath(spec)
    target = os.path.join(work, label + "-gnomon")
    if spec == ".":
        cargo_build(ROOT, profile, target)
        return target
    try:
        sha = git("rev-parse", "--verify", spec + "^{commit}")
    except subprocess.CalledProcessError:
        sh(["git", "-C", ROOT, "fetch", "--depth", "1", "origin", spec])
        sha = git("rev-parse", "FETCH_HEAD")
    stored = os.path.join(cache_dir(), "%s-%s-%s" % (sha, profile, build_key()), "gnomon")
    if not os.path.exists(stored):
        source = os.path.join(work, label + "-source")
        sh(["git", "-C", ROOT, "worktree", "add", "--force", "--detach", source, sha])
        try:
            cargo_build(source, profile, target)
        finally:
            sh(["git", "-C", ROOT, "worktree", "remove", "--force", source])
        os.makedirs(os.path.dirname(stored), exist_ok=True)
        shutil.copy2(target, stored + ".%d" % os.getpid())
        os.rename(stored + ".%d" % os.getpid(), stored)
    print("%s: %s" % (label, stored))
    return stored


PLINK2_URL = "https://s3.amazonaws.com/plink2-assets/alpha7/plink2_linux_avx2_20260818.zip"
PLINK2_SHA256 = "08c552f0a1a8f87bd4674580d188540e934b7fefaaa7d42ed9b1b31a7a0f167e"


REAL_URL = "https://ftp.ebi.ac.uk/pub/databases/spot/pgs/scores/%s/ScoringFiles/Harmonized/%s_hmPOS_GRCh38.txt.gz"
REAL = {"PGS000001": "27ce4c57928a9dc40ddb982c899012d66b88d2d3fcae8f84aecdc48279f5615e",
        "PGS000004": "68d7894cec4ddc5294c3b24294aae021b8187350ba589ea8acde8ba88d33c191",
        "PGS000662": "ea9528852aaaf4ec9cefb1772e823e8d438836ca5570b784f505139c32333a5b"}


def fetch(url, checksum):
    """A file from the net, kept once it is here. None if it cannot be had, or is another one by now."""
    path = os.path.join(cache_dir(), checksum[:12] + "-" + url.rsplit("/", 1)[1])
    if not os.path.exists(path):
        print("+ fetch " + url, flush=True)
        if subprocess.call(["curl", "-fsSL", "--retry", "3", "--max-time", "300", "-o", path + ".part", url]) != 0:
            return None
        with open(path + ".part", "rb") as data:
            if hashlib.sha256(data.read()).hexdigest() != checksum:
                print("%s does not match its recorded checksum" % url)
                return None
        os.rename(path + ".part", path)
    return path


def find_plink2(given):
    if given == "none":
        return None
    found = given or shutil.which("plink2")
    if found:
        return os.path.abspath(found)
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        return None
    path = os.path.join(cache_dir(), "plink2-" + PLINK2_SHA256[:12])
    if not os.path.exists(path):
        archive = fetch(PLINK2_URL, PLINK2_SHA256)
        if archive is None:
            sys.exit("no plink2: give its path with --plink2, or --plink2 none")
        with zipfile.ZipFile(archive) as z, open(path + ".part", "wb") as out:
            out.write(z.read("plink2"))
        os.chmod(path + ".part", 0o755)
        os.rename(path + ".part", path)
    return path


# ------------------------------------------------------------------ running

# Every program gets the first of these, as many as it has threads: elsewhere on the machine the same program can take
# twice as long. Only Linux can tell and pin them.
PROCESSORS = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []

# A tiny parent, so that ru_maxrss is the program's and not inherited from this script's own heap.
MEASURE = """
import json, os, resource, sys, time
if sys.argv[3]: os.sched_setaffinity(0, [int(p) for p in sys.argv[3].split(",")])
start = time.time()
pid = os.fork()
if pid == 0:
    try:
        if int(sys.argv[2]): resource.setrlimit(resource.RLIMIT_AS, (int(sys.argv[2]) << 30,) * 2)
        os.execv(sys.argv[4], sys.argv[4:])
    finally: os._exit(127)
_, status, use = os.wait4(pid, 0)
unit = 1048576.0 if sys.platform == "darwin" else 1024.0
code = -os.WTERMSIG(status) if os.WIFSIGNALED(status) else os.WEXITSTATUS(status)
json.dump({"code": code, "wall": time.time() - start, "cpu": use.ru_utime + use.ru_stime,
           "mb": use.ru_maxrss / unit}, open(sys.argv[1], "w"))
"""


def run(command, cwd, threads, timeout, gigabytes=0):
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads), OMP_NUM_THREADS=str(threads), NO_COLOR="1")
    # An empty home: no model or reference left by an earlier run can be found in it.
    env.update(HOME=cwd, XDG_CACHE_HOME=os.path.join(cwd, ".cache"))
    # And no network: everything a case needs is in its data.
    env.update({k: "http://127.0.0.1:9" for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")})
    note, log = os.path.join(cwd, ".measure.json"), os.path.join(cwd, ".log")
    with open(log, "wb") as out:
        pinned = ",".join(map(str, PROCESSORS[:threads]))
        process = subprocess.Popen([sys.executable, "-S", "-c", MEASURE, note, str(gigabytes), pinned] + command, cwd=cwd, env=env,
                                   stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            process.wait(timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            for _ in range(300):  # the program is this process's child, and can outlive it while it writes
                try:
                    os.killpg(process.pid, 0)
                except OSError:
                    break
                time.sleep(0.1)
            return {"code": "timeout", "wall": float(timeout), "cpu": 0.0, "mb": 0.0, "log": "over %d s" % timeout}
    with open(note) as result:
        result = json.load(result)
    with open(log, errors="replace") as text:
        lines = [l.strip() for l in text.read().replace("\r", "\n").splitlines() if l.strip()]
    errors = [l for l in lines if re.search(r"error|panicked|not |refus", l, re.I)] or lines
    result["log"] = " | ".join(errors[-3:])[-600:]
    return result


FILESETS = {".bed": (".bed", ".bim", ".fam"), ".pgen": (".pgen", ".pvar", ".psam")}


def is_named(name, word):
    """Whether a word of a command line needs the file. A word with a format needs no other format of that name:
    a program that read the .bed instead of the .pgen it was given would go unnoticed."""
    word = word.split("/")[0]
    base, others = stem(word), ()
    if base != word:
        others = tuple(e for ext, members in FILESETS.items() if ext != word[len(base):] for e in members)
    return name == base or name.startswith(base + ".") and not name.endswith(others)


def link_tree(source, target, words=None):
    """Hard links, so a program that writes beside its input writes in its own directory. With words,
    those of a command line, only the files it names."""
    os.makedirs(target, exist_ok=True)
    for name in os.listdir(source):
        if words is not None and not any(is_named(name, w) for w in words):
            continue
        a, b = os.path.join(source, name), os.path.join(target, name)
        if os.path.isdir(a):
            link_tree(a, b)
        else:
            os.link(a, b)


def drop_cache(root):
    for base, _, names in os.walk(root):
        for name in names:
            handle = os.open(os.path.join(base, name), os.O_RDONLY)
            os.fdatasync(handle)
            os.posix_fadvise(handle, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(handle)


def stem(geno):
    return re.sub(r"\.(bed|pgen|bcf|vcf(\.b?gz)?)$", "", geno)


def argv(which, step):
    command, values, flags = step
    words = (COMMANDS[command].format(**values) + " " + flags).split()
    return " ".join(OLD_WORDS.get(w, w) for w in words).split() if which == "old" else words


def expected_outputs(which, case):
    command, values, _ = (case.then or case.steps)[-1]
    paths = which == "old" and OLD_OUTPUTS.get(command) or OUTPUTS[command]
    geno = values.get("geno", "")
    # Beside a file its name comes first; the results of a folder go into it.
    found = {k: v.format(stem=stem(geno)) if "." in geno else v.replace("{stem}.", geno + "/") for k, v in paths.items()}
    found.update(case.extra)
    return found


# ------------------------------------------------------------------ comparing

def as_text(path):
    """An output as lines of text: a PC matrix becomes a table with one row per person."""
    if not path.endswith(".bin"):
        with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as lines:
            for line in lines:
                yield line.rstrip("\n")
        return
    with open(path, "rb") as data:
        if data.read(8) != b"GNPRJ001":
            raise ValueError("%s is not a PC matrix" % path)
        data.seek(0)
        blob = data.read()
    # magic, version, rows, columns, element kind; then column-major doubles, then ids.
    rows, columns = matrix_shape(blob)
    values = array.array("d")
    values.frombytes(blob[32:32 + 8 * rows * columns])
    ids = row_ids(blob[32 + 8 * rows * columns:], rows)
    yield "\t".join(["#IID"] + ["PC%d" % (i + 1) for i in range(columns)])
    for r in range(rows):
        yield "\t".join([ids[r]] + [repr(values[r + rows * c]) for c in range(columns)])


def matrix_shape(blob):
    return struct.unpack("<IQQI", blob[8:32])[1:3]


def row_ids(section, rows):
    offsets = struct.unpack("<%dQ" % (rows + 1), section[32:32 + 8 * (rows + 1)])
    text = section[32 + 8 * (rows + 1):]
    return [text[a:b].decode() for a, b in zip(offsets, offsets[1:])]


def number(text):
    try:
        return float(text)
    except ValueError:
        return None


def distance(a, b):
    """NaN is as far from everything as can be, itself included: it is larger than no limit, so it would pass each one."""
    return abs(a - b) if math.isfinite(a) and math.isfinite(b) else float("inf")


def is_exact(name):
    name = name.lstrip("#")
    return name in ("FID", "IID", "sample_id", "Sex", "variants_used", "model_variants") or name.endswith(("_CT", "_Valid", "_Het")) or "MISSING" in name


def compare(kind, old, new, tolerance):
    """(largest relative difference, None), or (difference, what is wrong). old and new are line iterators."""
    old, new = iter(old), iter(new)
    if kind == "variance":  # one metric a line; the solver's own diagnostics may change, the variances may not
        def turn(lines):
            pairs = [l.split("\t") for l in lines if re.match("n_|total_|explained_", l)]
            return iter(["\t".join(["#fit"] + [p[0] for p in pairs]), "\t".join(["fit"] + [p[1] for p in pairs])])
        old, new = turn(old), turn(new)
    first_a = first_b = None
    while True:  # metadata lines, then the header: the last line that starts with '#', or else the first line
        a, b = next(old, None), next(new, None)
        if a is None or b is None or not a.startswith("#") or not b.startswith("#"):
            break
        if a != b:
            return 1.0, "header: %.80s | %.80s" % (a, b)
        first_a, first_b = a, b
    if first_a is None:
        if a != b:
            return 1.0, "header: %.80s | %.80s" % (a, b)
        first_a, a, b = a, next(old, None), next(new, None)
    names = (first_a or "").split("\t")
    size, minus, plus = [0.0] * len(names), [0.0] * len(names), [0.0] * len(names)
    row = 0
    while a is not None or b is not None:
        row += 1
        if a is None or b is None:
            return 1.0, "%s has more rows, from row %d: %.80s" % ("new" if a is None else "old", row, b if a is None else a)
        if a != b:
            x, y = a.split("\t"), b.split("\t")
            if len(x) != len(y):
                return 1.0, "row %d: %.80s | %.80s" % (row, a, b)
        else:
            x = y = a.split("\t")
        for i, (u, v) in enumerate(zip(x, y)):
            exact = i < len(names) and is_exact(names[i])
            p, q = (None, None) if exact else (number(u), number(v))
            if p is None or q is None:
                if u != v:
                    return 1.0, "row %d (%s), %s: %s | %s" % (row, x[0], names[i] if i < len(names) else i, u, v)
            elif distance(p, q) == float("inf"):
                return 1.0, "row %d (%s), %s is not a number: %s | %s" % (row, x[0], names[i] if i < len(names) else i, u, v)
            elif i < len(size):
                size[i] = max(size[i], abs(p))
                minus[i] = max(minus[i], abs(p - q))
                plus[i] = max(plus[i], abs(p + q))
        a, b = next(old, None), next(new, None)
    if row == 0:
        return 1.0, "no rows"
    gap = [min(m, p) if kind == "pcs" else m for m, p in zip(minus, plus)]
    relative = [g / s if s else (1.0 if g else 0.0) for g, s in zip(gap, size)]
    worst = max(range(len(names)), key=lambda i: relative[i])
    if relative[worst] > tolerance:
        return relative[worst], "%s differs by %.2g of its largest value" % (names[worst], relative[worst])
    return relative[worst], None


def only(kind, people, lines):
    """A table without the rows of others. The first line may be a header without a '#'."""
    if people is None or kind == "variance":  # whose rows are not people
        return lines
    return (l for i, l in enumerate(lines) if i == 0 or l[0] == "#" or l.split("\t", 1)[0] in people)


def self_check():
    """The comparisons must reject what they exist to catch, or a pass means nothing."""
    table = ["#N\tx", "#IID\tA_AVG\tA_MISSING_PCT", "p\t0.5\t1.5", "q\t-0.25\t0.0"]
    pcs = ["#IID\tPC1", "p\t1.0", "q\t-2.0"]
    fit = ["n_samples\t2", "total_variance\t1.5"]
    good = [("scores", table, table), ("pcs", pcs, ["#IID\tPC1", "p\t-1.0", "q\t2.0"]), ("variance", fit, only("variance", {"p", "q"}, fit))]
    bad = [("scores", table, table[:2] + ["p\t0.500000001\t1.5", table[3]]),
           ("scores", table, table[:2] + ["p\t0.5000000000000001\t1.5", table[3]]),
           ("scores", table, table[:2] + ["p\t0.5\t1.6", table[3]]), ("scores", table, table[:3]),
           ("scores", table, ["#N\ty"] + table[1:]), ("scores", table, [table[0], table[1], table[3], table[2]]),
           ("scores", table, table[:2] + ["p\tNaN\t1.5", table[3]]), ("scores", table[:2], table[:2]),
           ("pcs", pcs, ["#IID\tPC1", "p\t-1.0", "q\t-2.0"]), ("pcs", list(only("pcs", {"p", "q"}, pcs)), pcs[:2]),
           ("variance", fit, [fit[0], "total_variance\t1.6"])]
    for nothing in ["NaN", "inf"]:
        same = [pcs[0], "p\t" + nothing, "q\t" + nothing]
        bad += [("pcs", same, same), ("scores", same, same)]
    for kind, a, b in good:
        assert compare(kind, a, b, TOLERANCE[kind])[1] is None, (kind, a, b)
    for kind, a, b in bad:
        assert compare(kind, a, b, TOLERANCE[kind])[1], (kind, a, b)
    with tempfile.TemporaryDirectory() as folder:
        def table_file(head, rows):
            path = os.path.join(folder, str(len(os.listdir(folder))))
            with open(path, "w") as out:
                out.write("".join("\t".join(row) + "\n" for row in [head] + rows))
            return path

        # p has 0.5 and q -0.25, and plink2 sums over two sites with a call.
        score, pc = ["#IID", "A_AVG"], ["#IID", "PC1"]
        plink2 = table_file(["#IID", "ALLELE_CT", "A_SUM"], [["p", "4", "1.0"], ["q", "4", "-0.5"]])
        vector = table_file(pc, [["p", "%r" % (0.5 / 0.3125 ** 0.5)], ["q", "%r" % (-0.25 / 0.3125 ** 0.5)]])
        right = [["p", "0.5"], ["q", "-0.25"]]
        for check, head, against in [(compare_truth, score, table_file(score, right)), (lambda a, b: compare_plink2(a, b, PLINK2_TOLERANCE), score, plink2),
                                     (lambda a, b: compare_pca(a, b, PCA_TOLERANCE), pc, vector), (TRUTH["pcs"], pc, vector)]:
            assert check(table_file(head, right), against)[1] is None, (head, right)
            for rows in [right[:1], [["p", "0.6"], right[1]]] + [[["p", x], y] for x in ("NaN", "inf") for y in (right[1], ["q", x])]:
                assert check(table_file(head, rows), against)[1], (head, rows)

        # Two variants with loadings 0.6 and 0.8. p has 2 and 0 copies: 2 * 0.6 - 2 * 0.8. q has 2 and no call: 2 * 0.6 / 0.36.
        model, people = os.path.join(folder, "two"), ["p", "q"]
        sites = [parity_data.Site("1", pos, ["A", "C"], calls) for pos, calls in [(5, [(1, 1), (1, 1)]), (9, [(0, 0), None])]]
        parity_data.write_bed(model, sites, people, [1, 2])
        with open(model + ".hwe.json", "w") as out:
            json.dump({"loadings": {"nrows": 2, "ncols": 1, "data": [0.6, 0.8]}, "scaler": {"frequencies": [0.5, 0.5], "scales": [0.5, 0.5]},
                       "variant_keys": [{"chromosome": "1", "position": s.pos, "alleles": s.alleles} for s in sites]}, out)
        head, right = ["IID", "variants_used", "model_variants", "noise_factor"], [["p", "2", "2", "1.0000"], ["q", "1", "2", "1.6667"]]
        for x, last, wrong in [("%r" % (1.2 / 0.36), right[1], []), ("1.2", right[1], ["pcs"]), ("NaN", right[1], ["pcs"]),
                               ("%r" % (1.2 / 0.36), ["q", "2", "2", "1.6667"], ["quality"]), ("%r" % (1.2 / 0.36), ["q", "1", "2", "1.0000"], ["quality"])]:
            found = compare_projection({"pcs": table_file(pc, [["p", "-0.4"], ["q", x]]), "quality": table_file(head, [right[0], last])},
                                       model + ".hwe.json", model + ".bed")
            assert [kind for kind in sorted(found) if found[kind][1]] == wrong, (x, last, found)
        # A model from a .bed may name the alleles the other way round than a VCF does.
        with open(model + ".vcf", "w") as out:
            out.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tq\n1\t5\t.\tC\tA\t.\t.\t.\tGT:DS\t0/0:0.5\n"
                      "1\t9\t.\tA\tC\t.\t.\t.\tGT:DS\t./.:.\n")
        keys = [{"chromosome": "1", "position": s.pos, "alleles": s.alleles} for s in sites]
        assert copies(model + ".vcf", keys) == [("q", [1.5, None])]


def copies(genotypes, keys):
    """[(person, their copies of the second allele of each variant of a model, None where missing)], from a .bed, where
    50 stand for a large cohort, or from the DS of the one person of a VCF."""
    where = {(key["chromosome"], key["position"]) + tuple(key["alleles"]): i for i, key in enumerate(keys)}
    if not genotypes.endswith(".bed"):
        found = [None] * len(keys)
        for line in as_text(genotypes):
            if line.startswith("#CHROM"):
                person = line.split("\t")[-1]
            elif line[0] != "#":
                fields = line.split("\t")
                dosage = fields[9].split(":")[1]
                for alleles, swapped in [((fields[3], fields[4]), False), ((fields[4], fields[3]), True)]:
                    i = where.get((fields[0], int(fields[1])) + alleles)
                    if i is not None and dosage != ".":
                        found[i] = 2.0 - float(dosage) if swapped else float(dosage)
        return [(person, found)]
    people = [line.split()[1] for line in as_text(stem(genotypes) + ".fam")]
    width = (len(people) + 3) // 4
    chosen = range(0, len(people), 1 if len(people) < 1000 else len(people) // 50)
    found = [[None] * len(keys) for _ in chosen]
    with open(genotypes, "rb") as bed:
        for row, line in enumerate(as_text(stem(genotypes) + ".bim")):
            chrom, _, _, pos, a1, a2 = line.split("\t")
            for alleles, count in [((a2, a1), (2, None, 1, 0)), ((a1, a2), (0, None, 1, 2))]:
                i = where.get((chrom, int(pos)) + alleles)
                if i is not None:
                    bed.seek(3 + row * width)
                    packed = bed.read(width)
                    for calls, p in zip(found, chosen):
                        calls[i] = count[packed[p >> 2] >> 2 * (p & 3) & 3]
    return [(people[p], calls) for p, calls in zip(chosen, found)]


def inverse(matrix):
    """Of a positive definite matrix, so no rows need changing places."""
    rows = [list(row) + [float(i == j) for j in range(len(matrix))] for i, row in enumerate(matrix)]
    for i in range(len(rows)):
        rows[i] = [x / rows[i][i] for x in rows[i]]
        rows = [row if j == i else [x - row[i] * y for x, y in zip(row, rows[i])] for j, row in enumerate(rows)]
    return [row[len(rows):] for row in rows]


def least_squares(model, genotypes):
    """What a projection must write: for each person the coordinates that fit their own calls best, and how much
    larger the standard error is than with a call for every variant, in the coordinate where that is most."""
    with open(model) as text:
        fit = json.load(text)
    n, k = fit["loadings"]["nrows"], fit["loadings"]["ncols"]
    loadings = [fit["loadings"]["data"][n * c:n * (c + 1)] for c in range(k)]
    weights = (fit.get("ld") or {}).get("weights") or [1.0] * n
    means = [2.0 * p for p in fit["scaler"]["frequencies"]]
    factors = [weight / scale if scale > 0.0 else 0.0 for weight, scale in zip(weights, fit["scaler"]["scales"])]
    products = [[list(map(operator.mul, a, b)) for b in loadings] for a in loadings]
    spread = lambda called: inverse([[sum(itertools.compress(product, called)) for product in row] for row in products])
    best = spread([True] * n)
    pcs, quality = ["\t".join(["#IID"] + ["PC%d" % (c + 1) for c in range(k)])], ["IID\tvariants_used\tmodel_variants\tnoise_factor"]
    for person, calls in copies(genotypes, fit["variant_keys"]):
        called = [count is not None for count in calls]
        values = [(count - mean) * factor if count is not None else 0.0 for count, mean, factor in zip(calls, means, factors)]
        sums = [sum(map(operator.mul, values, column)) for column in loadings]
        own = spread(called)
        pcs.append("\t".join([person] + [repr(sum(map(operator.mul, row, sums))) for row in own]))
        quality.append("%s\t%d\t%d\t%r" % (person, sum(called), n, max(own[c][c] / best[c][c] for c in range(k)) ** 0.5))
    return {"pcs": pcs, "quality": quality}


def compare_projection(paths, model, genotypes):
    """{kind of output: (largest difference, what is wrong)}. The signs count too: the model has settled them."""
    found = {}
    for kind, lines in least_squares(model, genotypes).items():
        people = {line.split("\t")[0] for line in lines[1:]}
        found[kind] = compare("scores", lines, only(kind, people, as_text(paths[kind])),
                              LEAST_SQUARES_TOLERANCE if kind == "pcs" else TOLERANCE[kind])
    return found


def averages(sscore):
    """The columns of a score file by person."""
    lines = [l.split("\t") for l in as_text(sscore)]
    head = max(i for i, l in enumerate(lines) if l[0].startswith("#"))
    return {row[0]: {name: float(value) for name, value in zip(lines[head][1:], row[1:])} for row in lines[head + 1:]}


def compare_truth(sscore, expected):
    """Every printed number must be the exact answer, correctly rounded."""
    ours, truth = averages(sscore), averages(expected)
    if len(ours) == len(truth) == 1:  # one person, whom a consumer file does not name
        ours = dict(zip(truth, ours.values()))
    if set(ours) != set(truth):
        return 1.0, "other people than expected: %d against %d" % (len(ours), len(truth))
    worst, wrong = 0.0, None
    for person, columns in truth.items():
        if set(columns) != set(ours[person]):
            return 1.0, "other columns than expected: " + " ".join(ours[person])
        for name, value in columns.items():
            gap = distance(ours[person][name], value) / (abs(value) or 1.0)
            if gap > (PERCENT_TOLERANCE if name.endswith("_PCT") else 0.0):
                if gap >= worst:
                    worst, wrong = gap, "%s of %s is %r, not %r" % (name, person, ours[person][name], value)
    return worst, wrong


def compare_sex(table, expected):
    """The sex of everybody, against the one the genotypes were made for."""
    rows = [l.split("\t") for l in as_text(table)]
    ours = {row[0]: row[rows[0].index("Sex")] for row in rows[1:]}
    truth = {person: ["male", "female"][int(sex) - 1] for person, sex in (l.split("\t") for l in as_text(expected) if l[0] != "#")}
    if set(ours) != set(truth):
        return 1.0, "other people than expected: %d against %d" % (len(ours), len(truth))
    wrong = ["%s is %s, not %s" % (p, ours[p], truth[p]) for p in sorted(ours) if ours[p] != truth[p]]
    return len(wrong) / float(len(truth)), "; ".join(["%d of %d people" % (len(wrong), len(truth))] + wrong[:3]) if wrong else None


def compare_model(table, expected):
    """The typical error of the predictions, where 1 is what the average risk for everybody would give."""
    rows = [l.split("\t") for l in as_text(table)]
    truth = dict(l.split("\t") for l in as_text(expected))
    column = rows[0].index(truth.pop("sample_id"))
    ours, truth = {row[0]: float(row[column]) for row in rows[1:]}, {k: float(v) for k, v in truth.items()}
    if set(ours) != set(truth):
        return 1.0, "other people than expected: %d against %d" % (len(ours), len(truth))
    mean = sum(truth.values()) / len(truth)
    error = (sum((ours[p] - t) ** 2 for p, t in truth.items()) / sum((t - mean) ** 2 for t in truth.values())) ** 0.5
    return error, None if error <= MODEL_TOLERANCE else "the typical error is %.2f of how much the true risks vary" % error


def compare_lines(table, expected):
    return compare("unmatched", as_text(expected), as_text(table), 0.0)


def compare_variance(summary, expected):
    return compare("variance", as_text(expected), as_text(summary), TOLERANCE["variance"])


TRUTH = {"scores": compare_truth, "sex": compare_sex, "predictions": compare_model, "unmatched": compare_lines,
         "pcs": lambda pcs, axes: compare_pca(pcs, axes, AXIS_TOLERANCE, each=True), "variance": compare_variance}


def compare_plink2(sscore, plink, tolerance):
    """gnomon's average is the sum over the called sites divided by their number; plink2's count is of alleles."""
    ours, theirs = averages(sscore), {}
    lines = [l.split("\t") for l in as_text(plink)]
    names = [n[:-4] for n in lines[0] if n.endswith("_SUM") and n != "NAMED_ALLELE_DOSAGE_SUM"]
    lost = [n for n in names if n + "_AVG" not in next(iter(ours.values()))]
    if lost or not names:
        return 1.0, "the scores that plink2 has are not there: " + " ".join(lost)
    for row in lines[1:]:
        record = dict(zip(lines[0], row))
        called = int(record["ALLELE_CT"]) / 2.0
        theirs[record.get("#IID") or record["IID"]] = [float(record[n + "_SUM"]) / called for n in names]
    if set(ours) != set(theirs):
        return 1.0, "other people than plink2: %d against %d" % (len(ours), len(theirs))
    worst, where = 0.0, ""
    for i, name in enumerate(names):
        size = max(abs(v[i]) for v in theirs.values()) or 1.0
        mine = {person: columns[name + "_AVG"] for person, columns in ours.items()}
        for person, values in theirs.items():
            gap = distance(values[i], mine[person]) / size
            if gap > worst:
                worst, where = gap, "%s of %s: gnomon %r, plink2 %r" % (name, person, mine[person], values[i])
    return worst, where if worst > tolerance else None


def compare_pca(pcs, eigenvectors, tolerance, each=False):
    """The share of each PC that the reference's PCs do not span, or with each, its own. Those are orthonormal."""
    ours = {l[0]: list(map(float, l[1:])) for l in (t.split("\t") for t in as_text(pcs)) if l[0] != "#IID"}
    rows = [l.split("\t") for l in as_text(eigenvectors)]
    first = rows[0].index("PC1")
    theirs = {r[rows[0].index("IID") if "IID" in rows[0] else 0]: list(map(float, r[first:])) for r in rows[1:]}
    if set(ours) != set(theirs):
        return 1.0, "other people than the reference: %d against %d" % (len(ours), len(theirs))
    people, outside = sorted(ours), []
    for c in range(len(ours[people[0]])):
        column = [ours[p][c] for p in people]
        if not all(map(math.isfinite, column)) or not any(column):
            return 1.0, "PC%d is zero for everybody, or not a number for somebody" % (c + 1)
        inside = sum(sum(x * theirs[p][k] for x, p in zip(column, people)) ** 2 for k in ([c] if each else range(len(rows[1]) - first)))
        outside.append(max(0.0, 1.0 - inside / sum(x * x for x in column)))
    worst = max(outside)
    return worst, "%.2g of PC%d lies outside the reference's PCs" % (worst, outside.index(worst) + 1) if worst > tolerance else None


# ------------------------------------------------------------------ the whole comparison

class Session(object):
    def __init__(self, options, work):
        self.options, self.work = options, work
        self.data = {}
        self.plink2 = find_plink2(options.plink2)
        self.plink2_runs = {}
        self.bases = {}
        self.likes = {}

    def data_for(self, size):
        if size not in self.data:
            root = os.path.join(self.work, "data-" + size)
            if not os.path.exists(root + ".done"):
                os.makedirs(root)
                start = time.time()
                sh([sys.executable, os.path.join(HERE, "parity_data.py"), size, root])
                self.convert(size, root)
                for name, checksum in sorted(REAL.items()) if size == "small" else []:
                    source = fetch(REAL_URL % (name, name), checksum)
                    if source:
                        parity_data.real(root, name, source)
                for base, _, names in os.walk(root):
                    for name in names:
                        os.chmod(os.path.join(base, name), 0o444)
                print("data: %s in %.0f s" % (root, time.time() - start))
                open(root + ".done", "w").close()
            self.data[size] = root
        return self.data[size]

    def convert(self, size, root):
        """Only plink2 can write a PGEN; without it those cases are reported as not run."""
        if self.plink2 is None:
            return
        steps = {"small": ["--vcf joined.vcf --update-sex sex.txt --split-par hg38 --make-pgen --out joined",
                           "--bfile people256 --make-pgen --out people256", "--bfile people256 --make-pgen --out beside",
                           "--bfile people256 --make-pgen format=2 --out fixed", "--vcf phased.vcf --make-pgen --out phased",
                           "--vcf insertions.vcf --make-pgen --out insertions"],
                 "large": ["--bfile cohort --make-pgen --out cohort",
                           "--bfile cohort --keep tenth.txt --export vcf bgz --out tenth",
                           "--bfile cohort --keep tenth.txt --export bcf --out tenth",
                           "--bfile cohort --keep tenth.txt --make-bed --out tenth",
                           "--bfile cohort --keep single.txt --make-bed --out single",
                           "--bfile people65536 --make-pgen --out people65536"],
                 "huge": []}[size]
        for step in steps:
            with open(os.path.join(root, "plink2.log"), "a") as log:
                sh([self.plink2] + step.split() + ["--threads", str(self.options.threads)], cwd=root, stdout=log)
        if size == "large":
            parity_data.tabix(os.path.join(root, "tenth.vcf.gz"))

    def measure(self, which, program, case, repeat):
        """Run a case once in a new directory. The steps before the last run once per program."""
        key = (which, case.size, json.dumps(case.steps[:-1]), json.dumps(case.steps[-1][1]))
        data = self.data_for(case.size)
        if len(case.steps) > 1 and key not in self.bases:
            base = os.path.join(self.work, "setup-%d" % len(self.bases))
            link_tree(data, base, [w for step in case.steps + case.then for w in argv(which, step)])
            for step in case.steps[:-1]:
                result = run([program] + argv(which, step), base, self.options.threads, self.options.timeout)
                if result["code"] != 0:
                    break
            self.bases[key] = (base, result)
        base, setup = self.bases.get(key, (data, {"code": 0}))
        if setup["code"] != 0:
            return dict(setup, log="in the %s before it: %s" % (case.steps[0][0], setup["log"])), None
        cwd = os.path.join(self.work, "run-%s-%s-%d" % (which, re.sub(r"\W+", "_", case.name), repeat))
        link_tree(base, cwd, [w for step in case.steps + case.then for w in argv(which, step)] if base == data else None)
        for name, place in case.files:
            os.makedirs(os.path.dirname(os.path.join(cwd, place)), exist_ok=True)
            os.link(os.path.join(data, name), os.path.join(cwd, place))
        for name in (".log", ".measure.json"):
            if os.path.exists(os.path.join(cwd, name)):
                os.unlink(os.path.join(cwd, name))
        if self.options.cold:
            drop_cache(cwd)
        result = run([program] + argv(which, case.steps[-1]), cwd, case.threads or self.options.threads,
                     case.limits[0] or self.options.timeout, case.limits[1])
        for step in case.then if result["code"] == 0 else []:
            after = run([program] + argv(which, step), cwd, self.options.threads, self.options.timeout)
            if after["code"] != 0:
                result.update(code=after["code"], log="in the %s after it: %s" % (step[0], after["log"]))
                break
        return result, cwd

    def people_of(self, case):
        """The people that the last step is about: those its --keep names, or its .fam. None where neither tells."""
        _, values, flags = case.steps[-1]
        names = [flags.split()[flags.split().index("--keep") + 1]] if "--keep" in flags.split() else [stem(values.get("geno", "")) + ".fam"]
        path = os.path.join(self.data_for(case.size), names[0])
        return {line.split()[-1 if "--keep" in flags.split() else 1] for line in as_text(path)} if os.path.isfile(path) else None

    def compare_like(self, which, program, case, place):
        """(largest difference, what is wrong) from the results of case.like for the people of this case."""
        key = (which, json.dumps(case.like))
        if key not in self.likes:
            self.likes[key] = self.measure(which, program, Case("like-%d" % len(self.likes), case.size, case.like), 0)
        result, other = self.likes[key]
        if result["code"] != 0:
            return 1.0, "the run to compare with failed: " + result["log"]
        worst, wrong = 0.0, None
        paths = expected_outputs(which, Case("", case.size, case.like))
        for kind, path in expected_outputs(which, case).items():
            if kind in paths and wrong is None:
                if not os.path.exists(os.path.join(other, paths[kind])):
                    return 1.0, "the run to compare with did not write " + paths[kind]
                theirs = only(kind, self.people_of(case), as_text(os.path.join(other, paths[kind])))
                # A PC fitted from another format may have the opposite sign. From the same file it may not: as a score.
                how = "scores" if kind == "pcs" and case.steps[0][1] == case.like[0][1] else kind
                gap, wrong = compare(how, theirs, as_text(os.path.join(place, path)), min(TOLERANCE[kind], ALONE_TOLERANCE))
                worst = max(worst, gap)
        if case.threads and wrong is None:  # the number of threads may change the time, not one byte
            model = {path.replace("hwe_scores.bin", "hwe.json") for path in paths.values()}
            for path in sorted(model.union(paths.values())):
                pair = [os.path.join(folder, path) for folder in (other, place)]
                if os.path.exists(pair[0]) and not filecmp.cmp(pair[0], pair[1], shallow=False):
                    wrong = "%s is not the same file with %d threads" % (path, case.threads)
        return worst, wrong

    def run_plink2(self, case, again=False):
        genotypes, table, flags, tolerance = case.plink2
        key = (case.size, genotypes, table, flags)
        if again or key not in self.plink2_runs:
            if key in self.plink2_runs:
                shutil.rmtree(os.path.dirname(self.plink2_runs[key][1]), ignore_errors=True)
            cwd = tempfile.mkdtemp(prefix="plink2-", dir=self.work)
            data = self.data_for(case.size)
            link_tree(data, cwd, (genotypes + " " + flags).split() + [table or ""])
            if table is None:
                task, output = "--pca approx allele-wts 4", "plink.eigenvec"
            else:
                with open(os.path.join(cwd, table)) as lines:
                    columns = len(next(lines).split("\t"))
                task = "--score %s 1 2 header-read no-mean-imputation cols=+scoresums --score-col-nums 4%s" % (
                    table, "-%d" % columns if columns > 4 else "")
                output = "plink.sscore"
            command = "%s %s %s --threads %d --out plink" % (genotypes, task, flags, self.options.threads)
            if self.options.cold:
                drop_cache(cwd)
            result = run([self.plink2] + command.split(), cwd, self.options.threads, self.options.timeout)
            self.plink2_runs[key] = (result, os.path.join(cwd, output))
        return self.plink2_runs[key]


PROGRAMS = ("old", "new", "plink2")


def median(values):
    values = sorted(values)
    return values[len(values) // 2] if len(values) % 2 else sum(values[len(values) // 2 - 1:len(values) // 2 + 1]) / 2


def unsaid(case, place):
    """The phrases of case.says that the program did not print."""
    with open(os.path.join(place, ".log"), errors="replace") as log:
        text = log.read()
    return [phrase for phrase in list(case.says) + [case.refuses or ""] if phrase not in text]


def one_case(session, case, programs):
    options, row, checks = session.options, {"case": case.name, "size": case.size, "failed": False}, {}
    genotype = case.steps[-1][1].get("geno", "")
    data = session.data_for(case.size)
    if genotype and not os.path.exists(os.path.join(data, genotype)):
        return dict(row, status="NOT RUN", detail="no %s: plink2 or a score file is missing" % genotype)
    if case.limits[1] and platform.system() != "Linux":
        return dict(row, status="NOT RUN", detail="it can take all memory, and only Linux lets us cap it")
    results, places = {}, {}
    labels = [which for which in PROGRAMS if which in programs]
    # plink2's time for one of 5,000 scores says nothing.
    turn = labels + ["plink2"] * bool(case.plink2 and session.plink2 and case.plink2[1] in (None, case.steps[-1][1].get("score")))
    for r in range(1 if case.size == "small" else options.repeat):
        for which in turn if r % 2 == 0 else turn[::-1]:  # one at a time, there and back, so drift hits all alike
            if which in results and results[which][-1]["code"] != 0:
                continue
            if which == "plink2":
                results.setdefault(which, []).append(session.run_plink2(case, again=True)[0])
                continue
            result, cwd = session.measure(which, programs[which], case, r)
            results.setdefault(which, []).append(result)
            if r == 0:
                places[which] = cwd
                continue
            for kind, path in expected_outputs(which, case).items() if which == "new" and result["code"] == 0 else []:
                first, again = os.path.join(places[which], path), os.path.join(cwd, path)
                if os.path.exists(first) and not (os.path.exists(again) and filecmp.cmp(first, again, shallow=False)):
                    checks["the first run"] = max(checks.get("the first run", (0.0, None)), compare(
                        kind, as_text(first), as_text(again), TOLERANCE[kind]) if os.path.exists(again)
                        else (1.0, "%s is not written every time" % kind), key=lambda found: (found[1] is not None, found[0]))
            shutil.rmtree(cwd, ignore_errors=True)  # what stays goes with the working directory
    paths = {which: {k: os.path.join(places[which], v) for k, v in expected_outputs(which, case).items()}
             for which in labels if places[which]}
    for which, runs in results.items():
        last = runs[-1]
        gone = [os.path.basename(p) for p in paths[which].values() if not os.path.exists(p)] \
            if which in paths and last["code"] == 0 and not case.refuses else []
        row[which] = {"code": "no output" if gone else last["code"], "wall": median([x["wall"] for x in runs]),
                      "cpu": median([x["cpu"] for x in runs]), "mb": max(x["mb"] for x in runs),
                      "walls": [round(x["wall"], 3) for x in runs],
                      "log": "did not write " + ", ".join(gone) if gone else last["log"] if last["code"] else ""}
    code, log = row["new"]["code"], row["new"]["log"]
    silent = unsaid(case, places["new"]) if places["new"] else []
    if silent:
        checks["the message"] = 1.0, "it does not say '%s'" % "', '".join(silent)
    if case.refuses:  # an error message and exit code 1; not a crash, and not a result
        row.update(status="refused" if code == 1 else "NOT REFUSED", detail=log)
    elif code != 0:
        row.update(status="FAILS", detail=log)
    else:
        ours = paths["new"]
        for kind, expected in case.truth.items():
            checks["the true " + kind] = TRUTH[kind](ours[kind], os.path.join(data, expected))
        if case.like:
            checks["the run it must agree with"] = session.compare_like("new", programs["new"], case, places["new"])
        if case.plink2 and session.plink2:
            result, path = session.run_plink2(case)
            check, kind = (compare_pca, "pcs") if case.plink2[1] is None else (compare_plink2, "scores")
            checks["plink2"] = check(ours[kind], path, case.plink2[3]) if result["code"] == 0 \
                else (1.0, "plink2 failed: " + result["log"])
        alone = set(ours) - set(case.truth)
        if case.steps[-1][0] in ("project", "all"):
            alone -= {"pcs", "quality"}
            fitted = expected_outputs("new", Case("", case.size, [("fit", {"geno": genotype}, "")]))["pcs"]
            # Every format holds the same calls as the .bed.
            calls = genotype if genotype.endswith(".bed") or genotype == "person.vcf.gz" else {"small": "split.bed", "large": "cohort.bed"}[case.size]
            for kind, found in compare_projection(ours, os.path.join(places["new"], fitted.replace("hwe_scores.bin", "hwe.json")),
                                                  os.path.join(data, calls)).items():
                checks["the least squares, " + kind] = found
        alone -= set(case.like and expected_outputs("new", Case("", case.size, case.like)) or ()) \
            | {case.plink2 and session.plink2 and ("scores" if case.plink2[1] else "pcs")}
        changed = {}
        if "old" in row and row["old"]["code"] == 0:
            for kind in ours:
                wrong = compare(kind, as_text(paths["old"][kind]), as_text(ours[kind]), TOLERANCE[kind])[1] \
                    if kind in paths["old"] else "not looked for in the old version"
                changed.update({kind: wrong} if wrong else {})
            row["change"] = "; ".join("%s: %s" % pair for pair in sorted(changed.items()))
        row.update(status="CHANGED" if alone & set(changed) else "right" if set(ours) - alone or case.says else "ran",
                   detail="nothing independent checks: " + ", ".join(sorted(alone)) if alone else "")
    if any(wrong for _, wrong in checks.values()) and row["status"] in ("right", "ran", "CHANGED", "refused"):
        row["status"] = "WRONG"
    row.update(checks=checks, failed=row["status"] in ("WRONG", "FAILS", "NOT REFUSED", "CHANGED"))
    for place in places.values():
        if place and not options.keep:
            shutil.rmtree(place, ignore_errors=True)
    return row


def machine(threads):
    """What the times were measured on."""
    kind = platform.processor() or platform.machine()
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as info:
            kind = next((line.split(":", 1)[1].strip() for line in info if line.startswith("model name")), kind)
    return "%d threads, %s, %s" % (threads, kind, "pinned to processors " + " ".join(map(str, PROCESSORS[:threads])) if PROCESSORS else "not pinned")


def report(rows, header):
    lines = ["", header, ""]
    for size in ("small", "large", "huge"):
        chosen = [r for r in rows if r["size"] == size]
        if not chosen:
            continue
        lines += ["## " + size, "", "| case | result | against plink2 | old s | new s | old/new | "
                  "plink2 s | old CPU s | new CPU s | old MB | new MB | plink2 MB |",
                  "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
        for r in chosen:
            show = lambda who, what, form: form % r[who][what] if who in r and r[who].get("code") == 0 else "-"
            ratio = "%.2f" % (r["old"]["wall"] / r["new"]["wall"]) if show("old", "wall", "%s") != "-" \
                and show("new", "wall", "%s") != "-" else "-"
            lines.append("| " + " | ".join([
                r["case"], r["status"], "%.1e" % r["checks"]["plink2"][0] if "plink2" in r.get("checks", {}) else "-",
                show("old", "wall", "%.2f"), show("new", "wall", "%.2f"), ratio, show("plink2", "wall", "%.2f"),
                show("old", "cpu", "%.1f"), show("new", "cpu", "%.1f"), show("old", "mb", "%.0f"),
                show("new", "mb", "%.0f"), show("plink2", "mb", "%.0f")]) + " |")
        times = ["- %s: %s" % (r["case"], "; ".join("%s %s" % (w, " ".join("%.2f" % x for x in r[w]["walls"])) for w in PROGRAMS if w in r))
                 for r in chosen if len(r.get("new", {}).get("walls", ())) > 1]
        if times:
            lines += ["", "The table has the median. Every time in seconds, run one at a time in the order %s, there and back:" % ", ".join(PROGRAMS), ""]
        lines += times + [""]
    notes = []
    for r in rows:
        texts = [r.get("detail"), r.get("change") and "changed: " + r["change"]]
        texts += ["against %s: %s" % (what, wrong or "%.1e" % gap) for what, (gap, wrong) in sorted(r.get("checks", {}).items())
                  if wrong or gap and what != "plink2"]
        notes += ["- %s%s: %s" % ("**FAILED** " if r["failed"] else "", r["case"], text) for text in texts if text]
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    lines += notes + ["", "%d cases: %s. %d failed." % (
        len(rows), ", ".join("%d %s" % (v, k) for k, v in sorted(counts.items())), sum(r["failed"] for r in rows))]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old", help="revision or binary to compare with (default: none)")
    parser.add_argument("--new", default=".", help="revision or binary to check (default: this checkout)")
    parser.add_argument("--size", choices=["small", "large", "all", "huge"], default="all",
                        help="all is small and large")
    parser.add_argument("--only", default="", help="regular expression over case names")
    parser.add_argument("--repeat", type=int, default=4, help="runs of each large case (default 4), an even number")
    parser.add_argument("--cold", action="store_true", help="drop the inputs from the page cache before each run (Linux)")
    parser.add_argument("--threads", type=int, default=len(PROCESSORS) or os.cpu_count())
    parser.add_argument("--timeout", type=int, default=900, help="seconds for one run (default 900)")
    parser.add_argument("--profile", default="release")
    parser.add_argument("--plink2", help="path, or none")
    parser.add_argument("--work", help="working directory (default: a new one under $TMPDIR, removed at the end)")
    parser.add_argument("--keep", action="store_true", help="keep every run's directory")
    parser.add_argument("--json", help="also write every measurement here")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two score files, and nothing else")
    options = parser.parse_args()
    if not options.new or options.old == "":
        parser.error("an empty revision")
    if options.repeat < 1 or options.repeat > 1 and options.repeat % 2:
        parser.error("--repeat must be even, so that no program comes first more often than last")
    self_check()
    if options.compare:
        gap, wrong = compare("scores", *map(as_text, options.compare), tolerance=1e-10)
        print(wrong or "the same people, counts and scores; largest relative difference %.1e" % gap)
        return int(wrong is not None)
    chosen = [c for c in cases() if (c.size == options.size or options.size == "all" and c.size != "huge") and re.search(options.only, c.name)]
    if options.list:
        print("\n".join("%-6s %s" % (c.size, c.name) for c in chosen))
        return 0
    if not chosen:
        sys.exit("no case matches")
    work = options.work and os.path.abspath(options.work) or tempfile.mkdtemp(prefix="gnomon-parity-")
    os.makedirs(work, exist_ok=True)
    try:
        programs = {which: binary(which, spec, options.profile, work)
                    for which, spec in [("old", options.old), ("new", options.new)] if spec}
        session = Session(options, work)
        rows = []
        for case in chosen:
            try:
                row = one_case(session, case, programs)
            except Exception:  # a fault of a check here; the other cases and all times still count
                row = {"case": case.name, "size": case.size, "failed": True, "status": "BROKEN", "detail": traceback.format_exc()[-300:]}
            rows.append(row)
            times = ["%s %s s" % (w, " ".join("%.2f" % x for x in row[w]["walls"])) for w in PROGRAMS if w in row]
            print("%-11s %-45s %s  %s" % (row["status"], case.name, "  ".join(times), (row.get("detail") or "")[:200]), flush=True)
            if options.json:
                with open(options.json, "w") as out:
                    json.dump(rows, out, indent=1)
        revision = lambda spec: spec if spec != "." else git("rev-parse", "--short", "HEAD") + " (this checkout)"
        print(report(rows, "%s%s, %s" % (
            "old %s, new " % revision(options.old) if options.old else "", revision(options.new), machine(options.threads))))
        return int(any(r["failed"] for r in rows))
    finally:
        if not options.work and not options.keep:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
