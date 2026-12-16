#!/usr/bin/env python3
"""Build an old and a new gnomon, run both on the same synthetic data, and compare them.

    python3 benches/parity.py                      everything: 26da4ccd against this checkout
    python3 benches/parity.py --size small         correctness only, a few minutes
    python3 benches/parity.py --only 'score.*bcf'  some cases
    python3 benches/parity.py --size huge          500,000 people
    python3 benches/parity.py --new REV_OR_BINARY --old REV_OR_BINARY
    python3 benches/parity.py --list               the cases
    python3 benches/parity.py --compare A.sscore B.sscore    two outputs you already have

It reports differences in results, wall time, CPU time and peak memory. Scores must be the same bytes
as before, equal the exact answers that parity_data.py works out, and agree with plink2; other results
have the tolerances below. The exit code is 1 if anything fails.

When you change the command line or an output file, change COMMANDS["new"] or OUTPUTS["new"] in the
same commit. When a result changes on purpose, add it to INTENDED; if that mends a fault, take the
fault out of KNOWN. An input that must be refused is a case with refuses=True. Needs Python 3.6 or later and nothing else; plink2 is downloaded on Linux
when it is not on PATH.
"""
import argparse
import array
import filecmp
import gzip
import hashlib
import json
import math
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
import zipfile
from itertools import zip_longest

import parity_data

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OLD = "26da4ccdc175ed3bea725bac6f853bd155aa4392"

# ------------------------------------------------------------------ what each program is told

COMMANDS = {"old": {
    "score": "score {score} {geno} --build 38 --out out",
    "fit": "fit {geno} --build 38",
    "project": "project {geno} --build 38",
    "terms": "terms --sex {geno} --build 38 --out out",
    "all": "all {score} {geno} --build 38 --out out",
    "train": "train {table} --num-pcs {pcs}",
    "infer": "infer {table} --model model.json",
}}
COMMANDS["new"] = dict(COMMANDS["old"])

# Where each command leaves its results, relative to its working directory. {stem} is the genotype
# path without its format's extension.
OUTPUTS = {"old": {
    "score": {"scores": "out.sscore"},
    "fit": {"pcs": "{stem}.hwe_scores.bin", "variance": "{stem}.hwe_summary.tsv"},
    "project": {"pcs": "{stem}.projection_scores.bin"},
    "terms": {"sex": "out.sex.tsv"},
    "all": {"scores": "out.sscore", "pcs": "out.projection_scores.bin", "sex": "out.sex.tsv"},
    "infer": {"predictions": "predictions.tsv"},
}}
OUTPUTS["new"] = {k: dict(v) for k, v in OUTPUTS["old"].items()}

# Results that changed on purpose: (case name pattern, output, reason, what is allowed). What is allowed
# is the digest of the new output, which the report prints; or, where the numbers depend on the
# machine, the largest relative difference. Anything else still fails, and so does an entry for a
# case that no longer differs. No entry excuses a crash, a wrong answer or a disagreement with plink2.
INTENDED = [
]

# Faults of the old program that are still there: (case name pattern, reason). An entry excuses a case
# only while its result is the old one, and fails once the fault is gone.
KNOWN = [
    ("score/.*/dominance", "dominant and recessive weights are scored as additive ones"),
    ("score/.*/compound", "interaction, haplotype and diplotype weights are scored as those of one variant"),
    ("score/.*/other-build", "a GRCh37 score file is scored on GRCh38 genotypes"),
    ("score/joined.vcf/x", "a haploid call counts one copy in a VCF and two in a .bed"),
    ("score/insertions.bed", "it lists 2^40 readings of the site"),
    ("score/people(256|65536).pgen", "sample numbers are read in one byte less than plink2 writes"),
    ("score/(zero.bed|dot.vcf|consumer.txt)", "a site where nobody carries the second allele is not matched"),
    ("score/fixed.pgen", "every record is read one byte late, so people get each other's calls"),
]

# Largest difference allowed, relative to the largest magnitude in the column. Zero means the same bytes.
TOLERANCE = {"scores": 0.0, "unmatched": 0.0, "blocks": 0.0, "pcs": 1e-6, "variance": 1e-6, "sex": 1e-9,
             "predictions": 1e-4}
ALONE_TOLERANCE = 1e-12  # for PCs, with other people in the file or another number of threads
PLINK2_TOLERANCE = 2e-5  # plink2 prints six significant digits
DOSAGE_TOLERANCE = 5e-4  # and stores dosages in steps of 1/16384
PCA_TOLERANCE = 1e-3  # share of a PC's variance outside the space of plink2's PCs; plink2's solver is approximate

# ------------------------------------------------------------------ the cases


class Case(object):
    def __init__(self, name, size, steps, then=(), extra=None, plink2=None, refuses=False, like=None, threads=None,
                 truth=None, says=(), limits=(None, 0), files=()):
        self.name, self.size, self.steps = name, size, steps  # steps: (command, values, flags); the last is timed
        self.then = list(then)        # steps after the timed one, to turn what it wrote into something to compare
        self.like = like              # steps that must give the same people the same result
        self.threads = threads        # for the timed step, when not the usual number
        self.files = files            # (file of the data, where it must be in the empty home)
        self.extra = extra or {}      # further outputs: kind -> path
        self.plink2 = plink2          # (genotype flags, score file or None for a PCA, further flags, tolerance)
        self.truth = truth            # file with the exact scores
        self.says = says              # phrases the program must tell the user
        self.limits = limits          # seconds and GB, for a case that is known to run away
        self.refuses = refuses        # the input is contradictory: a score for it would be made up


def cases():
    out = []

    def add(*args, **kwargs):
        out.append(Case(*args, **kwargs))

    def score(geno, table, flags=""):
        return [("score", {"geno": geno, "score": table}, flags)]

    formats = ["split.bed", "joined.pgen", "joined.vcf", "joined_bgz.vcf.gz", "joined_gz.vcf.gz", "joined.bcf",
               "split.vcf", "shuffled.bed", "beds"]
    joined = "--pfile joined"
    for geno in formats:
        for table in ["clean.tsv", "wide.tsv"]:
            add("score/%s/%s" % (geno, table[:-4]), "small", score(geno, table),
                plink2=(joined, table, "", PLINK2_TOLERANCE), truth=table[:-4] + ".expected")
        add("score/%s/catalog" % geno, "small", score(geno, "catalog", "--unmatched-report unmatched.tsv"),
            extra={"unmatched": "unmatched.tsv"})
        add("score/%s/catalog-keep-sums" % geno, "small",
            score(geno, "catalog", "--keep half.txt --emit-components"))
        add("terms/%s" % geno, "small", [("terms", {"geno": geno}, "")])
    add("score/dosage.vcf/clean", "small", score("dosage.vcf", "clean.tsv"),
        plink2=("--vcf dosage.vcf dosage=DS", "clean.tsv", "", DOSAGE_TOLERANCE), truth="dosage.expected")
    add("score/known.bed", "small", score("known.bed", "known"), truth="known.expected", says=["calls they need disagree"])
    # The converter looks for GRCh38 in its caches, to tell the build.
    add("score/consumer.txt", "small", score("consumer.txt", "clean.tsv", "--reference reference.fa"), truth="consumer.expected",
        files=[("reference.fa", ".cache/convert_genome/refs/hg38.fa"), ("reference.fa.gz", ".cache/check_build/hg38.fa.gz"),
               ("reference.fa", "Library/Caches/com.convert_genome.convert_genome/refs/hg38.fa")])
    # Sites where nobody carries the second allele: named all the same, or as 0 or a dot. For the latter plink2
    # gives the same sums, but leaves weights of the unnamed allele out of its count.
    for geno in ["named.bed", "zero.bed", "dot.vcf"]:
        add("score/" + geno, "small", score(geno, "carried.tsv"), truth="carried.expected")
    add("score/listed_twice.vcf", "small", score("listed_twice.vcf", "listed_twice.tsv"), truth="listed_twice.expected")
    add("score/split.bed/keep", "small", score("split.bed", "clean.tsv", "--keep half.txt"),
        plink2=(joined, "clean.tsv", "--keep half.txt", PLINK2_TOLERANCE), like=score("split.bed", "clean.tsv"))
    add("score/alone.bed", "small", score("alone.bed", "catalog"), like=score("split.bed", "catalog"))
    add("score/split.bed/one-thread", "small", score("split.bed", "catalog"), like=score("split.bed", "catalog"), threads=1)
    add("terms/alone.bed", "small", [("terms", {"geno": "alone.bed"}, "")], like=[("terms", {"geno": "split.bed"}, "")])
    add("score/twice.bed/clean", "small", score("twice.bed", "clean.tsv"),
        plink2=(joined, "clean.tsv", "", PLINK2_TOLERANCE))
    add("score/conflict.bed/clean", "small", score("conflict.bed", "clean.tsv"), refuses=True)
    for geno in ["split.bed", "joined.vcf"]:
        for table in ["dominance", "compound"]:
            add("score/%s/%s" % (geno, table), "small", score(geno, table + ".txt"), truth=table + ".expected")
        add("score/%s/other-build" % geno, "small", score(geno, "other_build.txt"), refuses=True)
        add("score/%s/x" % geno, "small", score(geno, "x.tsv"), plink2=(joined, "x.tsv", "", PLINK2_TOLERANCE),
            truth="x.expected")
    for geno, size in [("people256.bed", "small"), ("people256.pgen", "small"), ("phased.vcf", "small"), ("phased.pgen", "small"),
                       ("people65536.bed", "large"), ("people65536.pgen", "large")]:
        add("score/" + geno, size, score(geno, stem(geno) + ".tsv"), truth=stem(geno) + ".expected")
    add("score/fixed.pgen", "small", score("fixed.pgen", "people256.tsv"), truth="people256.expected")  # of fixed width
    for table in ["few", "clean"]:  # beside a .tbi, so only some of the file need be read
        add("score/indexed.vcf.gz/" + table, "small", score("indexed.vcf.gz", table + ".tsv"), truth=table + ".expected")
    add("score/insertions.bed", "small", score("insertions.bed", "insertions.tsv"), limits=(30, 8))
    for blocks in ["chrom", "blocks.bed"]:
        add("score/split.bed/blocks-" + blocks, "small", score("split.bed", "catalog", "--blocks " + blocks),
            extra={"blocks": "out.sscore.blocks.tsv"})

    fit = lambda geno, flags="": ("fit", {"geno": geno}, "--components 4 " + flags)
    for geno in ["split.bed", "joined.pgen", "joined.vcf", "joined_bgz.vcf.gz", "joined.bcf", "vcfs"]:
        add("fit/%s" % geno, "small", [fit(geno)])
        add("project/%s" % geno, "small", [fit(geno, "--keep half.txt"), ("project", {"geno": geno}, "")])
        add("all/%s" % geno, "small",
            [fit(geno, "--keep half.txt"), ("all", {"geno": geno, "score": "clean.tsv"}, "")])
    add("fit/split.bed/one-thread", "small", [fit("split.bed")], like=[fit("split.bed")], threads=1)
    for name, flags in [("screens", "--maf 0.05 --geno 0.05 --mind 0.2"), ("list", "--list sites.txt"),
                        ("ld", "--ld"), ("ld-sites", "--ld --sites_window 21"), ("markers", "--markers 2000"),
                        ("everything", "--keep half.txt --list sites.txt --maf 0.02 --ld --bp_window 100000")]:
        add("fit/split.bed/" + name, "small", [fit("split.bed", flags)])
        if "--ld" in flags:
            add("project/split.bed/" + name, "small", [fit("split.bed", flags), ("project", {"geno": "split.bed"}, "")])

    # The last fit is on 100 markers, where one person lacks more calls than people do on average.
    project = lambda geno: ("project", {"geno": geno}, "")
    for name, flags in [("", "--keep half.txt"), ("/few-markers", "--keep half.txt --markers 100")]:
        everyone = [fit("split.bed", flags), project("split.bed")]
        add("project/alone.bed" + name, "small", [fit("split.bed", flags + " --out alone"), project("alone.bed")], like=everyone)
        add("project/split.bed%s/one-thread" % name, "small", everyone, like=everyone, threads=1)

    # skewed and raw are the tables of issues 2405 and 2402: 64 people, and a score measured in ten-thousandths.
    for size, name, pcs in [("small", "binary", 2), ("small", "continuous", 2), ("small", "survival", 2),
                            ("large", "skewed", 0), ("large", "raw", 6), ("large", "binary", 6), ("large", "survival", 6)]:
        predict = {"binary": "predict", "continuous": "predict", "survival": "survival_predict"}.get(name, name)
        add("train/" + name, size, [("train", {"table": name + ".tsv", "pcs": pcs}, "")],
            then=[("infer", {"table": predict + ".tsv"}, "")])

    for geno, flag in [("cohort.bed", "--bfile cohort"), ("cohort.pgen", "--pfile cohort")]:
        for table in ["one", "sparse", "hundred"]:
            add("score/%s/%s" % (geno, table), "large", score(geno, table + ".tsv"),
                plink2=(flag, table + ".tsv", "", PLINK2_TOLERANCE))
        add("score/%s/keep-tenth" % geno, "large", score(geno, "one.tsv", "--keep tenth.txt"),
            plink2=(flag, "one.tsv", "--keep tenth.txt", PLINK2_TOLERANCE))
        add("fit/%s" % geno, "large", [fit(geno, "--list autosomes.txt")],
            plink2=(flag, None, "--autosome", PCA_TOLERANCE))
        add("project/%s" % geno, "large", [fit(geno, "--keep tenth.txt"), ("project", {"geno": geno}, "")])
        add("terms/%s" % geno, "large", [("terms", {"geno": geno}, "")])
    add("fit/cohort.bed/ld", "large", [fit("cohort.bed", "--ld")])
    for geno, flag in [("tenth.vcf.gz", "--vcf tenth.vcf.gz --update-sex sex.txt"),
                       ("tenth.bcf", "--bcf tenth.bcf --update-sex sex.txt")]:
        for table in ["one", "hundred", "sparse"]:
            add("score/%s/%s" % (geno, table), "large", score(geno, table + ".tsv"),
                plink2=(flag, table + ".tsv", "", PLINK2_TOLERANCE))
        add("terms/%s" % geno, "large", [("terms", {"geno": geno}, "")])
    add("fit/tenth.vcf.gz", "large", [fit("tenth.vcf.gz")])
    add("score/tenth.bed/5000-scores", "large", score("tenth.bed", "many"))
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
        archive = path + ".zip"
        sh(["curl", "-fsSL", "-o", archive, PLINK2_URL])
        with open(archive, "rb") as data:
            if hashlib.sha256(data.read()).hexdigest() != PLINK2_SHA256:
                sys.exit("the plink2 download does not match its recorded checksum")
        with zipfile.ZipFile(archive) as z, open(path + ".part", "wb") as out:
            out.write(z.read("plink2"))
        os.chmod(path + ".part", 0o755)
        os.rename(path + ".part", path)
    return path


# ------------------------------------------------------------------ running

# A tiny parent, so that ru_maxrss is the program's and not inherited from this script's own heap.
MEASURE = """
import json, os, resource, sys, time
start = time.time()
pid = os.fork()
if pid == 0:
    try:
        if int(sys.argv[2]): resource.setrlimit(resource.RLIMIT_AS, (int(sys.argv[2]) << 30,) * 2)
        os.execv(sys.argv[3], sys.argv[3:])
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
        process = subprocess.Popen([sys.executable, "-S", "-c", MEASURE, note, str(gigabytes)] + command, cwd=cwd, env=env,
                                   stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            process.wait(timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            return {"code": "timeout", "wall": float(timeout), "cpu": 0.0, "mb": 0.0, "log": "over %d s" % timeout}
    with open(note) as result:
        result = json.load(result)
    with open(log, errors="replace") as text:
        lines = [l.strip() for l in text.read().replace("\r", "\n").splitlines() if l.strip()]
    errors = [l for l in lines if re.search(r"error|panicked|not |refus", l, re.I)] or lines
    result["log"] = " | ".join(errors[-3:])[-600:]
    return result


def link_tree(source, target, words=None):
    """Hard links, so a program that writes beside its input writes in its own directory. With words,
    those of a command line, only the files it names."""
    os.makedirs(target, exist_ok=True)
    for name in os.listdir(source):
        if words is not None and not any(name == w or name.startswith(stem(w) + ".") for w in words):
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
    return (COMMANDS[which][command].format(**values) + " " + flags).split()


def expected_outputs(which, case):
    command, values, _ = (case.then or case.steps)[-1]
    found = {k: v.format(stem=stem(values.get("geno", ""))) for k, v in OUTPUTS[which][command].items()}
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
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def is_exact(name):
    name = name.lstrip("#")
    return name in ("FID", "IID", "sample_id", "Sex") or name.endswith(("_CT", "_Valid", "_Het")) or "MISSING" in name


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


def digest(lines):
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]


def judge(kind, old, new, entry):
    """(gap, what is wrong, why the change is allowed) for one output. old and new are functions that give its lines."""
    if all(a == b for a, b in zip_longest(old(), new())):
        return 0.0, entry and "INTENDED lists a change that is not there", None
    gap, wrong = compare(kind, old(), new(), TOLERANCE[kind])
    if not wrong and TOLERANCE[kind] == 0:
        wrong = "the same values, written differently"
    if not wrong:
        return gap, entry and "INTENDED lists a change that is not there", None
    if entry and (gap <= entry[3] if isinstance(entry[3], float) else digest(new()) == entry[3]):
        return gap, None, entry[2]
    return gap, "%s%s [new output %s]" % ("not the change INTENDED allows: " if entry else "", wrong, digest(new())), None


def self_check():
    """The comparison must reject what it exists to catch, or a pass means nothing."""
    table = ["#N\tx", "#IID\tA_AVG\tA_MISSING_PCT", "p\t0.5\t1.5", "q\t-0.25\t0.0"]
    pcs = ["#IID\tPC1", "p\t1.0", "q\t-2.0"]
    good = [("scores", table, table), ("pcs", pcs, ["#IID\tPC1", "p\t-1.0", "q\t2.0"])]
    bad = [("scores", table, table[:2] + ["p\t0.500000001\t1.5", table[3]]),
           ("scores", table, table[:2] + ["p\t0.5000000000000001\t1.5", table[3]]),
           ("scores", table, table[:2] + ["p\t0.5\t1.6", table[3]]), ("scores", table, table[:3]),
           ("scores", table, ["#N\ty"] + table[1:]), ("scores", table, [table[0], table[1], table[3], table[2]]),
           ("scores", table, table[:2] + ["p\tNaN\t1.5", table[3]]), ("scores", table[:2], table[:2]),
           ("pcs", pcs, ["#IID\tPC1", "p\t-1.0", "q\t-2.0"])]
    for kind, a, b in good:
        assert compare(kind, a, b, TOLERANCE[kind])[1] is None, (kind, a, b)
    for kind, a, b in bad:
        assert compare(kind, a, b, TOLERANCE[kind])[1], (kind, a, b)
    new = table[:2] + ["p\t0.75\t1.5", table[3]]
    for changed, entry, passes in [
            (new, None, False), (new, digest(new), True), (new, digest(table), False), (new, 0.6, True), (new, 0.4, False),
            (table, None, True), (table, digest(table), False), (table[:2] + ["p\t0.50\t1.5", table[3]], None, False)]:
        entry = entry and ("", "scores", "a reason", entry)
        assert (judge("scores", lambda: table, lambda: changed, entry)[1] is None) == passes, (changed, entry)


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
            if ours[person][name] != value:
                gap = abs(ours[person][name] - value) / (abs(value) or 1.0)
                if gap >= worst:
                    worst, wrong = gap, "%s of %s is %r, not %r" % (name, person, ours[person][name], value)
    return worst, wrong


def compare_plink2(sscore, plink, tolerance):
    """gnomon's average is the sum over the called sites divided by their number; plink2's count is of alleles."""
    ours, theirs = averages(sscore), {}
    names = [n[:-4] for n in next(iter(ours.values())) if n.endswith("_AVG")]
    lines = [l.split("\t") for l in as_text(plink)]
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
            gap = abs(values[i] - mine[person]) / size
            if gap > worst:
                worst, where = gap, "%s of %s: gnomon %r, plink2 %r" % (name, person, mine[person], values[i])
    return worst, where if worst > tolerance else None


def compare_pca(pcs, eigenvectors, tolerance):
    """The share of each PC that plink2's PCs do not span. Its eigenvectors are orthonormal."""
    ours = {l[0]: list(map(float, l[1:])) for l in (t.split("\t") for t in as_text(pcs)) if l[0] != "#IID"}
    rows = [l.split("\t") for l in as_text(eigenvectors)]
    first = rows[0].index("PC1")
    theirs = {r[rows[0].index("IID") if "IID" in rows[0] else 0]: list(map(float, r[first:])) for r in rows[1:]}
    if set(ours) != set(theirs):
        return 1.0, "other people than plink2: %d against %d" % (len(ours), len(theirs))
    people, outside = sorted(ours), []
    for c in range(len(ours[people[0]])):
        column = [ours[p][c] for p in people]
        inside = sum(sum(x * theirs[p][k] for x, p in zip(column, people)) ** 2 for k in range(len(rows[1]) - first))
        outside.append(max(0.0, 1.0 - inside / sum(x * x for x in column)))
    worst = max(outside)
    return worst, "%.2g of PC%d lies outside plink2's PCs" % (worst, outside.index(worst) + 1) if worst > tolerance else None


# ------------------------------------------------------------------ the whole comparison

def data_digest(root):
    """Of the files parity_data.py wrote, unpacked, because compressors differ."""
    total = hashlib.sha256()
    for base, folders, names in os.walk(root):
        folders.sort()
        for name in sorted(names):
            path = os.path.join(base, name)
            with (gzip.open if name.endswith((".gz", ".bcf")) else open)(path, "rb") as data:
                total.update(os.path.relpath(path, root).encode() + b"\0" + data.read())
    return total.hexdigest()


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
                made = data_digest(root) if size == "small" else ""
                self.convert(size, root)
                for base, _, names in os.walk(root):
                    for name in names:
                        os.chmod(os.path.join(base, name), 0o444)
                print("data: %s in %.0f s" % (root, time.time() - start))
                with open(root + ".done", "w") as done:
                    done.write(made)
            self.data[size] = root
        return self.data[size]

    def convert(self, size, root):
        """Only plink2 can write a PGEN; without it those cases are reported as not run."""
        if self.plink2 is None:
            return
        steps = {"small": ["--vcf joined.vcf --update-sex sex.txt --split-par hg38 --make-pgen --out joined",
                           "--bfile people256 --make-pgen --out people256",
                           "--bfile people256 --make-pgen format=2 --out fixed", "--vcf phased.vcf --make-pgen --out phased"],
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
                people = {line.split("\t", 1)[0] for line in as_text(os.path.join(place, path))}
                theirs = (l for l in as_text(os.path.join(other, paths[kind])) if l[0] == "#" or l.split("\t", 1)[0] in people)
                # As scores: the model is the same, so even the sign of a PC must be.
                gap, wrong = compare("scores", theirs, as_text(os.path.join(place, path)), min(TOLERANCE[kind], ALONE_TOLERANCE))
                worst = max(worst, gap)
        return worst, wrong

    def run_plink2(self, case):
        genotypes, table, flags, tolerance = case.plink2
        key = (case.size, genotypes, table, flags)
        if key not in self.plink2_runs:
            cwd = os.path.join(self.work, "plink2-%d" % len(self.plink2_runs))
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
            result = run([self.plink2] + command.split(), cwd, self.options.threads, self.options.timeout)
            self.plink2_runs[key] = (result, os.path.join(cwd, output))
        return self.plink2_runs[key]


def median(values):
    values = sorted(values)
    return values[len(values) // 2] if len(values) % 2 else sum(values[len(values) // 2 - 1:len(values) // 2 + 1]) / 2


def unsaid(case, place):
    """The phrases of case.says that the program did not print."""
    with open(os.path.join(place, ".log"), errors="replace") as log:
        text = log.read()
    return [phrase for phrase in case.says if phrase not in text]


def settle(row):
    """Apply KNOWN to a finished case."""
    reason = next((why for pattern, why in KNOWN if re.match("(?:%s)$" % pattern, row["case"])), None)
    if reason and not row["failed"]:
        row.update(failed=True, detail="KNOWN lists a fault that is gone: " + reason)
    elif reason and row["status"] in ("identical", "NOT REFUSED", "BOTH FAIL"):
        row.update(failed=False, status="known fault", detail=reason)
    return row


def one_case(session, case, programs, golden, saved):
    options, row = session.options, {"case": case.name, "size": case.size}
    genotype = case.steps[-1][1].get("geno", "")
    data = session.data_for(case.size)
    if genotype and not os.path.exists(os.path.join(data, genotype)):
        return dict(row, status="NOT RUN", failed=False, detail="no plink2 to write " + genotype)
    if case.limits[1] and platform.system() != "Linux":
        return dict(row, status="NOT RUN", failed=False, detail="it can take all memory, and only Linux lets us cap it")
    results, places, checks = {}, {}, {}
    repeats = 1 if case.size == "small" else options.repeat
    labels = [w for w in ("old", "new") if w in programs]
    for r in range(repeats):
        for which in labels if r % 2 == 0 else labels[::-1]:  # alternate the order, so drift hits both
            result, cwd = session.measure(which, programs[which], case, r)
            results.setdefault(which, []).append(result)
            if r == 0:
                places[which] = cwd
                continue
            for kind, path in expected_outputs(which, case).items() if result["code"] == 0 else []:
                first, again = os.path.join(places[which], path), os.path.join(cwd, path)
                if os.path.exists(first) and not (os.path.exists(again) and filecmp.cmp(first, again, shallow=False)):
                    wrong = compare(kind, as_text(first), as_text(again), TOLERANCE[kind])[1] if os.path.exists(again) \
                        else "not written every time"
                    if wrong:
                        checks.setdefault("the first run", {})[which] = (1.0, "%s, run %d: %s" % (kind, r + 1, wrong))
            shutil.rmtree(cwd)
        if any(runs[-1]["code"] != 0 for runs in results.values()):
            break  # so the last run of each is the one that failed
    for which, runs in results.items():
        row[which] = {"code": runs[-1]["code"], "wall": median([x["wall"] for x in runs]),
                      "cpu": median([x["cpu"] for x in runs]), "mb": max(x["mb"] for x in runs),
                      "walls": [round(x["wall"], 3) for x in runs], "log": runs[-1]["log"] if runs[-1]["code"] else ""}

    if case.refuses:  # an error message and exit code 1; not a crash, and not a result
        refused = row["new"]["code"] in (1, 2)
        silent = unsaid(case, places["new"]) if refused else []
        return settle(dict(row, status="refused" if refused else "NOT REFUSED", failed=not refused or bool(silent),
                           detail="; ".join(["it does not say '%s'" % phrase for phrase in silent] + [row["new"]["log"]])))
    if golden is not None and case.name not in golden["cases"]:
        return dict(row, status="NOT STORED", failed=True, detail="store the old results again, with --save")

    def texts(which):
        """kind -> function giving the lines of that output."""
        if which == "old" and golden is not None:
            entry = golden["cases"][case.name]
            return entry and {k: (lambda s=golden["texts"][v]: s.split("\n")) for k, v in entry.items()}
        if which not in row or row[which]["code"] != 0:
            return None
        paths = {k: os.path.join(places[which], v) for k, v in expected_outputs(which, case).items()}
        gone = [v for v in paths.values() if not os.path.exists(v)]
        if gone:
            row[which].update(code="no output", log="did not write " + ", ".join(map(os.path.basename, gone)))
            return None
        return {k: (lambda p=v: as_text(p)) for k, v in paths.items()}

    old, new = texts("old"), texts("new")
    if saved is not None:
        entry = saved["cases"][case.name] = {}
        for kind, lines in (old or {}).items():
            text = "\n".join(lines())
            digest = hashlib.sha256(text.encode()).hexdigest()[:16]
            saved["texts"][digest] = text
            entry[kind] = digest
    if new is None:
        both = old is None
        row.update(status="BOTH FAIL" if both else "NEW FAILS",
                   detail="new: " + row.get("new", {}).get("log", "") if "new" in row else "")
    elif old is None:
        row.update(status="OLD FAILS", detail="old: " + (row["old"]["log"] if "old" in row else "it failed when it was stored"))
    else:
        entries = {e[1]: e for e in INTENDED if re.match("(?:%s)$" % e[0], case.name)}
        problems = ["%s: %s" % (k, "no longer written" if k in old else "INTENDED names it, but it is not an output")
                    for k in sorted(set(old) | set(entries)) if k not in new or k not in old]
        verdicts = {k: judge(k, old[k], new[k], entries.get(k)) for k in sorted(set(old) & set(new))}
        problems += ["%s: %s" % (k, wrong) for k, (_, wrong, _) in verdicts.items() if wrong]
        row["intended"] = "; ".join("%s: %s" % (k, why) for k, (_, _, why) in verdicts.items() if why)
        row["gap"] = max(gap for gap, _, _ in verdicts.values()) if verdicts else 1.0
        row.update(status="DIFFERENT" if problems else "intended" if row["intended"] else "same" if row["gap"] else "identical",
                   detail="; ".join(problems))
    worked = [w for w in labels if row[w]["code"] == 0]
    path_of = lambda which, kind: os.path.join(places[which], expected_outputs(which, case)[kind])
    if case.truth:
        checks["the exact answer"] = {w: compare_truth(path_of(w, "scores"), os.path.join(data, case.truth)) for w in worked}
    for which in worked:
        for phrase in unsaid(case, places[which]):
            checks.setdefault("the message", {})[which] = (1.0, "it does not say '%s'" % phrase)
    if case.like:
        checks["the run it must agree with"] = {w: session.compare_like(w, programs[w], case, places[w]) for w in worked}
    if case.plink2 and session.plink2 and new is not None:
        result, path = session.run_plink2(case)
        row["plink2"] = {k: result[k] for k in ("code", "wall", "cpu", "mb")}
        if result["code"] != 0:
            checks["plink2"] = {"new": (1.0, "plink2 failed: " + result["log"])}
        else:
            check, kind = (compare_pca, "pcs") if case.plink2[1] is None else (compare_plink2, "scores")
            checks["plink2"] = {w: check(path_of(w, kind), path, case.plink2[3]) for w in worked}
    for place in places.values():
        if place and not options.keep:
            shutil.rmtree(place)
    row["checks"] = checks
    row["failed"] = row["status"] in ("NEW FAILS", "BOTH FAIL", "DIFFERENT") or any(c.get("new", (0, None))[1] for c in checks.values())
    return settle(row)


def report(rows, header):
    lines = ["", header, ""]
    for size in ("small", "large", "huge"):
        chosen = [r for r in rows if r["size"] == size]
        if not chosen:
            continue
        lines += ["## " + size, "", "| case | result | largest gap | against plink2 | old s | new s | old/new | "
                  "plink2 s | old CPU s | new CPU s | old MB | new MB | plink2 MB |",
                  "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
        for r in chosen:
            show = lambda who, what, form: form % r[who][what] if who in r and r[who].get("code") == 0 else "-"
            ratio = "%.2f" % (r["old"]["wall"] / r["new"]["wall"]) if show("old", "wall", "%s") != "-" \
                and show("new", "wall", "%s") != "-" else "-"
            lines.append("| " + " | ".join([
                r["case"], r["status"], "%.1e" % r["gap"] if "gap" in r else "-",
                "%.1e" % r["checks"]["plink2"]["new"][0] if "new" in r.get("checks", {}).get("plink2", {}) else "-",
                show("old", "wall", "%.2f"), show("new", "wall", "%.2f"), ratio, show("plink2", "wall", "%.2f"),
                show("old", "cpu", "%.1f"), show("new", "cpu", "%.1f"), show("old", "mb", "%.0f"),
                show("new", "mb", "%.0f"), show("plink2", "mb", "%.0f")]) + " |")
        lines.append("")
    notes = []
    for r in rows:
        texts = [r.get("detail"), r.get("intended") and "intended: " + r["intended"]]
        texts += ["%s against %s: %s" % (which, what, wrong or "%.1e" % gap) for what, found in sorted(r.get("checks", {}).items())
                  for which, (gap, wrong) in sorted(found.items()) if wrong or gap and what != "plink2"]
        notes += ["- %s%s: %s" % ("**FAILED** " if r["failed"] else "", r["case"], text) for text in texts if text]
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    lines += notes + ["", "%d cases: %s. %d failed." % (
        len(rows), ", ".join("%d %s" % (v, k) for k, v in sorted(counts.items())), sum(r["failed"] for r in rows))]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old", default=OLD, help="revision or binary (default: %(default).8s)")
    parser.add_argument("--new", default=".", help="revision or binary (default: this checkout)")
    parser.add_argument("--size", choices=["small", "large", "all", "huge"], default="all",
                        help="all is small and large")
    parser.add_argument("--only", default="", help="regular expression over case names")
    parser.add_argument("--repeat", type=int, default=3, help="runs of each large case (default 3; the median is reported)")
    parser.add_argument("--cold", action="store_true", help="drop the inputs from the page cache before each run (Linux)")
    parser.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity")
                        else os.cpu_count())
    parser.add_argument("--timeout", type=int, default=900, help="seconds for one run (default 900)")
    parser.add_argument("--profile", default="release")
    parser.add_argument("--plink2", help="path, or none")
    parser.add_argument("--work", help="working directory (default: a new one under $TMPDIR, removed at the end)")
    parser.add_argument("--keep", action="store_true", help="keep every run's directory")
    parser.add_argument("--json", help="also write every measurement here")
    parser.add_argument("--save", help="store the old program's small results in this file")
    parser.add_argument("--stored", help="compare with the results in this file instead of running an old program")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--compare", nargs=2, metavar=("OLD", "NEW"), help="compare two score files, and nothing else")
    options = parser.parse_args()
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
    for entry in INTENDED + KNOWN:
        if not any(re.match("(?:%s)$" % entry[0], c.name) for c in cases()):
            sys.exit("INTENDED or KNOWN names no case: " + entry[0])
    work = options.work and os.path.abspath(options.work) or tempfile.mkdtemp(prefix="gnomon-parity-")
    os.makedirs(work, exist_ok=True)
    golden = saved = None
    if options.stored:
        with gzip.open(options.stored, "rt") as stored:
            golden = json.load(stored)
    if options.save:
        if options.old != OLD or options.size != "small" or options.only:
            sys.exit("--save stores every small result of %.8s and nothing else; a changed result goes in INTENDED" % OLD)
        saved = {"commit": OLD, "command": " ".join(sys.argv), "cases": {}, "texts": {}}
    try:
        programs = {} if golden else {"old": binary("old", options.old, options.profile, work)}
        programs["new"] = binary("new", options.new, options.profile, work)
        session = Session(options, work)
        if golden or saved:
            with open(session.data_for("small") + ".done") as done:
                made = done.read()
            if golden and golden["data"] != made:
                sys.exit("the generated data is not what the stored results were made from: store them again, with --save")
            if saved:
                saved["data"] = made
        rows = []
        for case in chosen:
            row = one_case(session, case, programs, golden, saved)
            rows.append(row)
            time_of = lambda who: "%.2f s" % row[who]["wall"] if who in row else "-"
            print("%-10s %-45s old %s  new %s  %s" % (row["status"], case.name, time_of("old"), time_of("new"),
                                                    (row.get("detail") or "")[:200]), flush=True)
            if options.json:
                with open(options.json, "w") as out:
                    json.dump(rows, out, indent=1)
        revision = lambda spec: spec if spec != "." else git("rev-parse", "--short", "HEAD") + " (this checkout)"
        print(report(rows, "old %s, new %s, %d threads, %s" % (
            "stored results of %.8s" % golden["commit"] if golden else revision(options.old), revision(options.new),
            options.threads, platform.node())))
        if saved:
            with gzip.GzipFile(options.save, "wb", mtime=0) as out:
                out.write(json.dumps(saved, sort_keys=True).encode())
        return int(any(r["failed"] for r in rows))
    finally:
        if not options.work and not options.keep:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
