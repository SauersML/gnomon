#!/usr/bin/env python3
"""How long scoring a compressed VCF or BCF takes next to only decompressing it.

    python3 benches/compressed.py                        this checkout
    python3 benches/compressed.py --old REV_OR_BINARY    the same, next to another version
    python3 benches/compressed.py --new REV_OR_BINARY    not this checkout
    python3 benches/compressed.py --threads 1 4 16       as many processors, each time

The files hold calls of 3,200 people at 1,000,000 records, and calls with dosages at 300,000, each as a
VCF.gz and as a BCF: 13 and 9 GB of text. One score weighs every record and one every fiftieth.

Decompressing inflates every block on all processors and holds it to its checksum. The programs run one at
a time on the same processors, in the order decompression, old, new, new, old, decompression, and so on, and
read files that are in memory. The report has the median and every single time. The exit code is 1 if two
runs of a case give other scores, or if --most is given and scoring takes more than that many
decompressions.

Needs Python 3.6 or later and 5 GB of disk.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import parity

CASES = [(calls, form, score) for calls in ("calls", "doses") for form in ("vcf.gz", "bcf") for score in ("all", "few")]


def helper():
    """Builds the program that makes the files and decompresses them."""
    command = ["cargo", "build", "--release", "--bench", "compressed", "--message-format", "json-render-diagnostics"]
    print("+ " + " ".join(command), flush=True)
    lines = subprocess.check_output(command, cwd=parity.ROOT, universal_newlines=True).splitlines()
    # Cargo builds gnomon beside a benchmark and names it too.
    built = [message["executable"] for message in map(json.loads, lines)
             if message.get("executable") and message["target"]["name"] == "compressed"]
    return built[0]


def scores_of(program, data, case, place, threads):
    """Scores a case in a directory of its own. Gives what it took and what it wrote."""
    calls, form, score = case
    os.makedirs(place)
    names = ["%s.%s" % (calls, form), "%s.%s.tsv" % (calls, score)]
    # Read where they lie: a link is a change to the file, for which a network disk drops it from memory.
    genotypes, weights = (os.path.join(data, name) for name in names)
    took = parity.run([program, "score", weights, genotypes, "--build", "38", "--out", "out"], place, threads, 3600)
    if took["code"] != 0:
        sys.exit("%s: %s" % (" ".join(names), took["log"]))
    with open(os.path.join(place, "out.sscore"), "rb") as out:
        written = out.read()
    shutil.rmtree(place)
    rows = [line.split(b"\t") for line in written.splitlines() if not line.startswith(b"##")]
    if len(set(row[rows[0].index(b"SCORE_AVG")] for row in rows[1:])) < 1000:
        sys.exit("%s: the score is not of these calls" % " ".join(names))
    return took, written


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old")
    parser.add_argument("--new", default=".")
    parser.add_argument("--threads", type=int, nargs="+", default=[len(parity.PROCESSORS) or os.cpu_count()])
    parser.add_argument("--rounds", type=int, default=2, help="of two runs each")
    parser.add_argument("--records", type=int, nargs=2, default=[1000000, 300000], help="with calls, and with dosages")
    parser.add_argument("--most", type=float, help="decompressions that scoring may take")
    options = parser.parse_args()
    work = tempfile.mkdtemp(prefix="gnomon-compressed-")
    wrong = 0
    try:
        tool = helper()
        programs = [(name, parity.binary(name, spec, "release", work))
                    for name, spec in (("old", options.old), ("new", options.new)) if spec]
        data = os.path.join(work, "data")
        parity.sh([tool, "make", data] + list(map(str, options.records)))
        for threads in options.threads:
            print("\n" + parity.machine(threads))
            for case in CASES:
                times = {name: [] for name in ["decompressed"] + [name for name, _ in programs]}
                seen = set()
                order = [("decompressed", None)] + programs
                # The first run brings the file into memory and does not count.
                for name, program in order[:1] + (order + order[::-1]) * options.rounds:
                    if program:
                        took, written = scores_of(program, data, case, os.path.join(work, "run"), threads)
                        seen.add(written)
                    else:
                        took = parity.run([tool, "inflate", os.path.join(data, "%s.%s" % case[:2]), str(threads), "check"],
                                          work, threads, 3600)
                        if took["code"] != 0:
                            sys.exit(took["log"])
                    times[name].append(took)
                del times["decompressed"][0]
                floor = parity.median([took["wall"] for took in times["decompressed"]])
                print("%s.%s, %s weights%s" % (case + ("" if len(seen) == 1 else ": THE SCORES DIFFER",)))
                wrong += len(seen) != 1
                for name in times:
                    wall, cpu = (parity.median([took[key] for took in times[name]]) for key in ("wall", "cpu"))
                    each = " ".join("%.2f" % took["wall"] for took in times[name])
                    print("  %-12s %6.2f s, %5.2f times  (%s)  %6.1f s of processors, %4.0f MB"
                          % (name, wall, wall / floor, each, cpu, max(took["mb"] for took in times[name])), flush=True)
                    wrong += name == "new" and options.most is not None and wall > options.most * floor
    finally:
        shutil.rmtree(work, ignore_errors=True)
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
