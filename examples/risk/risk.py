#!/usr/bin/env python3
"""From genotypes and a polygenic score to calibrated risks.

    python3 risk.py --scores PGS000018 --pca-model hwe_1kg_hgdp_gsa_v3 --build 38 \\
        --train cohort --outcomes outcomes.tsv --new people --out results

For the training cohort and for the new people alike it runs `gnomon score`, `gnomon project` and
`gnomon sex`, and joins the three into one table. Then `gnomon train` learns the risk from the cohort,
and `gnomon infer` writes that of the new people to results/risk.predictions.tsv.

Run the same command again after an interruption: gnomon gives a file its name only once it is complete,
so a step whose file is there is skipped. The folder remembers its inputs and refuses others.
Needs gnomon and Python 3.6 or newer, nothing else.
"""
import argparse
import array
import csv
import json
import os
import struct
import subprocess
from pathlib import Path

FILESET = (".bed", ".bim", ".fam", ".pgen", ".pvar", ".psam")
SEX = {"male": "1", "female": "0"}


def read_table(path):
    """The rows of a .tsv or .csv by their sample_id."""
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file, delimiter="," if str(path).endswith(".csv") else "\t"))
    if not rows or "sample_id" not in rows[0]:
        raise SystemExit(f"{path} needs a header with a sample_id column, and at least one person")
    people = {row.pop("sample_id"): row for row in rows}
    if len(people) != len(rows):
        raise SystemExit(f"{path} lists a sample_id twice")
    return people


def read_scores(path, name):
    """Each person's score from an .sscore, without those who have no call at any of its variants."""
    header, rows = [], []
    with open(path) as lines:
        for line in lines:
            cells = line.rstrip("\n").split("\t")
            if line.startswith("#"):
                header = cells  # the last of these lines names the columns
            else:
                rows.append(cells)
    names = [column[:-len("_AVG")] for column in header if column.endswith("_AVG")]
    if name is None and len(names) == 1:
        name = names[0]
    if name not in names:
        raise SystemExit(f"--score has to name one of the scores in {path}: {', '.join(names)}")
    value, missing = header.index(name + "_AVG"), header.index(name + "_MISSING_PCT")
    return {row[0]: row[value] for row in rows if float(row[missing]) < 100}


def read_components(path, count):
    """Each person's first COUNT coordinates from a .projection_scores.bin, laid out as its .metadata.json
    says, without those who have too few calls to be placed."""
    data = Path(path).read_bytes()
    magic, version, rows, columns, kind = struct.unpack_from("<8sIQQI", data)
    if (magic, version, kind) != (b"GNPRJ001", 3, 1):
        raise SystemExit(f"{path} is not a matrix that this script can read")
    if columns < count:
        raise SystemExit(f"the PCA model has {columns} components, fewer than --num-pcs {count}")
    values = array.array("d", data[32:32 + 8 * rows * columns])
    ids = 32 + 8 * rows * columns + 32
    ends = struct.unpack_from(f"<{rows + 1}Q", data, ids)
    text = data[ids + 8 * (rows + 1):]
    placed = {}
    for row in range(rows):
        point = [values[row + rows * column] for column in range(count)]
        if all(x == x for x in point):  # NaN is not equal to itself
            placed[text[ends[row]:ends[row + 1]].decode()] = [repr(x) for x in point]
    return placed


def join(prefix, args, extra):
    """Writes PREFIX.tsv, the table for `train` or `infer`, and PREFIX.left_out.tsv with who is not in it and
    why. EXTRA holds the outcomes, ages and covariates by person; None if there are none."""
    if Path(prefix + ".tsv").exists():
        return
    score = read_scores(prefix + ".sscore", args.score)
    points = read_components(prefix + ".projection_scores.bin", args.num_pcs)
    with open(prefix + ".sex.tsv", newline="") as file:
        sex = {row["IID"]: SEX.get(row["Sex"]) for row in csv.DictReader(file, delimiter="\t")}
    header = ["sample_id", "score", "sex"] + [f"PC{i + 1}" for i in range(args.num_pcs)]
    more = list(next(iter(extra.values()))) if extra else []
    if set(more) & set(header):
        raise SystemExit(f"leave these columns out, they come from the genotypes: {', '.join(set(more) & set(header))}")
    kept, left_out = [], []
    for person in sex:
        reasons = [why for why, lacks in (
            ("no call at the score's variants", person not in score),
            ("too few calls to place on the PCs", person not in points),
            ("sex unknown", sex[person] is None),
            ("not in the table", extra is not None and person not in extra)) if lacks]
        if reasons:
            left_out.append([person, "; ".join(reasons)])
        else:
            kept.append([person, score[person], sex[person], *points[person], *(extra[person].values() if extra else [])])
    tables = {prefix + ".left_out.tsv": [["sample_id", "reason"]] + left_out, prefix + ".tsv": [header + more] + kept}
    for path, rows in tables.items():
        with open(path + ".partial", "w", newline="") as file:
            csv.writer(file, delimiter="\t", lineterminator="\n").writerows(rows)
        os.replace(path + ".partial", path)
    print(f"{prefix}.tsv: {len(kept)} people; {len(left_out)} left out, see {prefix}.left_out.tsv", flush=True)


def compare_scores(train, new, score):
    """Warns where the genotypes of the two groups lack different parts of a score: that alone moves the scores."""
    lost = []
    for prefix in (train, new):
        with open(prefix + ".matched.tsv", newline="") as file:
            lost.append({row["#score"]: float(row["unmatched_weight_share"]) for row in csv.DictReader(file, delimiter="\t")})
    for name in lost[0]:
        cohort, others = (f"{group[name]:.1%}" for group in lost)
        if score in (None, name) and cohort != others:
            print(f"Warning: of the weight of {name}, {cohort} is lost in the cohort and {others} in the new people. "
                  "Their risks are off by what that does to the score. Use genotypes with the same variants for both", flush=True)


def files_of(name):
    """Size and time of every file that an argument stands for: enough to notice that one was replaced."""
    if os.path.isdir(name):
        found = sorted(entry.path for entry in os.scandir(name) if entry.is_file())
    elif os.path.isfile(name):
        found = [name]
    else:
        found = [name + suffix for suffix in FILESET if os.path.isfile(name + suffix)]
    return [[path, os.stat(path).st_size, os.stat(path).st_mtime_ns] for path in found]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add = parser.add_argument
    add("--scores", required=True, help="score file, directory of them, or PGS Catalog ID")
    add("--score", metavar="NAME", help="which score to use, where there are several")
    add("--pca-model", required=True, help="built-in model, or the .hwe.json of a `gnomon fit`")
    add("--num-pcs", type=int, default=6, help="leading components that the risk may depend on [default: 6]")
    add("--train", required=True, metavar="GENOTYPES", help="the cohort with known outcomes")
    add("--outcomes", required=True, metavar="TABLE", help="its .tsv or .csv: sample_id with phenotype, or with age_entry, "
        "age_exit, event_target and event_competing; covariates and weights if there are any")
    add("--new", required=True, metavar="GENOTYPES", help="the people whose risk is wanted")
    add("--about", metavar="TABLE", help="their covariates and, after survival training, age_entry and age_exit")
    add("--covariates", metavar="COLUMN,...", help="columns of both tables that the risk may depend on")
    add("--build", choices=("37", "38"), help="genome build of all genotypes, where the files do not tell it")
    add("--out", required=True, metavar="FOLDER")
    add("--gnomon", default="gnomon", help="the program [default: the one on the PATH]")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    version = subprocess.check_output([args.gnomon, "--version"], universal_newlines=True).strip()
    inputs = {name: [value, files_of(str(value))] for name, value in vars(args).items() if name != "out"}
    inputs["version of gnomon"] = version
    record = Path(args.out, "inputs.json")
    if record.exists():
        before = json.loads(record.read_text())
        changed = [name for name in inputs if inputs[name] != before.get(name)]
        if changed:
            raise SystemExit(f"{args.out} was made from other inputs ({', '.join(changed)}). Name a new --out, or go back to the old ones")
    record.write_text(json.dumps(inputs, indent=1) + "\n")

    def step(result, *command):
        if Path(result).exists():
            print("already there:", result, flush=True)
            return
        print("+ gnomon", *command, flush=True)
        if subprocess.run([args.gnomon, *command]).returncode:
            raise SystemExit(f"`gnomon {command[0]}` failed, as it says above. The same command goes on from here once that is solved")

    build = ["--build", args.build] if args.build else []
    for group, genotypes, table in (("train", args.train, args.outcomes), ("new", args.new, args.about)):
        prefix = os.path.join(args.out, group)
        step(prefix + ".sscore", "score", args.scores, genotypes, *build, "--out", prefix)
        step(prefix + ".projection_scores.metadata.json", "project", genotypes, "--model", args.pca_model, *build, "--out", prefix)
        step(prefix + ".sex.tsv", "sex", genotypes, *build, "--out", prefix)
        join(prefix, args, read_table(table) if table else None)
    compare_scores(os.path.join(args.out, "train"), os.path.join(args.out, "new"), args.score)
    risk = os.path.join(args.out, "risk")
    covariates = ["--covariates", args.covariates] if args.covariates else []
    step(risk + ".model.json", "train", os.path.join(args.out, "train.tsv"), "--num-pcs", str(args.num_pcs), *covariates, "--out", risk)
    step(risk + ".predictions.tsv", "infer", os.path.join(args.out, "new.tsv"), "--model", risk + ".model.json", "--out", risk)
    print(f"The risks are in {risk}.predictions.tsv; cli/OUTPUTS.md explains its columns")


if __name__ == "__main__":
    main()
