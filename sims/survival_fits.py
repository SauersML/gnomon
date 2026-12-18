"""How often `gnomon` can fit a survival model with a competing event, and how close its risks come
to the true ones (gnomon#2384), also with covariates beside the score, sex and ancestry (gnomon#2394).

    python sims/survival_fits.py path/to/gnomon [--yes-no] [--covariates] [--people 300 3000] [--draws 5]
                                                [--jobs 4] [--threads 4] [--limit 600]

Both events follow probit models with a constant score effect and an index linear in log age. People enter at
ages 40 to 65 and are followed for 3 to 20 years. The score's mean and spread move with ancestry, as real scores
do. With --covariates, smoking raises the index of both events and body mass index bends it: the main event's
levels off at both ends, the competing one's is lowest in the middle. Every table comes from a fixed seed. Needs
numpy and scipy.

With --yes-no the same people become a yes/no phenotype, whether they had the main event during the follow-up
planned for them, with the covariates `age` at entry and `years` of that follow-up. The risk of a yes over a
number of years is the absolute risk over them, so both kinds of model are held to the same truth. The planned
years are the covariate, not those until an event or death, which would give the answer away.
"""
import argparse
import os
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from scipy.stats import norm

SIZES = (300, 3000)
SLOPES = {"clear": (0.6, 0.1), "weak": (0.15, 0.05)}  # the score's effect on the main and the competing event
STEEPNESS, MEDIAN_AGE = (2.2, 4.0), (90.0, 88.0)
YEARS, NEW_PEOPLE = 15.0, 5000


def people(n, rng):
    centres = np.array([[-1.6, 0.4], [-0.6, -1.3], [0.2, 1.2], [0.9, -0.5], [1.5, 0.7]])
    pcs = centres[rng.integers(0, 5, n)] + 0.35 * rng.normal(size=(n, 2))
    u, sex = rng.normal(size=n), (rng.random(n) < 0.5).astype(float)
    return pcs, sex, u, 0.8 * pcs[:, 0] + np.exp(0.3 * pcs[:, 1]) * u


def covariates(n, rng):
    """{column: values} and what they add to each event's index, a row per event."""
    smoker, bmi = (rng.random(n) < 0.3).astype(int), rng.normal(27, 4, n)
    size = (bmi - 27) / 4
    return dict(smoker=smoker, bmi=bmi), np.array([0.4 * smoker + 0.4 * np.tanh(size), 0.3 * smoker + 0.1 * size**2])


def context(event, pcs, sex, extra):
    return 0.15 * sex + 0.15 * pcs[:, 1] + extra[event]


def index(event, slope, age, pcs, sex, u, extra=(0, 0)):
    level = STEEPNESS[event] * np.log(age / MEDIAN_AGE[event]) + context(event, pcs, sex, extra)
    return np.sqrt(1 + slope**2) * level + slope * u


def age_at_event(event, slope, entry, pcs, sex, u, rng, extra=(0, 0)):
    survival = norm.sf(index(event, slope, entry, pcs, sex, u, extra)) * (1 - rng.random(len(entry)))
    level = (norm.isf(np.maximum(survival, 1e-300)) - slope * u) / np.sqrt(1 + slope**2)
    return MEDIAN_AGE[event] * np.exp((level - context(event, pcs, sex, extra)) / STEEPNESS[event])


def true_risks(slopes, entry, *who):
    """(net risk of the main event, its absolute risk) over the YEARS after entry."""
    def hazards(age):
        return np.array([-norm.logsf(index(event, slope, age, *who)) for event, slope in enumerate(slopes)])
    start, last, absolute = hazards(entry), np.zeros((2, len(entry))), np.zeros(len(entry))
    for step in range(1, 801):
        now = hazards(entry + YEARS * step / 800) - start
        absolute += np.exp(-(now + last).sum(axis=0) / 2) * (now[0] - last[0])
        last = now
    return -np.expm1(-last[0]), absolute


def write(path, **columns):
    with open(path, "w") as file:
        print(*columns, sep="\t", file=file)
        for row in zip(*columns.values()):
            print(*row, sep="\t", file=file)


def run(binary, folder, limit, *arguments, threads=4):
    """(standard error and output, whether it succeeded, seconds); a run over the limit has not succeeded."""
    start = time.time()
    try:
        done = subprocess.run([binary, *arguments], cwd=folder, capture_output=True, text=True, timeout=limit,
                              env=dict(os.environ, RAYON_NUM_THREADS=str(threads)))
    except subprocess.TimeoutExpired:
        return f"\nError: stopped after {limit:.0f} s", False, limit
    return done.stdout + done.stderr, done.returncode == 0, time.time() - start


def reason(text, marker):
    """The refusal after `marker`, by gam's own name for it where it has one."""
    found = text.split(marker, 1)[1].strip()
    named = re.match(r"gam error \[(.*?)\]", found)
    return named[1] if named else found.splitlines()[0][:150]


def case(args, work, n, effect, draw):
    rng, slopes = np.random.default_rng([draw, 1, 1]), SLOPES[effect]
    # The covariates have their own seed, so that everything else is drawn the same with and without them.
    other, named, new_named = np.random.default_rng([draw, 1, 2]), {}, {}
    extra = new_extra = np.zeros((2, 1))
    if args.covariates:
        (named, extra), (new_named, new_extra) = covariates(n, other), covariates(NEW_PEOPLE, other)
    folder = os.path.join(work, f"{n}-{effect}-{draw}")
    os.makedirs(folder)
    pcs, sex, u, score = people(n, rng)
    entry = rng.uniform(40, 65, n)
    ages = [age_at_event(event, slope, entry, pcs, sex, u, rng, extra) for event, slope in enumerate(slopes)]
    years = rng.uniform(3, 20, n)
    leave = np.minimum(np.minimum(*ages), entry + years)
    events = [(age == leave).astype(int) for age in ages]
    if args.yes_no:
        named = dict(age=entry, years=years, **named)
        outcome = dict(phenotype=events[0])
    else:
        outcome = dict(age_entry=entry, age_exit=leave, event_target=events[0], event_competing=events[1])
    write(f"{folder}/train.tsv", **outcome, score=score, sex=sex, PC1=pcs[:, 0], PC2=pcs[:, 1], **named)
    pcs, sex, u, score = people(NEW_PEOPLE, rng)
    entry = rng.uniform(40, 65, NEW_PEOPLE)
    if args.yes_no:
        window = dict(age=entry, years=np.full(NEW_PEOPLE, YEARS))
    else:
        window = dict(age_entry=entry, age_exit=entry + YEARS)
    write(f"{folder}/new.tsv", sample_id=range(NEW_PEOPLE), **window, score=score, sex=sex, PC1=pcs[:, 0],
          PC2=pcs[:, 1], **new_named)

    ask = ["--covariates", ",".join(named)] if named else []
    text, trained, seconds = run(args.binary, folder, args.limit, "train", "train.tsv", "--num-pcs", "2", *ask,
                                 threads=args.threads)
    with open(f"{folder}/train.log", "w") as file:
        file.write(text)
    line = f"{n:5} {effect:5} {draw:4}   {events[0].sum():4} {events[1].sum():4}  {seconds:5.0f} s  "
    if not trained:
        # A crash leaves no such line, only the end of its output.
        why = reason(text, "\nError: ") if "\nError: " in text else text[-150:]
        return (n, effect, False, False), line + f"main REFUSED: {why}"
    without = "not absolute risk: the competing event could not be fitted in training:"
    both = without not in text
    if args.yes_no:
        line += "fitted"
    else:
        line += "both fitted" if both else f"main fitted, competing REFUSED: {reason(text, without)}"
    text, predicted, _ = run(args.binary, folder, args.limit, "infer", "new.tsv", "--model", "model.json",
                             threads=args.threads)
    if not predicted:
        return (n, effect, True, both), line + f"; infer FAILED: {text.strip().splitlines()[-1][:150]}"
    with open(f"{folder}/predictions.tsv") as file:
        header, *rows = [row.rstrip("\n").split("\t") for row in file]
    net, absolute = true_risks(slopes, entry, pcs, sex, u, new_extra)
    for name, truth in [("prediction", absolute)] if args.yes_no else [("net_risk", net), ("absolute_risk", absolute)]:
        risk = np.array([np.nan if row[header.index(name)] == "NA" else float(row[header.index(name)]) for row in rows])
        if np.isfinite(risk).any():
            error = np.sqrt(np.nanmean((risk - truth) ** 2))
            line += f"; {name} error {error:.4f} ({truth.std():.4f} for one risk for all), {np.isnan(risk).sum()} NA"
    return (n, effect, True, both), line


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("binary", type=os.path.abspath)
    parser.add_argument("--yes-no", action="store_true", help="fit whether the main event came during follow-up")
    parser.add_argument("--covariates", action="store_true", help="let smoking and body mass index act on both events")
    parser.add_argument("--people", type=int, nargs="+", default=SIZES)
    parser.add_argument("--draws", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=4, help="tables at a time")
    parser.add_argument("--threads", type=int, default=4, help="for each table")
    parser.add_argument("--limit", type=float, default=600, help="seconds for one training")
    args = parser.parse_args()
    work = tempfile.mkdtemp(prefix="survival_fits_", dir=".")
    print(f"tables and full messages: {work}\npeople effect draw  main comp  training")
    cases = [(n, effect, draw) for n in args.people for effect in SLOPES for draw in range(1, args.draws + 1)]
    results = []
    with ThreadPoolExecutor(args.jobs) as pool:
        for done in as_completed([pool.submit(case, args, os.path.abspath(work), *c) for c in cases]):
            result, line = done.result()
            results.append(result)
            print(line, flush=True)
    for n in args.people:
        for effect in SLOPES:
            these = [r for r in results if r[:2] == (n, effect)]
            print(f"{n} people, {effect} effect: main event fitted in {sum(r[2] for r in these)} of {len(these)}"
                  + ("" if args.yes_no else f", both in {sum(r[3] for r in these)}"))


if __name__ == "__main__":
    main()
