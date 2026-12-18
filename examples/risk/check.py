#!/usr/bin/env python3
"""Are the predicted risks right? Compares them with what became of the people, group by group.

    python3 check.py results/risk.predictions.tsv OUTCOMES [--by COLUMN]

OUTCOMES is a .tsv with sample_id and phenotype (0 or 1), of people who were not in the training. Each line
of the answer is a fifth of the people by predicted risk, or with --by also a value of that column.
`off by` is the difference in standard errors: with right risks it is beyond 2 in one line of twenty.
"""
import argparse
import csv
import math


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("predictions")
    parser.add_argument("outcomes")
    parser.add_argument("--by", metavar="COLUMN")
    args = parser.parse_args()
    with open(args.outcomes, newline="") as file:
        known = {row["sample_id"]: row for row in csv.DictReader(file, delimiter="\t")}
    with open(args.predictions, newline="") as file:
        people = [(float(row["prediction"]), known[row["sample_id"]])
                  for row in csv.DictReader(file, delimiter="\t") if row["sample_id"] in known]
    if not people:
        raise SystemExit("the two tables have no sample_id in common")
    people.sort(key=lambda person: person[0])
    groups = {"everybody": people}
    for fifth in range(5):
        groups[f"fifth {fifth + 1} by risk"] = people[len(people) * fifth // 5:len(people) * (fifth + 1) // 5]
    for value in sorted({row[args.by] for _, row in people}) if args.by else []:
        groups[f"{args.by} {value}"] = [person for person in people if person[1][args.by] == value]
    print(f"{'':20}{'people':>8}{'predicted':>11}{'observed':>10}{'off by':>8}")
    for name, group in groups.items():
        if group:
            predicted = sum(risk for risk, _ in group) / len(group)
            observed = sum(int(row["phenotype"]) for _, row in group) / len(group)
            error = math.sqrt(sum(risk * (1 - risk) for risk, _ in group)) / len(group)
            print(f"{name:20}{len(group):8}{predicted:11.1%}{observed:10.1%}{(observed - predicted) / error:8.1f}")


if __name__ == "__main__":
    main()
