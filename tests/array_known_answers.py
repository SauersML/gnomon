#!/usr/bin/env python3
"""Convert and score consumer files whose every answer is known, for a man and a woman.

data/array_sites.tsv.gz lists real array sites: id, AncestryDNA chromosome code, GRCh37 position,
REF, ALT, the GRCh38 place (`none` or `many` when the UCSC chain gives no single one) and the
strand there. The genotypes are made up. Every call must reach GRCh38 as it was made, apart from
the losses counted in LOSSES, and each score must be the one that the genotypes give.
"""

from __future__ import annotations

import gzip
import random
import subprocess
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "examples" / "misc"))
from convert_score import OUTPUT_DIR, PGS_IDS, download_pgs_score, require_binary  # noqa: E402

COMPLEMENT = dict(zip("ACGT", "TGCA"))
CHROMOSOMES = {"23": "X", "24": "Y", "25": "X", "26": "MT"}
KINDS = {"23": "X", "24": "Y", "25": "PAR", "26": "MT"}

# What each file still loses or gets wrong. A fix has to take its line out.
# One site: SNP8-2289865, which GRCh38 has on an alternate contig alone.
MAN = {"autosome: het call missing": 1}
WOMAN = {"autosome: hom REF call missing": 1}
LOSSES = {"man_ancestry": MAN, "man_23andme": MAN, "man_other_strand": MAN,
          "woman_ancestry": WOMAN, "woman_23andme": WOMAN}


def read_sites() -> list[list[str]]:
    with gzip.open(REPO_ROOT / "tests" / "data" / "array_sites.tsv.gz", "rt") as lines:
        return [line.rstrip("\n").split("\t") for line in lines]


def make_calls(sites: list[list[str]], man: bool) -> dict[str, str | None]:
    """The two GRCh37 plus-strand alleles of each site, or None for a no-call."""
    rng = random.Random(int(man))
    calls = {}
    for vid, code, _, ref, alt, _, _ in sites:
        share = rng.random()
        first, second = (alt if rng.random() < share else ref for _ in range(2))
        if code == "26" or (man and code in ("23", "24")):
            second = first
        absent = rng.random() < 0.01 or (code == "24" and not man)
        calls[vid] = None if absent else first + second
    return calls


def write_ancestry(path: Path, sites: list[list[str]], calls: dict, flip: bool = False) -> None:
    with open(path, "w") as out:
        out.write("#AncestryDNA raw data download\n#Made-up genotypes at real array sites.\n"
                  "#Genetic data is provided below as five TAB delimited columns, using human reference build 37.1.\n"
                  "rsid\tchromosome\tposition\tallele1\tallele2\n")
        for vid, code, position, *_ in sites:
            pair = calls[vid] or "00"
            if flip:
                pair = "".join(COMPLEMENT.get(allele, allele) for allele in pair)
            out.write(f"{vid}\t{code}\t{position}\t{pair[0]}\t{pair[1]}\n")


def write_23andme(path: Path, sites: list[list[str]], calls: dict, man: bool) -> None:
    with open(path, "w") as out:
        out.write("# Made-up genotypes at real array sites, in the format of a 23andMe export.\n"
                  "# We are using reference human assembly build 37 (also known as Annotation Release 104).\n"
                  "# rsid\tchromosome\tposition\tgenotype\n")
        for vid, code, position, *_ in sites:
            pair = calls[vid] or "--"
            if code == "26" or (man and code in ("23", "24")):
                pair = pair[0] if calls[vid] else pair
            out.write(f"{vid}\t{CHROMOSOMES.get(code, code)}\t{position}\t{pair}\n")


def lifted(site: list[str], pair: str) -> str:
    return "".join(sorted(COMPLEMENT[allele] if site[6] == "-" else allele for allele in pair))


def losses(prefix: Path, sites: list[list[str]], calls: dict) -> dict[str, int]:
    """What the converted fileset at `prefix` lost or changed, by chromosome and genotype."""
    bed = prefix.with_suffix(".bed").read_bytes()
    assert bed[:3] == b"\x6c\x1b\x01" and len(prefix.with_suffix(".fam").read_text().splitlines()) == 1
    found = {}
    for row, line in enumerate(prefix.with_suffix(".bim").read_text().splitlines()):
        chromosome, vid, _, position, a1, a2 = line.split()
        chromosome = chromosome.removeprefix("chr")
        chromosome = {"M": "MT", "XY": "X"}.get(chromosome, CHROMOSOMES.get(chromosome, chromosome))
        assert vid not in found, f"{vid} twice in {prefix}"
        found[vid] = (f"{chromosome}:{position}", (a1 + a1, None, a1 + a2, a2 + a2)[bed[3 + row] & 3])
    count = Counter()
    for site in sites:
        vid, code, _, ref, alt, place, _ = site
        kind, pair, got = KINDS.get(code, "autosome"), calls[vid], found.pop(vid, None)
        if place in ("none", "many"):
            verdict = "kept without a single place" if got else None
        elif got is None:
            verdict = pair and f"{('hom REF', 'het', 'hom ALT')[pair.count(alt)]} call missing"
        elif got[0] != place:
            verdict = "wrong position"
        else:
            right = got[1] is None if pair is None else got[1] and "".join(sorted(got[1])) == lifted(site, pair)
            verdict = None if right else "wrong genotype"
        count[f"{kind}: {verdict}"] += bool(verdict)
    count["unknown rows"] += len(found)
    return {name: number for name, number in count.items() if number}


def expected_score(score_file: Path, sites: list[list[str]], calls: dict) -> tuple[Decimal, int]:
    """The sum that the calls give, and the number of variants scored."""
    by_place = {site[5]: site for site in sites}
    rows = [line.rstrip("\n").split("\t") for line in open(score_file) if not line.startswith("#")]
    total, variants = Decimal(0), 0
    for row in (dict(zip(rows[0], values)) for values in rows[1:]):
        site = by_place.get(f"{row['hm_chr']}:{row['hm_pos']}")
        effect, other = row["effect_allele"], row.get("other_allele") or row.get("hm_inferOtherAllele")
        if site and "".join(sorted(effect + other)) == lifted(site, site[3] + site[4]):
            variants += 1
            total += Decimal(row["effect_weight"]) * lifted(site, calls[site[0]] or "").count(effect)
    return total, variants


def score(gnomon: Path, score_file: Path, genotypes: Path) -> tuple[Decimal, int]:
    name = score_file.stem.split("_")[0]
    out = genotypes.parent / f"{genotypes.stem}.{name}"
    command = [gnomon, "score", score_file, genotypes, "--emit-components", "--out", out]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    lines = [line.split("\t") for line in Path(f"{out}.sscore").read_text().splitlines()]
    variants = next(int(line[2]) for line in lines if line[:2] == ["#SCORE_VARIANT_COUNT", name])
    person = dict(zip(next(line for line in lines if line[0] == "#IID"), lines[-1]))
    return Decimal(person[f"{name}_SUM"]), variants


def complete_call_set(gnomon: Path, work: Path, score_file: Path, sites: list[list[str]], calls: dict) -> list[str]:
    """What is wrong with how a complete call set on GRCh37 is refused with a panel. It leaves out the
    sites with two reference copies, and GRCh38 has another base at some of them."""
    vcf, panel, out = (work / name for name in ("complete.vcf", "complete_panel.vcf", "complete_scored"))
    head = "##fileformat=VCFv4.2\n" + "".join(f"##contig=<ID={number}>\n" for number in range(1, 23))
    columns = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"
    autosomes = [site for site in sites if site[1] not in CHROMOSOMES]
    with open(vcf, "w") as lines:
        lines.write(f'{head}##pgsAbsentGenotypes=HomRef\n##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
                    f"{columns}\tFORMAT\tperson\n")
        for vid, code, position, ref, alt, *_ in autosomes:
            if alt in (calls[vid] or ""):
                lines.write(f"{code}\t{position}\t{vid}\t{ref}\t{alt}\t.\tPASS\t.\tGT\t{int(ref not in calls[vid])}/1\n")
    vid, _, _, ref, alt, place, _ = next(site for site in autosomes if ":" in site[5] and site[6] == "+")
    chromosome, position = place.split(":")
    panel.write_text(f"{head}{columns}\n{chromosome}\t{position}\t{vid}\t{ref}\t{alt}\t.\tPASS\t.\n")
    run = subprocess.run([gnomon, "score", score_file, vcf, "--panel", panel, "--out", out], capture_output=True, text=True)
    wrong = []
    if run.returncode == 0 or "--build GRCh37" not in run.stderr:
        wrong.append(f"complete.vcf: exit {run.returncode}, not refused with the way out: {run.stderr[-500:]}")
    if Path(f"{out}.sscore").exists() or list(work.glob("gnomon_score_cache/complete.*.gnomon_cache/g-*/genotypes.bim")):
        wrong.append("complete.vcf: refused, but a score or a conversion is left")
    return wrong


def main() -> None:
    gnomon = require_binary("gnomon", "cargo build --release", (REPO_ROOT / "target" / "release" / "gnomon",))
    work = OUTPUT_DIR / "known_answers"
    work.mkdir(parents=True, exist_ok=True)
    score_files = [download_pgs_score(pgs_id, work, "GRCh38") for pgs_id in PGS_IDS]
    sites, wrong = read_sites(), []
    for person in ("man", "woman"):
        man = person == "man"
        calls = make_calls(sites, man)
        files = {f"{person}_ancestry": lambda path: write_ancestry(path, sites, calls),
                 f"{person}_23andme": lambda path: write_23andme(path, sites, calls, man)}
        if man:
            files["man_other_strand"] = lambda path: write_ancestry(path, sites, calls, flip=True)
        for name, write in files.items():
            genotypes = work / f"{name}.txt"
            write(genotypes)
            for score_file in score_files:
                got, want = score(gnomon, score_file, genotypes), expected_score(score_file, sites, calls)
                if got[1] != want[1] or abs(got[0] - want[0]) > Decimal("1e-9"):
                    wrong.append(f"{name} {score_file.stem}: sum and variants {got}, expected {want}")
            prefix = next(work.glob(f"gnomon_score_cache/{name}.*.gnomon_cache/g-*/genotypes.bim")).with_suffix("")
            lost = losses(prefix, sites, calls)
            print(name, "losses:", lost or "none")
            if lost != LOSSES.get(name, {}):
                wrong.append(f"{name}: losses {lost}, expected {LOSSES.get(name, {})}")
        if man:
            wrong += complete_call_set(gnomon, work, score_files[0], sites, calls)
    if wrong:
        sys.exit("\n".join(wrong))


if __name__ == "__main__":
    main()
