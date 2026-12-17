"""Score three people with the installed package, at a site where nobody differs from the reference
and at one where they do. Their copies of the reference allele count at both."""

import csv
from pathlib import Path
import tempfile

import gnomon

HEADER = """##fileformat=VCFv4.2
##contig=<ID=1,length=248956422>
##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tp1\tp2\tp3
"""

with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    (root / "S.tsv").write_text("variant_id\teffect_allele\tother_allele\tS\n1:1000\tA\tG\t1\n1:2000\tG\tA\t1\n")
    # PLINK writes 0 for an allele that nobody carries, and a VCF a dot.
    (root / "plink.bim").write_text("1\tv1\t0\t1000\t0\tA\n1\tv2\t0\t2000\tG\tA\n")
    (root / "plink.fam").write_text("".join(f"{person} {person} 0 0 0 -9\n" for person in ("p1", "p2", "p3")))
    (root / "plink.bed").write_bytes(bytes([0x6C, 0x1B, 0x01, 0b111111, 0b001110]))
    (root / "calls.vcf").write_text(
        HEADER + "1\t1000\tv1\tA\t.\t.\tPASS\t.\tGT\t0/0\t0/0\t0/0\n1\t2000\tv2\tA\tG\t.\tPASS\t.\tGT\t0/1\t0/0\t1/1\n"
    )
    for name in ("plink.bed", "calls.vcf"):
        out = root / name.split(".")[0]
        gnomon.score(str(root / "S.tsv"), str(root / name), out=str(out))
        with open(f"{out}.sscore") as table:
            rows = list(csv.DictReader(table, delimiter="\t"))
        # Two copies of A at the first site, and one, none and two of G at the second.
        found = [(row["#IID"], float(row["S_AVG"]), float(row["S_MISSING_PCT"])) for row in rows]
        assert found == [("p1", 1.5, 0), ("p2", 1, 0), ("p3", 2, 0)], f"{name}: {found}"
print(f"gnomon {gnomon.__version__} counts homozygous reference calls")
