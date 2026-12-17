"""Deterministic synthetic inputs for benches/parity.py. Standard library only.

small  203 people. Every input format of the same genotypes: multi-allelic sites, indels, missing
       calls, haploid X and Y, a site nobody was called at, five populations, and linkage. And the
       person with the most missing calls alone in a file.
large  50,000 people by 40,000 autosomal sites, plus X and Y; 3,000 people by 500,000 sites; one
       person with 500,000 sites; and calibration tables of 20,000 people.
huge   500,000 people by 20,000 autosomal sites, every second one rare.
"""
import gzip
import math
import os
import random
import struct
import sys
import zlib
from fractions import Fraction
from operator import mul

BASES = "ACGT"
PAR1_END = 2781479  # GRCh38
POPULATIONS = 5


def bgzf(path, data):
    with open(path, "wb") as out:
        for start in list(range(0, len(data), 65000)) + [None]:
            raw = b"" if start is None else data[start:start + 65000]
            z = zlib.compressobj(6, zlib.DEFLATED, -15)
            body = z.compress(raw) + z.flush()
            out.write(struct.pack("<4BI2BH2BHH", 31, 139, 8, 4, 0, 0, 255, 6, 66, 67, 2, len(body) + 25))
            out.write(body + struct.pack("<II", zlib.crc32(raw) & 0xFFFFFFFF, len(raw)))


def write(path, text):
    with open(path, "w") as out:
        out.write(text)


class Site(object):
    """One site. calls[i] is None (missing) or a tuple of one or two allele indices."""

    def __init__(self, chrom, pos, alleles, calls):
        self.chrom, self.pos, self.alleles, self.calls = chrom, pos, alleles, calls
        self.id = "%s:%d" % (chrom, pos)


# ---------------------------------------------------------------- writers for the small set

def vcf_header(chroms, people, fields):
    lines = ["##fileformat=VCFv4.2", '##FILTER=<ID=PASS,Description="All filters passed">']
    lines += ["##contig=<ID=%s>" % c for c in chroms]
    if "GT" in fields:
        lines.append('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">')
    if "DS" in fields:
        lines.append('##FORMAT=<ID=DS,Number=A,Type=Float,Description="ALT dosage">')
    return "\n".join(lines + ["\t".join("#CHROM POS ID REF ALT QUAL FILTER INFO FORMAT".split() + people)]) + "\n"


def gt(call):
    return "./." if call is None else "/".join(map(str, call))


def vcf_text(sites, chroms, people, dosage=None):
    """dosage: None for GT alone, or (site id, person) -> DS in thousandths, or None."""
    fields = ["GT"] if dosage is None else ["GT", "DS"]
    out = [vcf_header(chroms, people, fields)]
    for s in sites:
        columns = [s.chrom, str(s.pos), s.id, s.alleles[0], ",".join(s.alleles[1:]) or ".", ".", "PASS", ".", ":".join(fields)]
        if dosage is None:
            columns += [gt(c) for c in s.calls]
        else:
            columns += ["./.:." if c is None else "%s:%.3f" % (gt(c), dosage[s.id, i] / 1000.0) for i, c in enumerate(s.calls)]
        out.append("\t".join(columns) + "\n")
    return "".join(out)


def as_callers_write(root, sites, chroms, people):
    """The calls of joined.vcf in two forms that say the same. unread.vcf has 0/0 where a call is missing, as joint calling
    writes for people without reads, with a DP of 0 or a GP of zeros. The GP of joined_phred.vcf is phred-scaled, as in DRAGEN's
    files: 0 for the genotype that is right and more for the others."""
    for name, says, right, others in [("unread", "Genotype probabilities", "1", "0"),
                                      ("joined_phred", "Phred-scaled posterior probabilities for genotypes", "0.0014", "40.5")]:
        more = '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Reads">\n##FORMAT=<ID=GP,Number=G,Type=Float,Description="%s">\n' % says
        out = [vcf_header(chroms, people, ["GT"]).replace("#CHROM", more + "#CHROM", 1)]
        for s in sites:
            count = len(s.alleles)
            genotypes = {1: [(a,) for a in range(count)], 2: [(a, b) for b in range(count) for a in range(b + 1)]}
            columns = [s.chrom, str(s.pos), s.id, s.alleles[0], ",".join(s.alleles[1:]), ".", "PASS", ".", "GT:DP:GP"]
            for i, call in enumerate(s.calls):
                if call is not None:
                    columns.append("%s:30:%s" % (gt(call), ",".join(right if g == call else others for g in genotypes[len(call)])))
                elif name == "joined_phred":
                    columns.append("./.:0:.")
                else:
                    columns.append("0/0:0:." if i % 2 else "0/0:30:" + ",".join(["0"] * len(genotypes[2])))
            out.append("\t".join(columns) + "\n")
        write("%s/%s.vcf" % (root, name), "".join(out))


def typed_string(text):
    data = text.encode()
    head = bytes([len(data) << 4 | 7]) if len(data) < 15 else bytes([0xF7, 0x11, len(data)])
    return head + data


def bcf_bytes(sites, chroms, people, dosage=None):
    """dosage is as vcf_text takes it, for sites of one ALT."""
    fields = ["GT"] if dosage is None else ["GT", "DS"]
    header = vcf_header(chroms, people, fields).encode() + b"\0"
    out = [b"BCF\2\2", struct.pack("<I", len(header)), header]
    for s in sites:
        shared = struct.pack("<iiiIII", chroms.index(s.chrom), s.pos - 1, len(s.alleles[0]), 0x7F800001,
                             len(s.alleles) << 16, len(fields) << 24 | len(people))
        shared += typed_string(s.id) + b"".join(map(typed_string, s.alleles)) + b"\x11\0"
        values = bytearray()
        for call in s.calls:
            pair = [0, 0] if call is None else [(a + 1) << 1 for a in call]
            values += bytes(pair if len(pair) == 2 else pair + [0x81])
        individual = b"\x11\1\x21" + bytes(values)  # GT is entry 1 of the string dictionary, after PASS
        if dosage is not None:
            doses = [dosage[s.id, i] for i in range(len(people))]
            individual += b"\x11\2\x15" + b"".join(
                struct.pack("<I", 0x7F800001) if d is None else struct.pack("<f", d / 1000.0) for d in doses)
        out.append(struct.pack("<II", len(shared), len(individual)) + shared + individual)
    return b"".join(out)


def split(sites):
    """Each ALT allele on its own row; the other ALT alleles of a person read as REF."""
    rows = []
    for s in sites:
        for k in range(1, len(s.alleles)):
            calls = [None if c is None else tuple(int(a == k) for a in c) for c in s.calls]
            rows.append(Site(s.chrom, s.pos, [s.alleles[0], s.alleles[k]], calls))
    return rows


def write_bed(prefix, rows, people, sexes):
    code = {None: 1, 0: 3, 1: 2, 2: 0}  # A1 is ALT, A2 is REF
    with open(prefix + ".bed", "wb") as bed, open(prefix + ".bim", "w") as bim:
        bed.write(b"\x6c\x1b\x01")
        for s in rows:
            packed = bytearray((len(people) + 3) // 4)
            for i, c in enumerate(s.calls):
                count = None if c is None else sum(c) * (2 // len(c))
                packed[i >> 2] |= code[count] << 2 * (i & 3)
            bed.write(bytes(packed))
            bim.write("%s\t%s\t0\t%d\t%s\t%s\n" % (s.chrom, s.id, s.pos, s.alleles[1], s.alleles[0]))
    write(prefix + ".fam", "".join("0 %s 0 0 %d -9\n" % (p, x) for p, x in zip(people, sexes)))


# ---------------------------------------------------------------- the exact PCs of a fit

def solve(matrix, right):
    """x with matrix·x = right for a symmetric matrix, or None where that is not positive definite."""
    lower, half, x = [], [], [0.0] * len(right)
    for i, line in enumerate(matrix):
        row = []
        for j in range(i):
            row.append((line[j] - sum(map(mul, row, lower[j]))) / lower[j][j])
        rest = line[i] - sum(map(mul, row, row))
        if rest <= 0:
            return None
        half.append((right[i] - sum(map(mul, row, half))) / math.sqrt(rest))
        lower.append(row + [math.sqrt(rest)])
    for i in reversed(range(len(x))):
        x[i] = (half[i] - sum(lower[j][i] * x[j] for j in range(i + 1, len(x)))) / lower[i][i]
    return x


def solve_shares(matrix, right):
    """The one x >= 0 with matrix·x >= right, and equal to it wherever x > 0 (Lawson and Hanson's method)."""
    solved = lambda having: solve([[matrix[i][j] for j in having] for i in having], [right] * len(having))
    having = list(range(len(matrix)))
    found = solved(having)
    while min(found) <= 0:  # some sites to start from, each with a share above 0
        having = [i for i, f in zip(having, found) if f > 0]
        found = solved(having)
    while True:
        x = [0.0] * len(matrix)
        for i, f in zip(having, found):
            x[i] = f
        short = {i: right - sum(map(mul, line, x)) for i, line in enumerate(matrix) if i not in having}
        if not short or max(short.values()) <= 1e-10 * right:
            return x
        having.append(max(short, key=short.get))
        found = solved(having)
        while min(found) <= 0:
            step = min(x[i] / (x[i] - f) for i, f in zip(having, found) if f <= 0)
            for i, f in zip(having, found):
                x[i] += step * (f - x[i])
            having = [i for i, f in zip(having, found) if f > 0 or x[i] > 1e-15]
            found = solved(having)


def ld_weights(sites, counts, near):
    """What a fit with --ld multiplies each site by. near(i, j) says whether j is in the window of i.

    R holds the r^2 of each pair among the people called at both, freed of its bias, and 1.001 on its
    diagonal. A site's share of the independent signal around it is its x, where x >= 0 covers every site,
    R x >= 1, and none with a share more than once. The multiplier is the root of that, 1e-6 at least. A
    ridge ten times as large, as often as needed, makes R positive definite; the 1 then grows as the
    diagonal does."""
    ones = lambda bits: bin(bits).count("1")
    masks = [[sum(1 << i for i, c in enumerate(row) if c is not None and c in wanted) for wanted in ((0, 1, 2), (1,), (2,))]
             for row in counts]
    known = {}

    def r2(a, b):
        if (a, b) not in known:
            (called_a, one_a, two_a), (called_b, one_b, two_b) = masks[a], masks[b]
            n = ones(called_a & called_b)
            a1, a2, b1, b2 = (ones(x) for x in (one_a & called_b, two_a & called_b, one_b & called_a, two_b & called_a))
            both = ones(one_a & one_b) + 2 * (ones(one_a & two_b) + ones(two_a & one_b)) + 4 * ones(two_a & two_b)
            spread = (n * (a1 + 4 * a2) - (a1 + 2 * a2) ** 2) * (n * (b1 + 4 * b2) - (b1 + 2 * b2) ** 2)
            shared = (n * both - (a1 + 2 * a2) * (b1 + 2 * b2)) ** 2 / spread if spread else 0.0
            known[a, b] = min(1.0, max(0.0, ((n - 1) * shared - 1) / (n - 2))) if n > 2 and spread else 0.0
        return known[a, b]

    weights = []
    for i, site in enumerate(sites):
        inside = lambda j: 0 <= j < len(sites) and sites[j].chrom == site.chrom and near(i, j)
        start, end = i, i + 1
        while inside(start - 1):
            start -= 1
        while inside(end):
            end += 1
        window, ridge = range(start, end), 1e-3
        matrix = [[1 + ridge if a == b else r2(min(a, b), max(a, b)) for b in window] for a in window]
        while solve(matrix, [1.0] * len(window)) is None:
            ridge *= 10
            for k, line in enumerate(matrix):
                line[k] = 1 + ridge
        weights.append(max(1e-6, math.sqrt(solve_shares(matrix, (1 + ridge) / 1.001)[i - start])))
    return weights


def fit_exactly(path, sites, kept, people, near=None):
    """Writes the first four PCs of a fit on these sites and people, and what its summary says of the variance."""
    counts = [[None if s.calls[i] is None else sum(s.calls[i]) * (2 // len(s.calls[i])) for i in kept] for s in sites]
    columns = []
    for row, weight in zip(counts, ld_weights(sites, counts, near) if near else [1.0] * len(sites)):
        called = [c for c in row if c is not None]
        frequency = sum(called) / (2.0 * len(called)) if called else 0.0
        spread = math.sqrt(2 * frequency * (1 - frequency))
        columns.append([weight * (c - 2 * frequency) / spread if spread and c is not None else 0.0 for c in row])
    rows, n = list(zip(*columns)), len(kept)
    covariance = [[0.0] * n for _ in rows]
    for i in range(n):
        for j in range(i + 1):
            covariance[i][j] = covariance[j][i] = sum(map(mul, rows[i], rows[j])) / (n - 1)

    # Powers of the covariance on eight vectors. Jacobi's rotations keep those apart, longest first.
    axes, moved = [[float(i == k) for i in range(n)] for k in range(8)], 1.0
    for _ in range(2000):
        before, axes = axes, [[sum(map(mul, line, axis)) for line in covariance] for axis in axes]
        for _ in range(12):
            for p in range(8):
                for q in range(p + 1, 8):
                    a, b, dot = (sum(map(mul, axes[x], axes[y])) for x, y in ((p, p), (q, q), (p, q)))
                    if abs(dot) > 1e-16 * math.sqrt(a * b):
                        half = (b - a) / (2 * dot)
                        tangent = (1 if half >= 0 else -1) / (abs(half) + math.sqrt(1 + half * half))
                        cosine = 1 / math.sqrt(1 + tangent * tangent)
                        axes[p], axes[q] = ([cosine * (u - tangent * v) for u, v in zip(axes[p], axes[q])],
                                            [cosine * (v + tangent * u) for u, v in zip(axes[p], axes[q])])
        axes.sort(key=lambda axis: -sum(map(mul, axis, axis)))
        lengths = [math.sqrt(sum(map(mul, axis, axis))) for axis in axes]
        axes = [[v / length for v in axis] for axis, length in zip(axes, lengths)]
        moved = max(1 - abs(sum(map(mul, old, new))) for old, new in zip(before[:4], axes[:4]))
        if moved < 1e-14:
            break
    assert moved < 1e-14, "the PCs of %s have not settled" % path
    write(path + ".axes", "#IID\tPC1\tPC2\tPC3\tPC4\n" + "".join(
        "\t".join([people[person]] + [repr(axis[i]) for axis in axes[:4]]) + "\n" for i, person in enumerate(kept)))
    total = sum(covariance[i][i] for i in range(n))
    write(path + ".variance", "n_samples\t%d\nn_variants\t%d\ntotal_variance\t%r\n" % (n, len(sites), total) + "".join(
        "explained_variance%s_PC%d\t%r\n" % (kind, k + 1, lengths[k] / by) for kind, by in (("", 1.0), ("_ratio", total)) for k in range(4)))


# ---------------------------------------------------------------- small

def small_sites(rng, people, sexes):
    n = len(people)
    sites, previous = [], None
    for chrom, count, end in [("1", 2500, 4000000), ("2", 1500, 4000000), ("22", 1000, 4000000),
                              ("X", 700, 6000000), ("Y", 250, 6000000)]:
        for pos in sorted(rng.sample(range(10001, end), count)):
            kind = rng.random()
            ref = rng.choice(BASES)
            others = [b for b in BASES if b != ref]
            rng.shuffle(others)
            if kind < 0.05 and chrom not in "XY":
                alleles = [ref] + others[:2 if kind < 0.04 else 3]
            elif kind < 0.09:
                tail = "".join(rng.choice(BASES) for _ in range(rng.randint(1, 20)))
                alleles = [ref, ref + tail] if rng.random() < 0.5 else [ref + tail, ref]
            else:
                alleles = [ref, others[0]]
            haploid = chrom == "Y" or (chrom == "X" and pos > PAR1_END)
            copy = previous is not None and len(alleles) == 2 and not haploid and rng.random() < 0.4
            base = rng.uniform(0.02, 0.6)
            freqs = [min(0.98, max(0.0, base + rng.gauss(0, 0.12))) for _ in range(POPULATIONS)]
            if rng.random() < 0.02:
                freqs = [0.0] * POPULATIONS  # monomorphic
            missing = rng.choice([0, 0, 0.005, 0.01, 0.03, 0.2])
            calls = []

            def draw(i):
                return 0 if rng.random() >= freqs[i % POPULATIONS] else rng.randint(1, len(alleles) - 1)

            for i in range(n):
                call = tuple(sorted((draw(i), draw(i))))
                if copy and rng.random() < 0.95:
                    call = previous[i]
                if haploid and sexes[i] == 1:
                    call = (draw(i),)
                if chrom == "Y" and sexes[i] == 2:
                    call = None
                if rng.random() < (0.3 if i < 2 else missing):
                    call = None
                calls.append(call)
            sites.append(Site(chrom, pos, alleles, calls))
            previous = [c if c is None or len(c) == 2 else c * 2 for c in calls] if len(alleles) == 2 else None
    sites[40].calls = [None] * n  # a site at which nobody was called
    return sites


def complement(allele):
    return "".join({"A": "T", "C": "G", "G": "C", "T": "A"}[b] for b in allele)


def native_scores(path, rows, names, weights):
    with open(path, "w") as out:
        out.write("\t".join(["variant_id", "effect_allele", "other_allele"] + names) + "\n")
        for (site, effect, other), row in zip(rows, weights):
            out.write("\t".join([site, effect, other] + row) + "\n")


def exact_scores(path, rows, names, weights, people, dose):
    """The scores with exact arithmetic. dose(site id, allele, person) is in thousandths, or None if missing. A row
    whose weight is None is not in that score."""
    unit = 10 ** 24
    columns = [[(j, int(Fraction(row[k]) * unit)) for j, row in enumerate(weights) if row[k] is not None] for k in range(len(names))]
    with open(path, "w") as out:
        out.write("\t".join(["#IID"] + ["%s_%s" % (n, c) for n in names for c in ("AVG", "MISSING_PCT")]) + "\n")
        for i, person in enumerate(people):
            doses = [dose(site, effect, i) for site, effect, _ in rows]
            cells = [person]
            for column in columns:
                held = [w * doses[j] for j, w in column if doses[j] is not None]
                cells += [repr(sum(held) / (len(held) * 1000 * unit) if held else 0.0),
                          repr(100 * (len(column) - len(held)) / float(len(column)) if column else 100.0)]
            out.write("\t".join(cells) + "\n")


def small_scores(root, rng, sites, people, dosages):
    # clean: rows whose meaning no tool can dispute, so plink2 must agree. At a multi-allelic site
    # the effect allele is always an ALT, because a REF effect depends on how other ALTs count.
    rows = []
    for s in sites:
        if s.chrom in "XY" or rng.random() < 0.6:
            continue
        ref, alt = s.alleles[0], rng.choice(s.alleles[1:])
        rows.append((s.id, ref, alt) if len(s.alleles) == 2 and rng.random() < 0.5 else (s.id, alt, ref))
    one = [[repr(round(rng.gauss(0, 0.1), 9))] for _ in rows]
    native_scores(root + "/clean.tsv", rows, ["CLEAN"], one)
    names = ["W%d" % i for i in range(30)]
    weights = [[repr(round(rng.gauss(0, 10.0 ** (i % 7 - 4)), 12)) if rng.random() < 0.7 else "0" for i in range(30)]
               for _ in rows]
    native_scores(root + "/wide.tsv", rows, names, weights)

    by_id = {s.id: s for s in sites}

    def copies(site, allele, i):
        call = by_id[site].calls[i]
        # A man's one call on X counts as two copies, as in plink2.
        return None if call is None else 1000 * call.count(by_id[site].alleles.index(allele)) * (2 // len(call))

    def imputed(site, allele, i):
        dosage = dosages[site, i]
        return None if dosage is None else dosage if allele == by_id[site].alleles[1] else 2000 - dosage

    exact_scores(root + "/clean.expected", rows, ["CLEAN"], one, people, copies)
    exact_scores(root + "/conflict.expected", rows, ["CLEAN"], one, people, lambda *at: None if at[2] == 5 else copies(*at))
    # The same score by block: a block's column is the score of its rows alone, and b0000 has the rows of no block.
    bed = [("1", 0, 1000000), ("1", 1000000, 3500000), ("22", 500000, 3000000)]
    write(root + "/blocks.bed", "".join("%s\t%d\t%d\tblock%d\n" % (b + (i,)) for i, b in enumerate(bed)))
    at = [(by_id[site].chrom, by_id[site].pos) for site, _, _ in rows]
    in_bed = [next((i for i, b in enumerate(bed, 1) if b[0] == c and b[1] < pos <= b[2]), 0) for c, pos in at]
    for name, block_of, count in [("chrom", [int(c) for c, _ in at], 26), ("blocks", in_bed, len(bed))]:
        exact_scores("%s/%s_blocks.expected" % (root, name), rows, ["CLEAN"] + ["CLEAN_b%04d" % b for b in range(count + 1)],
                     [w + [w[0] if b == block else None for b in range(count + 1)] for w, block in zip(one, block_of)], people, copies)
    few = [0, 1, len(rows) // 2, len(rows) - 1]
    native_scores(root + "/few.tsv", [rows[i] for i in few], ["FEW"], [one[i] for i in few])
    exact_scores(root + "/few.expected", [rows[i] for i in few], ["FEW"], [one[i] for i in few], people, copies)
    exact_scores(root + "/wide.expected", rows, names, weights, people, copies)
    held = [i for i, row in enumerate(rows) if (row[0], 0) in dosages]
    exact_scores(root + "/dosage.expected", [rows[i] for i in held], ["CLEAN"], [one[i] for i in held], people, imputed)

    # Rows that a PGS Catalog flag says are not additive, or not about one variant.
    plain = [s for s in sites if len(s.alleles) == 2 and s.chrom not in "XY"]
    for name, flags in [("dominance", ["is_dominant", "is_recessive"]),
                        ("compound", ["is_interaction", "is_haplotype", "is_diplotype"])]:
        chosen = [(s, rng.choice(flags + [None]), "%.6g" % rng.gauss(0, 0.05)) for s in rng.sample(plain, 400)]
        write(root + "/%s.txt" % name, "#pgs_id=%s\n#genome_build=GRCh38\n" % name.upper() + "\t".join(
            ["chr_name", "chr_position", "effect_allele", "other_allele", "effect_weight"] + flags) + "\n" + "".join(
            "\t".join([s.chrom, str(s.pos), s.alleles[1], s.alleles[0], w] + [str(f == flag) for f in flags]) + "\n"
            for s, flag, w in chosen))
        flagged = {s.id: flag for s, flag, _ in chosen}

        def counted(site, allele, i):
            """A dominant row counts one copy at most, and a recessive one only what comes after the first."""
            dose = copies(site, allele, i)
            return dose if dose is None or flagged[site] is None else min(dose, 1000) if flagged[site] == "is_dominant" else max(dose - 1000, 0)

        scored = [(s, w) for s, flag, w in chosen if flag is None or name == "dominance"]  # a joint row has no dose
        exact_scores(root + "/%s.expected" % name, [(s.id, s.alleles[1], s.alleles[0]) for s, _ in scored], [name.upper()],
                     [[w] for _, w in scored], people, counted)
    write(root + "/other_build.txt", "#pgs_id=OTHER\n#genome_build=GRCh37\nchr_name\tchr_position\teffect_allele\tother_allele\t"
          "effect_weight\n" + "".join("%s\t%d\t%s\t%s\t0.1\n" % (s.chrom, s.pos, s.alleles[1], s.alleles[0]) for s in plain[::9]))
    haploid = [(s.id, s.alleles[1], s.alleles[0]) for s in sites if s.chrom == "X" and s.pos > PAR1_END]
    weights = [["%.6g" % rng.gauss(0, 0.1)] for _ in haploid]
    native_scores(root + "/x.tsv", haploid, ["X"], weights)
    exact_scores(root + "/x.expected", haploid, ["X"], weights, people, copies)

    # One consumer genotype file, with the reference it needs. Only sites it names count.
    snps = [s for s in plain if len(s.alleles[0]) == len(s.alleles[1]) == 1]
    write(root + "/consumer.txt", "# rsid\tchromosome\tposition\tgenotype\n" + "".join(
        "rs%d\t%s\t%d\t%s\n" % (i, s.chrom, s.pos,
                                "--" if s.calls[2] is None else "".join(s.alleles[a] for a in s.calls[2]))
        for i, s in enumerate(snps)))

    def one_person(name, told):
        """The rows of clean.tsv that a file of person 2 answers, and their score."""
        held = [(r, w) for r, w in zip(rows, one) if r[0] in told]
        exact_scores(root + "/%s.expected" % name, [r for r, _ in held], ["CLEAN"], [w for _, w in held], [people[2]],
                     lambda site, allele, _: copies(site, allele, 2))
        return held

    held = one_person("consumer", {s.id for s in snps})
    native_scores(root + "/snps.tsv", [r for r, _ in held], ["CLEAN"], [w for _, w in held])
    # The same person as a gVCF: a record for each site with an ALT, one without reads where the call is missing, and
    # blocks for all between. A block names its first base alone, so only the genome answers the rows inside it.
    records = []
    with open(root + "/reference.fa", "wb") as out:
        for c in ["1", "2", "22", "X", "Y"]:
            contig, here = bytearray(b"ACGT" * (6100000 // 4)), [s for s in sites if s.chrom == c]
            for s in here:
                contig[s.pos - 1:s.pos - 1 + len(s.alleles[0])] = s.alleles[0].encode()
            start = 10001
            for s in [] if c in "XY" else [s for s in here if s.calls[2] is None or any(s.calls[2])]:
                call = s.calls[2]
                if s.pos > start:
                    records.append((c, start, chr(contig[start - 1]), "<NON_REF>", "END=%d" % (s.pos - 1), "0/0:60:30"))
                records.append((c, s.pos, s.alleles[0][0], "<NON_REF>", "END=%d" % s.pos, "0/0:0:0") if call is None else
                               (c, s.pos, s.alleles[0], ",".join(s.alleles[1:] + ["<NON_REF>"]), ".", gt(call) + ":60:30"))
                start = s.pos + 1
            if c not in "XY":
                records.append((c, start, chr(contig[start - 1]), "<NON_REF>", "END=%d" % len(contig), "0/0:60:30"))
            out.write(b">" + c.encode() + b"\n")
            out.write(b"".join(contig[i:i + 60] + b"\n" for i in range(0, len(contig), 60)))
    with open(root + "/reference.fa", "rb") as text, gzip.GzipFile(root + "/reference.fa.gz", "wb", 1, mtime=0) as out:
        out.write(text.read())
    more = "".join('##%s=<ID=%s,Number=1,Type=Integer,Description="%s">\n' % line for line in [
        ("INFO", "END", "Last position"), ("FORMAT", "GQ", "Quality"), ("FORMAT", "DP", "Reads")])
    write(root + "/gvcf.vcf", vcf_header(["1", "2", "22"], [people[2]], ["GT"]).replace("##FORMAT", more + "##FORMAT", 1)
          + "".join("%s\t%d\t.\t%s\t%s\t.\t.\t%s\tGT:GQ:DP\t%s\n" % r for r in records))
    one_person("gvcf", {s.id for s in snps} & {"%s:%d" % r[:2] for r in records})

    # catalog: PGS Catalog files, with the faults real ones have.
    os.mkdir(root + "/catalog")

    def catalog(name, build, columns, lines, compressed=False):
        text = "###PGS CATALOG SCORING FILE\n#format_version=2.0\n#pgs_id=%s\n%s\n" % (name, build)
        text = (text + "\t".join(columns) + "\n" + "".join("\t".join(l) + "\n" for l in lines)).encode()
        path = "%s/catalog/%s%s" % (root, name, ".txt.gz" if compressed else ".txt")
        with (gzip.GzipFile(path, "wb", mtime=0) if compressed else open(path, "wb")) as out:
            out.write(text)

    def weight():
        return "%.6g" % rng.gauss(0, 0.05)

    pick = [s for s in sites if rng.random() < 0.5]
    harmonized = "#genome_build=GRCh37\n#HmPOS_build=GRCh38"
    catalog("PGS900001", harmonized,
            ["rsID", "chr_name", "chr_position", "effect_allele", "other_allele", "effect_weight", "hm_source",
             "hm_rsID", "hm_chr", "hm_pos", "hm_inferOtherAllele"],
            [["rs%d" % i, s.chrom, str(s.pos + 777), s.alleles[-1], s.alleles[0], weight(), "ENSEMBL", "rs%d" % i,
              s.chrom, str(s.pos), ""] for i, s in enumerate(pick)], compressed=True)
    catalog("PGS900002", "#genome_build=GRCh38", ["chr_name", "chr_position", "effect_allele", "effect_weight"],
            [["chr" + s.chrom, str(s.pos), rng.choice(s.alleles), weight()] for s in pick[::3]])
    messy = []
    for i, s in enumerate(pick[::2]):
        effect, other = rng.sample(s.alleles, 2)
        pos = s.pos
        fault = i % 11
        if fault == 0:
            effect, other = complement(effect), complement(other)
        elif fault == 1:
            pos += 1  # most likely no variant there
        elif fault == 2:
            effect = other
        elif fault == 3:
            other = "N"
        elif fault == 4:
            effect, other = effect.lower(), other.lower()
        elif fault == 5:
            messy.append([s.chrom, str(pos), effect, other, weight()])  # the same variant twice
        elif fault == 6:
            messy.append([s.chrom, str(pos), other, effect, weight()])  # and once from each side
        messy.append([s.chrom, str(pos), effect, other, weight()])
    rng.shuffle(messy)
    messy[7][1], messy[8][0] = "", "HLA"
    catalog("PGS900003", "#genome_build=GRCh38",
            ["chr_name", "chr_position", "effect_allele", "other_allele", "effect_weight"], messy)
    multi = [s for s in sites if len(s.alleles) > 2]
    catalog("PGS900004", "#genome_build=GRCh38",
            ["chr_name", "chr_position", "effect_allele", "other_allele", "effect_weight"],
            [[s.chrom, str(s.pos), a, b, weight()] for s in multi for a in s.alleles for b in s.alleles if a != b][::3])


def known(root):
    """Scores worked out by hand: two files that share variants, a site split over two rows, a person with
    half the calls, and one with three ALT copies at the split site. Its REF then has no possible dose, so
    the variant that BOTH names through its REF is missing for that person, and so is one that lacks a call."""
    people = ["ref", "het", "alt", "none", "half", "bad"]
    calls = [("1", 1000, "A", "G", "00 01 11 .. 01 00"), ("1", 2000, "C", "T", "00 01 11 .. .. 00"),
             ("1", 3000, "G", "T", "00 01 11 .. 00 00"), ("1", 50000, "A", "C", "00 01 00 .. 01 11"),
             ("1", 50000, "A", "G", "00 00 11 .. .. 01")]
    sites = [Site(c, pos, [ref, alt], [None if x == ".." else tuple(map(int, x)) for x in text.split()])
             for c, pos, ref, alt, text in calls]
    os.mkdir(root + "/folder")
    for name in ["known", "folder"]:
        write_bed(root + "/" + name, sites, people, [1, 2, 1, 2, 1, 2])
    write_bed(root + "/folder/other", [Site(s.chrom, s.pos, s.alleles, s.calls[::-1]) for s in sites], people, [1, 2, 1, 2, 1, 2])
    os.mkdir(root + "/known_scores")
    native_scores(root + "/known_scores/first.tsv", [("1:1000", "G", "A"), ("1:2000", "T", "C"), ("1:50000", "C", "A"),
                                                     ("1:50000", "G", "A")], ["ALT"], [["1"], ["2"], ["10"], ["-5"]])
    native_scores(root + "/known_scores/second.tsv", [("1:2000", "C", "T"), ("1:3000", "T", "G"), ("1:50000", "C", "A"),
                                                      ("1:50000", "A", "C"), ("1:50000", "G", "A")],
                  ["BOTH"], [["-4"], ["-6"], ["1"], ["0.5"], ["2"]])
    write(root + "/known.expected", "#IID\tALT_AVG\tALT_MISSING_PCT\tBOTH_AVG\tBOTH_MISSING_PCT\n"
          "ref\t0\t0\t-1.75\t0\nhet\t3.25\t0\t-2.125\t0\nalt\t-1\t0\t-2\t0\n"
          "none\t0\t100\t0\t100\nhalf\t5.5\t50\t0\t75\nbad\t3.75\t0\t-2\t25\n")

    # One site on two rows, the first without its second allele: it counts for those without a call on the other.
    # And one on two rows that name both alleles, where the second person's calls contradict each other.
    people = ["ref", "both", "het", "none", "hom"]
    rows = [(1000, [], "00 00 .. .. 00"), (1000, ["G"], "00 01 01 .. .."), (1500, ["G"], "00 01 00 00 00"),
            (1500, ["G"], "00 11 00 00 00"), (2000, ["G"], "01 01 01 01 01")]
    twice = [Site("1", pos, ["A"] + alt, [None if x == ".." else tuple(map(int, x)) for x in text.split()]) for pos, alt, text in rows]
    write(root + "/listed_twice.vcf", vcf_text(twice, ["1"], people))
    for s in twice:
        s.alleles = (s.alleles + ["0"])[:2]
    write_bed(root + "/listed_twice", twice, people, [1, 2, 1, 2, 1])
    native_scores(root + "/listed_twice.tsv", [("1:%d" % pos, "G", "A") for pos in (1000, 1500, 2000)], ["TWICE"], [["1"], ["4"], ["2"]])
    write(root + "/listed_twice.expected", "#IID\tTWICE_AVG\tTWICE_MISSING_PCT\n" + "".join("%s\t%r\t%r\n" % row for row in [
        ("ref", 2 / 3.0, 0.0), ("both", 1.5, 100 / 3.0), ("het", 1.0, 0.0), ("none", 1.0, 100 / 3.0), ("hom", 2 / 3.0, 0.0)]))


def haploid(root):
    """Three men and two women on an autosome, both parts of X, Y and MT. As in plink2, a man's one call on X is two
    copies, and a call on Y or MT is one, however the file writes it, so a heterozygous one there is half a copy.
    A DS without a GT does not say whether it goes up to one or two there, so it is no dose."""
    people, sexes = ["man_alt", "man_ref", "man_het", "woman_alt", "woman_het"], [1, 1, 1, 2, 2]
    table = [("AUTO", "1", 5000000, "01 00 01 11 01", "1000 200 900 1900 800"),
             ("PAR", "X", 1000000, "01 11 01 01 00", "1100 1800 900 900 100"),
             ("X", "X", 5000000, "1 0 01 11 01", "900 200 900 1900 800"), ("Y", "Y", 5000000, "1 0 01 . .", "900 200 900 . ."),
             ("MT", "MT", 5000, "1 0 01 1 0", "900 200 900 700 100")]
    sites = [Site(c, pos, ["A", "G"], [None if x == "." else tuple(map(int, x)) for x in calls.split()]) for _, c, pos, calls, _ in table]
    names, chroms, rows = [t[0] for t in table], ["1", "X", "Y", "MT"], [(s.id, "G", "A") for s in sites]
    dosages = {(s.id, i): None if x == "." else int(x) for s, t in zip(sites, table) for i, x in enumerate(t[4].split())}
    copies = lambda dose, at: dose * (1 if at[0][0] in "YM" else 2) // len(called[at])
    write_bed(root + "/haploid", sites, people, sexes)
    write(root + "/haploid.vcf", vcf_text(sites, chroms, people))
    text = vcf_text(sites, chroms, people, dosages)
    write(root + "/haploid_ds.vcf", text)
    write(root + "/haploid_ds_only.vcf", "".join(l if l[0] == "#" else "\t".join(
        l.split("\t")[:8] + [cell.strip().split(":")[1] for cell in l.split("\t")[8:]]) + "\n"
        for l in text.splitlines(True)))
    write(root + "/haploid_sex.txt", "#IID\tSEX\n" + "".join("%s\t%d\n" % x for x in zip(people, sexes)))
    weights = [["01"[i == k] for k in range(len(table))] for i in range(len(table))]
    native_scores(root + "/haploid.tsv", rows, names, weights)
    called = {(s.id, i): s.calls[i] for s in sites for i in range(len(people)) if s.calls[i]}
    for name, dose in [("haploid", lambda at: copies(1000 * sum(called[at]), at)), ("haploid_ds", lambda at: copies(dosages[at], at)),
                       ("haploid_ds_only", lambda at: dosages[at] if at[0] in (sites[0].id, sites[1].id) else None)]:
        exact_scores("%s/%s.expected" % (root, name), rows, names, weights, people,
                     lambda site, _, i: dose((site, i)) if (site, i) in called else None)


def limits(root):
    """Scores worked out by hand, of people named after what is unusual about their dosages. A dosage above
    two copies by more than its rounding is missing, and so is one of a person with three alleles. A GT of
    "." states no ploidy, and one of a single allele is of two copies alike. Dosages count to nine decimals.
    The files `men` and `phred` are on other scales. `named_phred` says so in its header, and its GT counts."""
    def vcf(name, fields, people, records):
        head = vcf_header(["1", "X"], people, fields)
        if "GP" in fields:
            head = head.replace("#CHROM", '##FORMAT=<ID=GP,Number=G,Type=Float,Description="Genotype posteriors">\n#CHROM')
        write("%s/%s.vcf" % (root, name), head + "".join(
            "%s\t%d\t.\t%s\t%s\t.\tPASS\t.\t%s\t%s\n" % (chrom, pos, ref, alt, ":".join(fields), "\t".join(calls.split()))
            for chrom, pos, ref, alt, calls in records))

    vcf("limits", ["GT", "DS"], ["plain", "above", "three", "rounded", "digits"], [
        ("1", 1000, "A", "G", "0/1:0.9 0/1:2.5 0/1/1:0.9 0/1:2.000001 0/1:0.1234567894"),
        ("1", 2000, "C", "T,G", "0/1:0.5,0.3 0/1:1.52,0.50 0/1/1:0.5,0.3 0/1:1.51,0.50 0/1:0.3333333333,0.3333333333"),
        ("1", 3000, "A", "C", ".:1.4 .:2.4 1:0.7 0/1:1 0/1:0.0000000005")])
    native_scores(root + "/limits.tsv", [("1:1000", "G", "A"), ("1:1000", "A", "G"), ("1:2000", "C", "T"), ("1:3000", "C", "A")],
                  ["ALT", "REF"], [["1", ""], ["", "1"], ["", "2"], ["1", ""]])
    write(root + "/limits.expected", "#IID\tALT_AVG\tALT_MISSING_PCT\tREF_AVG\tREF_MISSING_PCT\n"
          "plain\t1.15\t0\t1.75\t0\nabove\t0\t100\t0\t100\nthree\t1.4\t50\t0\t100\n"
          "rounded\t1.5\t0\t0\t0\ndigits\t0.0617283945\t0\t2.2716049395\t0\n")
    vcf("men", ["GT", "DS"], ["woman", "man"], [("X", 5000000, "A", "G", "0/1:1 1:1.9")])
    vcf("phred", ["GT", "GP"], ["one", "two"], [("X", 5000000, "A", "G", "0/1:30,0,40 0/0:0,30,60")])
    with open(root + "/phred.vcf") as made:
        write(root + "/named_phred.vcf", made.read().replace("Genotype posteriors", "Phred-scaled genotype posteriors"))
    write(root + "/named_phred.expected", "#IID\tALT_AVG\tALT_MISSING_PCT\none\t1\t0\ntwo\t0\t0\n")
    native_scores(root + "/x_site.tsv", [("X:5000000", "G", "A")], ["ALT"], [["1"]])

    # PLINK's own chromosome for the pseudoautosomal part of X.
    write_bed(root + "/par", [Site("25", 1000000, ["A", "G"], [(0, 0), (0, 1), (1, 1)])], ["ref", "het", "alt"], [2, 2, 2])
    native_scores(root + "/par.tsv", [("X:1000000", "G", "A")], ["ALT"], [["1"]])
    write(root + "/par.expected", "#IID\tALT_AVG\tALT_MISSING_PCT\nref\t0\t0\nhet\t1\t0\nalt\t2\t0\n")


def insertions(root):
    """One position with 40 insertions into the same repeat. A .bim does not say which allele is REF, so C and CA may be a
    deletion too. Someone with CA twice then has two copies or none, and the row can only be left out."""
    sites = [Site("1", 5000, ["C", "C" + "A" * k], [(0, int(i == k)) for i in range(50)]) for k in range(1, 41)]
    sites.append(Site("1", 9000, ["A", "G"], [(i % 2, int(i % 3 == 0)) for i in range(50)]))
    people = ["S%03d" % i for i in range(50)]
    write_bed(root + "/insertions", sites, people, [1] * 50)
    write(root + "/insertions.vcf", vcf_text(sites, ["1"], people))
    native_scores(root + "/insertions.tsv", [("1:5000", "CA", "C"), ("1:9000", "G", "A")], ["INS"], [["0.3"], ["0.7"]])
    for name, first, rows in [("insertions", 0, 1), ("inserted", 3, 2)]:  # without the row and with it
        write(root + "/%s.expected" % name, "#IID\tINS_AVG\tINS_MISSING_PCT\n" + "".join(
            "%s\t%r\t0\n" % (p, (first * (i == 1) + 7 * (i % 2 + (i % 3 == 0))) / (10.0 * rows)) for i, p in enumerate(people)))
    write(root + "/insertions.unmatched", "#score\tvariant_id\teffect_allele\tother_allele\treason\talleles_seen\n"
          "INS\t1:5000\tCA\tC\tseveral_alleles\t%s\n" % ",".join("C/C" + "A" * k for k in range(1, 41)))

    # An insertion and a deletion of the same base at one position: a score row for CA and C may mean either.
    people, copies = ["S%02d" % i for i in range(12)], [(i % 2, int(i % 4 == 1)) for i in range(12)]
    sites = [Site("1", 5000, ["C", "CA"], [(0, int(i % 3 == 0)) for i in range(12)]),
             Site("1", 5000, ["CA", "C"], [(0, int(i % 3 == 1)) for i in range(12)]), Site("1", 9000, ["A", "G"], copies)]
    write_bed(root + "/either", sites, people, [1] * 12)
    write(root + "/either.vcf", vcf_text(sites, ["1"], people))
    native_scores(root + "/either.tsv", [("1:5000", "CA", "C"), ("1:9000", "G", "A")], ["EITHER"], [["0.3"], ["0.7"]])
    write(root + "/either.expected", "#IID\tEITHER_AVG\tEITHER_MISSING_PCT\n" + "".join(
        "%s\t%r\t0\n" % (p, 7 * sum(c) / 10.0) for p, c in zip(people, copies)))
    write(root + "/either.unmatched", "#score\tvariant_id\teffect_allele\tother_allele\treason\talleles_seen\n"
          "EITHER\t1:5000\tCA\tC\tseveral_alleles\tC/CA,C/CA\n")


def carriers(root, n, count):
    """Sites with few carriers, which a PGEN stores as lists of sample numbers. plink2 writes a number in one byte
    more from 256 people on, and again from 65,536."""
    name = "people%d" % n
    rng, people, sites = random.Random(n), ["S%05d" % i for i in range(n)], []
    for k in range(count):
        calls = [(0, 0)] * n
        for i in rng.sample(range(n), rng.randint(1, 12)):
            calls[i] = rng.choice([(0, 1), (0, 1), (1, 1), None])
        sites.append(Site("1", 1000 + 10 * k, ["A", "G"], calls))
    write_bed("%s/%s" % (root, name), sites, people, [1 + i % 2 for i in range(n)])
    alt_scores("%s/%s" % (root, name), rng, sites, people)


def uncarried(root):
    """30 people at 120 sites, half of which have no carrier of the second allele. A file may then not name it:
    a .bim gives 0 and a VCF a dot. A score that counts the first allele still counts two copies."""
    rng, people = random.Random(30), ["S%02d" % i for i in range(30)]
    draw = lambda k: 0 if k % 2 else int(rng.random() < 0.3)
    sites = [Site("1", 1000 + 10 * k, ["A", "G"], [None if rng.random() < 0.05 else (draw(k), draw(k)) for _ in people])
             for k in range(120)]
    unnamed = lambda second: [s if any(c and sum(c) for c in s.calls) else Site(s.chrom, s.pos, ["A"] + second, s.calls) for s in sites]
    write_bed(root + "/named", sites, people, [1 + i % 2 for i in range(30)])
    write_bed(root + "/zero", unnamed(["0"]), people, [1 + i % 2 for i in range(30)])
    write(root + "/dot.vcf", vcf_text(unnamed([]), ["1"], people))
    calls_of = {s.id: s.calls for s in sites}
    rows = [(s.id, "A", "G") if k % 4 < 2 else (s.id, "G", "A") for k, s in enumerate(sites)]
    weights = [["%.6g" % rng.gauss(0, 0.1)] for _ in sites]
    native_scores(root + "/carried.tsv", rows, ["CARRIED"], weights)
    exact_scores(root + "/carried.expected", rows, ["CARRIED"], weights, people,
                 lambda site, allele, i: None if calls_of[site][i] is None else 1000 * calls_of[site][i].count("AG".index(allele)))


def phased(root):
    """Phased calls at sites with two ALTs, among them people who carry both."""
    rng, people = random.Random(12), ["S%02d" % i for i in range(60)]
    sites = [Site("1", 1000 + 10 * k, ["A", "G", "T"], [None if rng.random() < 0.04 else (
        rng.choice([0, 0, 1, 2]), rng.choice([0, 0, 1, 2])) for _ in people]) for k in range(90)]
    write(root + "/phased.vcf", vcf_text(sites, ["1"], people).replace("/", "|"))
    alt_scores(root + "/phased", rng, sites, people)


def alt_scores(prefix, rng, sites, people):
    """A score of one ALT of every site, and its exact answers."""
    by_id = {s.id: s for s in sites}
    rows, weights = [(s.id, rng.choice(s.alleles[1:]), s.alleles[0]) for s in sites], [["%.6g" % rng.gauss(0, 0.1)] for _ in sites]

    def copies(site, allele, i):
        call = by_id[site].calls[i]
        return None if call is None else 1000 * call.count(by_id[site].alleles.index(allele))

    native_scores(prefix + ".tsv", rows, ["ALT"], weights)
    exact_scores(prefix + ".expected", rows, ["ALT"], weights, people, copies)


def tabix(path):
    """Write the index that `tabix -p vcf` would: for each bin and each 16 kb window, where its records are."""
    chroms, at, line, begin = {}, 0, b"", 0
    with open(path, "rb") as data:
        for head in iter(lambda: data.read(18), b""):
            size = struct.unpack("<H", head[16:])[0] + 1
            text, cut = zlib.decompress(data.read(size - 18)[:-8], -15), 0
            while cut < len(text):
                stop = text.find(b"\n", cut) + 1
                line += text[cut:stop or len(text)]
                if not stop:
                    break
                after = at << 16 | stop if stop < len(text) else at + size << 16
                if line[:1] != b"#":
                    chrom, pos, _, ref = line.split(b"\t", 4)[:4]
                    first, last = int(pos) - 1, int(pos) + len(ref) - 2
                    number = next((base + (first >> shift) for shift, base in ((14, 4681), (17, 585), (20, 73), (23, 9), (26, 1))
                                   if first >> shift == last >> shift), 0)
                    bins, windows = chroms.setdefault(chrom, ({}, {}))
                    bins[number] = bins.get(number, (begin, 0))[0], after
                    for window in range(first >> 14, (last >> 14) + 1):
                        windows.setdefault(window, begin)
                line, begin, cut = b"", after, stop
            at += size
    names = b"".join(c + b"\0" for c in chroms)
    out = [b"TBI\1" + struct.pack("<8i", len(chroms), 2, 1, 2, 0, ord("#"), 0, len(names)) + names]
    for bins, windows in chroms.values():
        out.append(struct.pack("<i", len(bins)) + b"".join(struct.pack("<IiQQ", b, 1, *span) for b, span in bins.items()))
        offsets = [0]
        for window in range(max(windows) + 1):
            offsets.append(windows.get(window, offsets[-1]))
        out.append(struct.pack("<i%dQ" % (len(offsets) - 1), len(offsets) - 1, *offsets[1:]))
    bgzf(path + ".tbi", b"".join(out))


def small(root):
    rng = random.Random(20261215)
    n = 203
    people = ["S%03d" % i for i in range(n)]
    sexes = [1 + (i // POPULATIONS) % 2 for i in range(n)]
    sites = small_sites(rng, people, sexes)
    chroms = ["1", "2", "22", "X", "Y"]

    text = vcf_text(sites, chroms, people).encode()
    write(root + "/joined.vcf", text.decode())
    bgzf(root + "/joined_bgz.vcf.gz", text)
    bgzf(root + "/indexed.vcf.gz", text)
    tabix(root + "/indexed.vcf.gz")
    with gzip.GzipFile(root + "/joined_gz.vcf.gz", "wb", mtime=0) as out:
        out.write(text)
    bgzf(root + "/joined.bcf", bcf_bytes(sites, chroms, people))
    write(root + "/sex.txt", "#IID\tSEX\n" + "".join("%s\t%d\n" % pair for pair in zip(people, sexes)))

    rows = split(sites)
    write_bed(root + "/split", rows, people, sexes)
    write(root + "/split.vcf", vcf_text(rows, chroms, people))
    alone = max(range(n), key=lambda i: sum(s.calls[i] is None for s in rows))
    write_bed(root + "/alone", [Site(s.chrom, s.pos, s.alleles, [s.calls[alone]]) for s in rows],
              [people[alone]], [sexes[alone]])
    shuffled = rows[:]
    rng.shuffle(shuffled)
    write_bed(root + "/shuffled", shuffled, people, sexes)
    # Every variant on two rows with each person called on one of them, so nothing changes; and the
    # same with one person called differently on both, who then has no call at all.
    for name, conflict in [("twice", False), ("conflict", True)]:
        doubled = []
        for s in rows:
            for half in (0, 1):
                calls = [c if i % 2 == half else None for i, c in enumerate(s.calls)]
                if conflict:
                    calls[5] = (half, half)
                doubled.append(Site(s.chrom, s.pos, s.alleles, calls))
        write_bed(root + "/" + name, doubled, people, sexes)
    os.mkdir(root + "/beds")
    os.mkdir(root + "/vcfs")
    for c in chroms:
        write_bed("%s/beds/chr%s" % (root, c), [r for r in rows if r.chrom == c], people, sexes)
        bgzf("%s/vcfs/chr%s.vcf.gz" % (root, c),
             vcf_text([s for s in sites if s.chrom == c], [c], people).encode())

    noise = random.Random(1)
    biallelic = [s for s in sites if len(s.alleles) == 2 and s.chrom not in "XY"]
    dosages = {(s.id, i): None if call is None else min(2000, max(0, 1000 * sum(call) + noise.choice([0, 0, -70, 49, 131])))
               for s in biallelic for i, call in enumerate(s.calls)}
    write(root + "/dosage.vcf", vcf_text(biallelic, chroms[:3], people, dosages))
    bgzf(root + "/dosage.bcf", bcf_bytes(biallelic, chroms[:3], people, dosages))
    small_scores(root, rng, sites, people, dosages)
    known(root)
    limits(root)
    haploid(root)
    insertions(root)
    carriers(root, 256, 400)
    phased(root)
    uncarried(root)
    as_callers_write(root, sites, chroms, people)

    listed = biallelic[::2]
    half = [i for i in range(n) if i // POPULATIONS // 2 % 2]  # of both sexes
    write(root + "/half.txt", "".join(people[i] + "\n" for i in half))
    write(root + "/sites.txt", "".join("%s\t%d\n" % (s.chrom, s.pos) for s in listed))
    write(root + "/sites.ids", "".join(s.id + "\n" for s in listed))

    def screen(name, kept, common, called):
        """The sites of sites.txt with an allele frequency from 1/common up and 1/called missing at most, among these people."""
        passed = []
        for s in listed:
            calls = [s.calls[i] for i in kept if s.calls[i] is not None]
            copies, alleles = sum(map(sum, calls)), 2 * len(calls)
            if calls and common * min(copies, alleles - copies) >= alleles and called * (len(kept) - len(calls)) <= len(kept):
                passed.append(s)
        write(root + "/" + name, "".join("%s\t%d\n" % (s.chrom, s.pos) for s in passed))
        return passed

    present = [i for i in range(n) if 5 * sum(s.calls[i] is None for s in listed) <= len(listed)]
    assert 0 < len(present) < n
    write(root + "/present.txt", "".join(people[i] + "\n" for i in present))
    screen("screened.txt", present, 20, 20)
    common = screen("half_screened.txt", half, 50, 0)

    # A fit takes chromosomes 1 to 22 of a file unless it is told otherwise.
    autosomal, everyone = [s for s in rows if s.chrom not in "XY"], range(n)
    fit_exactly(root + "/all-sites", autosomal, everyone, people)
    spaced = [autosomal[i * len(autosomal) // 2000] for i in range(2000)]
    fit_exactly(root + "/markers", spaced, everyone, people, lambda i, j: abs(i - j) <= 10)
    fit_exactly(root + "/everything", common, half, people, lambda i, j: abs(common[i].pos - common[j].pos) <= 50000)
    calibration(root, rng, 1200, 2)


def calibration(root, rng, n, k):
    """Training and prediction tables with k PCs, for a score whose effect varies with ancestry."""
    def row(*values):
        return "\t".join(v if isinstance(v, str) else "%.6g" % v for v in values) + "\n"

    pcs = "".join("\tPC%d" % (i + 1) for i in range(k)) + "\n"
    tables = {"binary": ["phenotype\tscore\tsex" + pcs], "continuous": ["phenotype\tscore\tsex" + pcs],
              "predict": ["sample_id\tscore\tsex" + pcs],
              "survival": ["sample_id\tage_entry\tage_exit\tevent_target\tevent_competing\tscore\tsex" + pcs],
              "survival_predict": ["sample_id\tage_entry\tage_exit\tscore\tsex" + pcs]}
    true = {"binary": ["sample_id\tprediction\n"], "continuous": ["sample_id\tprediction\n"],
            "survival": ["sample_id\tconditional_risk\n"]}
    for i in range(n):
        name, sex, pc = "T%05d" % i, rng.randint(0, 1), [rng.gauss(0, 1) for _ in range(k)]
        person = [rng.gauss(0, 1), sex] + pc
        index = -0.5 + 0.2 * sex + 0.3 * pc[0] + (0.5 + 0.15 * pc[1]) * person[0]
        tables["binary"].append(row(float(rng.gauss(0, 1) < index), *person))
        tables["continuous"].append(row(index + rng.gauss(0, 1), *person))
        tables["predict"].append(row(name, *person))
        entry = rng.uniform(40, 60)
        failure = entry + rng.expovariate(0.03 * math.exp(0.4 * index))
        other, censored = entry + rng.expovariate(0.01), entry + rng.uniform(5, 25)
        leave = min(failure, other, censored)
        tables["survival"].append(row(name, entry, leave, float(leave == failure), float(leave == other), *person))
        tables["survival_predict"].append(row(name, entry, entry + 10, *person))
        true["binary"].append(row(name, 0.5 * math.erfc(-index / 2 ** 0.5)))
        true["continuous"].append(row(name, index))
        true["survival"].append(row(name, 1 - math.exp(-0.3 * math.exp(0.4 * index))))
    for name, lines in tables.items():
        write("%s/%s.tsv" % (root, name), "".join(lines))
    for name, lines in true.items():
        write("%s/%s.expected" % (root, name), "".join(lines))


def hard_calibration(root, rng):
    """Tables that calibration once failed on."""
    scores = [math.exp((i + 0.5) / 64 * 2.5) - 4.0 for i in range(64)]
    signal = [0.6 * x + 1.3 * math.sin(i * 2.3) for i, x in enumerate(scores)]
    middle = sorted(signal)[32]
    tables = {"skewed": ["phenotype\tscore\tsex\n"] + ["%d\t%r\t%d\n" % (signal[i] > middle, scores[i], i % 2) for i in range(64)]}
    lines = ["phenotype\tscore\tsex" + "".join("\tPC%d" % (i + 1) for i in range(6)) + "\n"]
    for _ in range(200):
        z, sex, pc = rng.gauss(0, 1), rng.randint(0, 1), [rng.gauss(0, 1) for _ in range(6)]
        case = rng.gauss(0, 1) < -1 + 0.2 * sex + 0.3 * pc[0] + 0.55 * z
        lines.append("%d\t%r\t%d" % (case, -7.55e-4 + 4.51e-4 * z, sex) + "".join(
            "\t%r" % (x * scale) for x, scale in zip(pc, [98.7, 82.2, 54.4, 29.4, 4.9, 35.2])) + "\n")
    tables["raw"] = lines
    for name, lines in tables.items():
        write("%s/%s.tsv" % (root, name), "".join(lines))
        ids = ["sample_id"] + ["T%03d" % i for i in range(len(lines) - 1)]
        write("%s/%s_predict.tsv" % (root, name), "".join(i + "\t" + l.split("\t", 1)[1] for i, l in zip(ids, lines)))


# ---------------------------------------------------------------- large

def bernoulli(rng, n, p):
    """n independent bits, each 1 with probability p to eight binary digits, or sixteen for a rare p."""
    digits = 8 if p == 0 or p >= 1 / 256.0 else 16
    level, bits = int(round(p * 2 ** digits)), 0
    for _ in range(digits):
        draw = rng.getrandbits(n)
        bits = bits | draw if level & 1 else bits & draw
        level >>= 1
    return bits


SPREAD = [bytes(sum((b >> shift + i & 1) << 2 * i for i in range(4)) for b in range(256)) for shift in (0, 4)]


def interleave(low, high, n):
    out = 0
    for shift, plane in enumerate((low, high)):
        plane = plane.to_bytes((n + 7) // 8, "little")
        wide = bytearray(2 * len(plane))
        wide[0::2], wide[1::2] = plane.translate(SPREAD[0]), plane.translate(SPREAD[1])
        out |= int.from_bytes(wide, "little") << shift
    return out.to_bytes(2 * ((n + 7) // 8), "little")[:(n + 3) // 4]


def real(root, name, source):
    """A score file as the PGS Catalog serves it, and 40 women called at its sites. Half of the sites have the
    effect allele as REF, and some calls are missing."""
    rng, people = random.Random(name), ["woman%d" % i for i in range(40)]
    with open(source, "rb") as packed, open("%s/%s.txt.gz" % (root, name), "wb") as out:
        out.write(packed.read())
    with gzip.open(source, "rt", encoding="utf-8") as text:
        head, *lines = [l.rstrip("\n").split("\t") for l in text if l[0] != "#"]
    rows, sites = [dict(zip(head, l)) for l in lines], {}
    for r in rows:
        common = rng.random()
        site = Site(r["hm_chr"], int(r["hm_pos"]), [r["effect_allele"], r["other_allele"]][::rng.choice([1, -1])], [
            None if rng.random() < 0.02 else (int(rng.random() < common), int(rng.random() < common)) for _ in people])
        assert set("".join(site.alleles)) <= set(BASES)
        sites[site.id] = site
    assert len(sites) == len(rows)
    write_bed("%s/%s" % (root, name), sorted(sites.values(), key=lambda s: (int(s.chrom) if s.chrom.isdigit() else 23, s.pos)),
              people, [2] * len(people))

    def copies(site, allele, i):
        call = sites[site].calls[i]
        return None if call is None else 1000 * call.count(sites[site].alleles.index(allele))

    exact_scores("%s/%s.expected" % (root, name), [("%s:%s" % (r["hm_chr"], r["hm_pos"]), r["effect_allele"], r["other_allele"])
                                                   for r in rows], [name], [[r["effect_weight"]] for r in rows], people, copies)


def cohort(prefix, rng, n, autosomal, sex_chromosomes=False, rare=lambda pos: False):
    """A .bed of POPULATIONS equal groups; returns its autosomal sites."""
    each = n // POPULATIONS
    everyone = (1 << n) - 1
    male = int("01" * (n // 2), 2)
    sites = []
    with open(prefix + ".bed", "wb") as bed, open(prefix + ".bim", "w") as bim:
        bed.write(b"\x6c\x1b\x01")
        plan = [(str(c), autosomal // 22 + (c <= autosomal % 22), 100000000 // c) for c in range(1, 23)]
        if sex_chromosomes:
            plan += [("X", 2000, 150000000), ("Y", 500, 26000000)]
        for chrom, count, end in plan:
            for pos in sorted(rng.sample(range(2800000, 2800000 + end), count)):
                ref = rng.choice(BASES)
                alt = rng.choice([b for b in BASES if b != ref])
                base = 2.0 ** rng.randint(-15, -9) if rare(pos) else rng.random() ** 2 * 0.5 + 0.004
                first = second = 0
                for k in range(POPULATIONS):
                    p = min(0.99, max(0.0, base + rng.gauss(0, 0.15) * (base * (1 - base)) ** 0.5))
                    first |= bernoulli(rng, each, p) << k * each
                    second |= bernoulli(rng, each, p) << k * each
                missing = bernoulli(rng, n, rng.choice([0, 0.004, 0.01, 0.03]))
                if chrom in "XY":
                    second = second & ~male | first & male
                if chrom == "Y":
                    missing |= ~male & everyone
                low = (~(first | second) & everyone) | missing
                high = ~(first & second) & everyone & ~missing
                bed.write(interleave(low, high, n))
                bim.write("%s\t%s:%d\t0\t%d\t%s\t%s\n" % (chrom, chrom, pos, pos, alt, ref))
                if chrom not in "XY":
                    sites.append((chrom, pos, ref, alt))
    write(prefix + ".fam", "".join("0 P%06d 0 0 %d -9\n" % (i, 1 if male >> i & 1 else 2) for i in range(n)))
    return sites


def random_score(path, rng, sites, names):
    """A weight for every site, with either allele as the effect allele."""
    rows = [("%s:%d" % s[:2],) + (s[2:] if rng.random() < 0.5 else s[:1:-1]) for s in sites]
    native_scores(path, rows, names, [["%.6g" % rng.gauss(0, 0.01) for _ in names] for _ in rows])


def cohort_with_scores(root, rng, n, *shape, **options):
    sites = cohort(root + "/cohort", rng, n, *shape, **options)
    write(root + "/tenth.txt", "".join("P%06d\n" % i for i in range(0, n, 10)))
    write(root + "/single.txt", "P%06d\n" % (n // 2 + 1))
    with open(root + "/cohort.fam") as fam:
        sexes = ["%s\t%s\n" % (l.split()[1], l.split()[4]) for l in fam]
    write(root + "/sex.txt", "#IID\tSEX\n" + "".join(sexes))
    write(root + "/tenth_sex.txt", "#IID\tSEX\n" + "".join(sexes[::10]))
    write(root + "/autosomes.txt", "".join("%s\t%d\n" % s[:2] for s in sites))
    random_score(root + "/one.tsv", rng, sites, ["ONE"])
    random_score(root + "/sparse.tsv", rng, sites[::80], ["SPARSE"])
    random_score(root + "/hundred.tsv", rng, sites, ["H%d" % i for i in range(100)])
    return sites


def genome(prefix, rng, count):
    """One person's .bed of many variants; returns every tenth site."""
    pairs, sites = [(a, b) for a in BASES for b in BASES if a != b], []
    with open(prefix + ".bed", "wb") as bed, open(prefix + ".bim", "w") as bim:
        bed.write(b"\x6c\x1b\x01")
        for c in range(1, 23):
            n = count // 22 + (c <= count % 22)
            bed.write(bytes(rng.choices((0, 2, 3, 1), (10, 20, 69, 1), k=n)))
            here = [(str(c), 10000 + i * (100000000 // c // n)) + pair for i, pair in enumerate(rng.choices(pairs, k=n))]
            bim.write("".join("%s\t%s:%d\t0\t%d\t%s\t%s\n" % (chrom, chrom, pos, pos, alt, ref) for chrom, pos, ref, alt in here))
            sites += here[::10]
    write(prefix + ".fam", "0 ME 0 0 2 -9\n")
    return sites


def huge(root):
    rng = random.Random(8)
    sites = cohort_with_scores(root, rng, 500000, 20000, rare=lambda pos: pos % 2)
    for name, odd in [("common", 0), ("rare", 1)]:
        random_score("%s/%s.tsv" % (root, name), rng, [s for s in sites if s[1] % 2 == odd], [name.upper()])
    random_score(root + "/million.tsv", rng, genome(root + "/genome", rng, 10000000), ["MILLION"])
    sites = cohort(root + "/array", rng, 3000, 500000)
    os.mkdir(root + "/heavy")  # 5,000 scores of 20 to 20,000 rows, about 14 million weights
    for i in range(5000):
        random_score(root + "/heavy/S%04d.tsv" % i, rng, sorted(rng.sample(sites, int(20 * 1000 ** rng.random()))), ["S%04d" % i])


def large(root):
    rng = random.Random(7)
    sites = cohort_with_scores(root, rng, 50000, 40000, True)
    os.mkdir(root + "/many")  # a catalog: 5,000 files of 200 sites
    for i in range(5000):
        random_score(root + "/many/M%04d.tsv" % i, rng, sorted(rng.sample(sites, 200)), ["M%04d" % i])
    # Fewer people than a biobank, and all the markers of an array.
    random_score(root + "/array.tsv", rng, cohort(root + "/array", rng, 3000, 500000), ["ARRAY"])

    # One person's imputed genome, with the cohort's sites among half a million others.
    calls = ["0/0:0.02"] * 6 + ["0/1:1.01", "0/1:0.97", "1/1:1.99", "./.:."]
    known = {s[:2]: s[2:] for s in sites}
    lines, scored = [vcf_header([str(c) for c in range(1, 23)], ["ME"], ["GT", "DS"])], []
    for c in map(str, range(1, 23)):
        for pos in sorted(set(range(10000, 10000 + 100 * (500000 // 22), 100)) | {p for chrom, p in known if chrom == c}):
            ref, alt = known.get((c, pos)) or rng.sample(BASES, 2)
            lines.append("%s\t%d\t%s:%d\t%s\t%s\t.\tPASS\t.\tGT:DS\t%s\n" % (c, pos, c, pos, ref, alt, rng.choice(calls)))
            if rng.random() < 0.4:
                scored.append((c, pos, ref, alt))
    bgzf(root + "/person.vcf.gz", "".join(lines).encode())
    random_score(root + "/genome.tsv", rng, scored, ["GENOME"])
    calibration(root, rng, 20000, 6)
    hard_calibration(root, rng)
    carriers(root, 65536, 60)


if __name__ == "__main__":
    {"small": small, "large": large, "huge": huge}[sys.argv[1]](sys.argv[2])
