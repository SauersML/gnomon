"""Time and compare `gnomon project` between builds, on synthetic people at a model's own sites.

    project_bench.py WORK MODEL_JSON_ZST NAME=BINARY [NAME=BINARY ...] [--cohort N] [--repeats R]

Every build projects the same files, in alternating order, each with its own HOME, so that no
build reads another's model cache. Times are wall seconds of the whole command. Scores are
compared with the first build's. Needs only the standard library and the `zstd` program.
"""
import argparse, array, json, os, random, shutil, statistics, struct, subprocess, sys, time, zlib
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("work", type=Path)
parser.add_argument("model", type=Path)
parser.add_argument("builds", nargs="+")
parser.add_argument("--cohort", type=int, default=2000)
parser.add_argument("--repeats", type=int, default=5)
args = parser.parse_args()
builds = [build.split("=", 1) for build in args.builds]
name = args.model.name.removesuffix(".json.zst")
args.work.mkdir(parents=True, exist_ok=True)
model_json = args.work / f"{name}.json"
subprocess.run(["zstd", "-dqf", args.model, "-o", model_json], check=True)
model = json.loads(model_json.read_bytes())
keys = [(k["chromosome"], k["position"], *k["alleles"]) for k in model["variant_keys"]]
freqs = model["scaler"]["frequencies"]
del model
rng = random.Random(7)


def person_codes(count):
    """PLINK codes of `count` people at every model variant: 0 A1/A1, 1 missing, 2 het, 3 A2/A2."""
    rows = []
    for p in freqs:
        row = bytearray((count + 3) // 4)
        for i in range(count):
            u = rng.random()
            alt = (rng.random() < p) + (rng.random() < p)
            row[i >> 2] |= (1 if u < 0.004 else (0, 2, 3)[alt]) << (2 * (i & 3))
        rows.append(bytes(row))
    return rows


def write_fileset(prefix, rows, sites, people):
    with open(f"{prefix}.bed", "wb") as out:
        out.write(b"\x6c\x1b\x01")
        out.writelines(rows)
    with open(f"{prefix}.bim", "w") as out:
        out.writelines(f"{c}\t{c}:{p}\t0\t{p}\t{a}\t{b}\n" for c, p, a, b in sites)
    with open(f"{prefix}.fam", "w") as out:
        out.writelines(f"P{i}\tP{i}\t0\t0\t0\t-9\n" for i in range(people))


def bgzf(out, data):
    for start in range(0, len(data), 65280):
        chunk = data[start:start + 65280]
        packer = zlib.compressobj(6, zlib.DEFLATED, -15)
        body = packer.compress(chunk) + packer.flush()
        out.write(b"\x1f\x8b\x08\x04\0\0\0\0\0\xff\x06\0BC\x02\0" + struct.pack("<H", len(body) + 25))
        out.write(body + struct.pack("<II", zlib.crc32(chunk), len(chunk)))


one = person_codes(1)
write_fileset(args.work / "array1", one, keys, 1)

# A whole genome: the model's variants among ten times as many others.
order = {chrom: rank for rank, chrom in enumerate(dict.fromkeys(k[0] for k in keys))}
taken = {(k[0], k[1]) for k in keys}
last = {}
for chrom, position, *_ in keys:
    last[chrom] = max(last.get(chrom, 0), position)
span = sum(last.values())
extra = []
for chrom, end in last.items():
    for position in rng.sample(range(10_000, end), min(end - 10_000, int(10 * len(keys) * end / span))):
        if (chrom, position) not in taken:
            extra.append(((chrom, position, "A", "C"), b"\x00"))
rows = sorted([*zip(keys, one), *extra], key=lambda r: (order[r[0][0]], r[0][1]))
write_fileset(args.work / "genome1", [r[1] for r in rows], [r[0] for r in rows], 1)
with open(args.work / "genome1.vcf.gz", "wb") as out:
    text = ["##fileformat=VCFv4.2\n", '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n']
    text += [f"##contig=<ID=chr{chrom}>\n" for chrom in order]
    text.append("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tP0\n")
    calls = ("0/0", "./.", "0/1", "1/1")
    # The .bim above lists the model's allele order; code 0 is two copies of its first allele.
    text += [f"chr{c}\t{p}\t.\t{a}\t{b}\t50\tPASS\t.\tGT\t{calls[row[0] & 3]}\n" for (c, p, a, b), row in rows]
    bgzf(out, "".join(text).encode())
    out.write(bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000"))
del rows, extra

# A cohort: random rows of plausible frequency, repeated per variant from a small pool.
pool = {}
for p in freqs:
    pool.setdefault(round(p, 2), None)
for p in pool:
    codes = [(1 if rng.random() < 0.004 else (0, 2, 3)[(rng.random() < p) + (rng.random() < p)]) for _ in range(args.cohort + 64)]
    pool[p] = bytes(sum(codes[i + j] << (2 * j) for j in range(4)) for i in range(0, args.cohort + 60, 4))
width = (args.cohort + 3) // 4
write_fileset(args.work / "cohort", (pool[round(p, 2)][:width] for p in freqs), keys, args.cohort)

cases = [("array1", "array1.bed", args.repeats), ("genome1", "genome1.bed", args.repeats),
         ("genome1 VCF.gz", "genome1.vcf.gz", args.repeats), (f"cohort {args.cohort}", "cohort.bed", args.repeats)]


def run(build, binary, data, home):
    place = args.work / f"run-{build}"
    shutil.rmtree(place, ignore_errors=True)
    place.mkdir()
    stem = data.split(".")[0]
    for suffix in ((".bed", ".bim", ".fam") if data.endswith(".bed") else (".vcf.gz",)):
        os.symlink(args.work / (stem + suffix), place / (stem + suffix))
    env = dict(os.environ, HOME=str(home))
    start = time.perf_counter()
    done = subprocess.run([binary, "project", "--model", name, place / data], env=env, capture_output=True, text=True)
    seconds = time.perf_counter() - start
    if done.returncode:
        sys.exit(f"{build} on {data} failed\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
    raw = next(place.glob("*.projection_scores.bin")).read_bytes()
    rows, cols = struct.unpack("<QQ", raw[12:28])
    return seconds, rows, array.array("d", raw[32:32 + 8 * rows * cols]), done.stdout + done.stderr


for build, binary in builds:
    home = args.work / f"home-{build}"
    shutil.rmtree(home, ignore_errors=True)
    home.mkdir()
    seconds, *_ = run(build, binary, "array1.bed", home)
    print(f"{build:>10}  first use, with the download  {seconds:8.3f} s", flush=True)

for label, data, repeats in cases:
    times, first, log = {b: [] for b, _ in builds}, {}, {}
    for _ in range(repeats + 1):
        for build, binary in builds:
            seconds, rows, scores, text = run(build, binary, data, args.work / f"home-{build}")
            times[build].append(seconds)
            if first.setdefault(build, scores) != scores:
                print(f"{build:>10}  {label}: scores differ between repeats")
            log[build] = text
    reference = first[builds[0][0]]
    for build, _ in builds:
        worst = max((abs(a - b) for a, b in zip(reference, first[build])), default=0.0)
        size = max(map(abs, reference))
        # The first run of each case warms the page cache and is not counted.
        print(f"{build:>10}  {label:<16} median {statistics.median(times[build][1:]):8.3f} s  "
              f"min {min(times[build][1:]):8.3f} s  largest difference {worst:.2e} of {size:.2e}", flush=True)
        for line in log[build].splitlines():
            if any(word in line for word in ("time:", "overlap", "Match kinds", "WARNING")):
                print(f"{'':>12}{line.strip()}")
