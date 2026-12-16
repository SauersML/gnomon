"""Times `gnomon score` on one BGZF VCF for several builds and panel sizes, and compares their sums.

    python3 benches/vcf_index_probe.py WORKDIR NAME=BINARY [NAME=BINARY ...]
        [--samples N] [--variants N] [--panels N,N,...] [--repeats N]

Writes a synthetic cohort to WORKDIR as calls.vcf.gz with a tabix index, and the same file
without one, then scores each panel with each build in turn, `--repeats` times. Every .sscore must
equal the first build's byte for byte. The file is read once first, so all runs find it cached.
Needs only the standard library.
"""
import argparse
import multiprocessing
import os
import random
import statistics
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

BLOCK = 0xFF00
EOF_BLOCK = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")
SPACING = 700
CHUNK = 2_000


def bgzf_block(data):
    deflate = zlib.compressobj(6, zlib.DEFLATED, -15)
    body = deflate.compress(data) + deflate.flush()
    head = bytes.fromhex("1f8b08040000000000ff060042430200") + struct.pack("<H", len(body) + 25)
    return head + body + struct.pack("<II", zlib.crc32(data), len(data))


def locus(variant, variants):
    """Two chromosomes of equal length."""
    half = (variants + 1) // 2
    return (1, 10_000 + SPACING * variant) if variant < half else (2, 10_000 + SPACING * (variant - half))


def chunk(task):
    """One chunk's blocks, and for each of its records its locus and where it starts and ends."""
    first, last, variants, samples = task
    draw = random.Random(first)
    pool = []
    for _ in range(64):
        frequency = draw.betavariate(0.4, 1.6)
        alleles = draw.choices("10", (frequency, 1 - frequency), k=2 * samples)
        pool.append("\t".join(f"{a}|{b}" for a, b in zip(alleles[::2], alleles[1::2])))
    text, spans, offset = [], [], 0
    for variant in range(first, last):
        chromosome, position = locus(variant, variants)
        row = draw.choice(pool)
        turn = 4 * draw.randrange(samples)
        row = row[turn:] + "\t" + row[: turn - 1] if turn else row
        line = f"chr{chromosome}\t{position}\trs{variant}\tA\tG\t.\tPASS\t.\tGT\t{row}\n".encode()
        spans.append((chromosome, position, offset, offset + len(line)))
        offset += len(line)
        text.append(line)
    text = b"".join(text)
    blocks = [bgzf_block(text[at : at + BLOCK]) for at in range(0, len(text), BLOCK)]
    starts = [0]
    for block in blocks:
        starts.append(starts[-1] + len(block))
    place = lambda at: (starts[at // BLOCK], at % BLOCK)
    return b"".join(blocks), [(c, p, place(a), place(b)) for c, p, a, b in spans]


def write_cohort(directory, samples, variants):
    path = directory / "calls.vcf.gz"
    names = "\t".join(f"s{n}" for n in range(samples))
    header = bgzf_block(
        (
            "##fileformat=VCFv4.2\n##contig=<ID=chr1>\n##contig=<ID=chr2>\n"
            '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
            f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{names}\n"
        ).encode()
    )
    tasks = [(at, min(at + CHUNK, variants), variants, samples) for at in range(0, variants, CHUNK)]
    windows = {1: {}, 2: {}}
    with path.open("wb") as out, multiprocessing.Pool(len(os.sched_getaffinity(0))) as pool:
        out.write(header)
        for blocks, spans in pool.imap(chunk, tasks):
            base = out.tell()
            out.write(blocks)
            for chromosome, position, start, end in spans:
                start, end = ((base + block) << 16 | within for block, within in (start, end))
                window = (position - 1) >> 14
                held = windows[chromosome].get(window)
                windows[chromosome][window] = (held[0] if held else start, end)
        out.write(EOF_BLOCK)
    index = b"TBI\1" + struct.pack("<8i", 2, 2, 1, 2, 0, ord("#"), 0, 10) + b"chr1\0chr2\0"
    for held in windows.values():
        index += struct.pack("<i", len(held))
        for window, (start, end) in held.items():
            index += struct.pack("<IiQQ", 4681 + window, 1, start, end)
        linear, start = [], 0
        for window in range(max(held) + 1):
            start = held[window][0] if window in held else start
            linear.append(start)
        index += struct.pack(f"<i{len(linear)}Q", len(linear), *linear)
    blocks = [bgzf_block(index[at : at + BLOCK]) for at in range(0, len(index), BLOCK)]
    Path(f"{path}.tbi").write_bytes(b"".join(blocks) + EOF_BLOCK)
    bare = directory / "bare.vcf.gz"
    os.link(path, bare)
    return path, bare


def write_panel(path, size, variants):
    draw = random.Random(size)
    chosen = sorted(draw.sample(range(variants), size))
    with path.open("w") as out:
        out.write("variant_id\teffect_allele\tother_allele\tpanel\n")
        for variant in chosen:
            chromosome, position = locus(variant, variants)
            out.write(f"{chromosome}:{position}\tG\tA\t{draw.gauss(0, 0.05):.6f}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("builds", nargs="+")
    parser.add_argument("--samples", type=int, default=2_500)
    parser.add_argument("--variants", type=int, default=200_000)
    parser.add_argument("--panels", default="100,10000,200000")
    parser.add_argument("--repeats", type=int, default=3)
    options = parser.parse_args()
    builds = [build.split("=", 1) for build in options.builds]
    options.directory.mkdir(parents=True, exist_ok=True)
    began = time.perf_counter()
    inputs = write_cohort(options.directory, options.samples, options.variants)
    print(f"cohort: {options.samples} samples, {options.variants} variants, {inputs[0].stat().st_size / 2**20:.0f} MiB, written in {time.perf_counter() - began:.0f} s")
    inputs[0].read_bytes()
    for size in map(int, options.panels.split(",")):
        panel = options.directory / f"panel{size}.tsv"
        write_panel(panel, size, options.variants)
        expected = None
        for genotypes in inputs:
            seconds = {name: [] for name, _ in builds}
            for repeat in range(options.repeats):
                for name, binary in builds:
                    prefix = options.directory / f"out-{size}-{genotypes.name}-{name}-{repeat}"
                    began = time.perf_counter()
                    run = subprocess.run(
                        [binary, "score", panel, genotypes, "--out", prefix], capture_output=True, text=True
                    )
                    seconds[name].append(time.perf_counter() - began)
                    if run.returncode:
                        sys.exit(f"{name} failed on {genotypes.name}:\n{run.stderr[-3000:]}")
                    written = Path(f"{prefix}.sscore").read_bytes()
                    expected = expected or written
                    if written != expected:
                        sys.exit(f"{name} gives other sums on {genotypes.name} with {size} variants")
            for name, taken in seconds.items():
                print(f"{size:>8} variants  {genotypes.name:<13} {name:<8} median {statistics.median(taken):8.3f} s  all {' '.join(f'{t:.3f}' for t in taken)}", flush=True)
    print("every .sscore equals the first build's byte for byte")


if __name__ == "__main__":
    main()
