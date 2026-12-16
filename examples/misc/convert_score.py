#!/usr/bin/env python3
"""Score direct-to-consumer genotype exports using convert_genome + gnomon.

Pipeline:
1. Convert DTC text -> VCF (via convert_genome)
2. Score converted VCF with gnomon

Required dependencies:
- gnomon
- convert_genome

Usage:
    python examples/misc/convert_score.py
    python examples/misc/convert_score.py --assembly GRCh38

The example downloads public sample genomes into the output directory.
"""

from __future__ import annotations

import argparse
import gzip
import selectors
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import BinaryIO, Iterator
from urllib.error import HTTPError
from urllib.request import urlopen

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).resolve().parent / "convert_score_output"

PGS_IDS = ("PGS000007", "PGS000317", "PGS004869", "PGS000507")
PGS_BASE_URL = "https://ftp.ebi.ac.uk/pub/databases/spot/pgs/scores"

SAMPLE_GENOMES = (
    (
        "https://raw.githubusercontent.com/SauersML/reagle/refs/heads/main/data/kat_suricata/23andme_genome_kat_suricata_v5_full_20171221130201.txt",
        "kat_suricata_23andme_v5",
        "23andme_genome_kat_suricata_v5_full_20171221130201.txt",
        "GRCh37",  # The source file explicitly declares reference assembly build 37.
    ),
)


@dataclass
class ScoreResult:
    pgs_id: str
    average: float
    missing_pct: float


def debug(msg: str) -> None:
    print(f"[convert_score] {msg}", flush=True)


def _format_seconds(seconds: float) -> str:
    return f"{seconds:.1f}s"


def run_command(
    argv: list[str],
    cwd: Path | None = None,
    *,
    live: bool = False,
    heartbeat_seconds: int = 30,
    heartbeat_label: str | None = None,
) -> subprocess.CompletedProcess[str]:
    debug(f"$ {' '.join(map(str, argv))}")

    if not live:
        result = subprocess.run(argv, capture_output=True, text=True, cwd=cwd)
        if result.returncode != 0:
            if result.stdout:
                print(result.stdout)
            if result.stderr:
                print(result.stderr, file=sys.stderr)
            raise RuntimeError(f"Command failed: {' '.join(map(str, argv))}")
        return result

    start = time.monotonic()
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    assert proc.stdout is not None  # for type-checkers
    selector = selectors.DefaultSelector()
    selector.register(proc.stdout, selectors.EVENT_READ)
    captured: list[str] = []
    last_heartbeat = start
    label = heartbeat_label or Path(argv[0]).name

    while True:
        now = time.monotonic()
        timeout = max(0.0, heartbeat_seconds - (now - last_heartbeat))
        events = selector.select(timeout)

        if events:
            line = proc.stdout.readline()
            if line:
                line = line.rstrip("\n")
                captured.append(line)
                print(line, flush=True)
                continue
            if proc.poll() is not None:
                break
        else:
            elapsed = _format_seconds(time.monotonic() - start)
            debug(f"{label} still running ({elapsed})...")
            last_heartbeat = time.monotonic()

        if proc.poll() is not None:
            break

    remainder = proc.stdout.read()
    if remainder:
        for line in remainder.splitlines():
            captured.append(line)
            print(line, flush=True)

    return_code = proc.wait()
    elapsed = _format_seconds(time.monotonic() - start)
    if return_code != 0:
        tail = "\n".join(captured[-30:])
        if tail:
            print(tail, file=sys.stderr)
        raise RuntimeError(
            f"Command failed after {elapsed}: {' '.join(map(str, argv))}"
        )

    debug(f"Completed in {elapsed}: {Path(argv[0]).name}")
    result = subprocess.CompletedProcess(
        argv,
        returncode=0,
        stdout="\n".join(captured),
        stderr="",
    )
    return result


@contextmanager
def atomic_output(destination: Path) -> Iterator[BinaryIO]:
    """Publish a cache entry only after its writer has completed successfully."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False) as handle:
        partial = Path(handle.name)
        try:
            yield handle
            handle.close()
            partial.replace(destination)
        finally:
            handle.close()
            partial.unlink(missing_ok=True)


def stream_download(url: str, destination: Path) -> None:
    if destination.exists():
        debug(f"Using cached {destination.name}")
        return

    # The server can refuse connections for a minute or two.
    for wait in (5, 15, 30, 60, None):
        debug(f"Downloading {url}")
        try:
            with urlopen(url, timeout=30) as response, atomic_output(destination) as handle:
                shutil.copyfileobj(response, handle)
                expected = response.headers.get("Content-Length")
                if expected is not None and handle.tell() != int(expected):
                    raise OSError(f"Incomplete download from {url}: expected {expected} bytes, received {handle.tell()}")
            return
        except (HTTPException, OSError) as exc:
            # A client error (a missing file) stays; a server or network one may pass.
            if wait is None or (isinstance(exc, HTTPError) and exc.code < 500):
                raise RuntimeError(f"Download failed: {exc}") from exc
            debug(f"Download failed: {exc}. Trying again in {wait} s")
            time.sleep(wait)


def require_binary(name: str, install_hint: str, preferred: tuple[Path, ...] = ()) -> Path:
    for candidate in preferred:
        if candidate.exists() and candidate.is_file():
            debug(f"Using local {name} at {candidate}")
            return candidate
    found = shutil.which(name)
    if found:
        debug(f"Using {name} at {found}")
        return Path(found)
    raise RuntimeError(f"{name} not found. Install with:\n  {install_hint}")


def download_pgs_score(pgs_id: str, cache_dir: Path, assembly: str) -> Path:
    filename = f"{pgs_id}_hmPOS_{assembly}.txt"
    target = cache_dir / filename

    if target.exists():
        debug(f"Using cached {target.name}")
        return target

    gz_path = cache_dir / f"{filename}.gz"
    url = f"{PGS_BASE_URL}/{pgs_id}/ScoringFiles/Harmonized/{filename}.gz"

    try:
        stream_download(url, gz_path)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Could not download harmonized score for {pgs_id} ({assembly}). {exc}"
        ) from exc

    debug(f"Decompressing {gz_path.name}")
    try:
        with gzip.open(gz_path, "rb") as src, atomic_output(target) as dst:
            shutil.copyfileobj(src, dst)
    finally:
        gz_path.unlink(missing_ok=True)
    return target


def convert_genome_to_vcf(
    convert_genome_bin: Path,
    genome_path: Path,
    sample_id: str,
    reference: Path | None,
    output_dir: Path,
    assembly: str,
    input_build: str,
) -> Path:
    start = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    vcf_path = output_dir / f"{sample_id}.{input_build}-to-{assembly}.vcf"

    if vcf_path.exists():
        debug(f"Using cached {vcf_path.name}")
        return vcf_path

    cmd = [
        str(convert_genome_bin),
        str(genome_path),
        str(vcf_path),
        "--format",
        "vcf",
        "--output-build",
        assembly,
        "--input-build",
        input_build,
    ]
    if reference is not None:
        cmd.extend(["--reference", str(reference)])

    debug(f"Starting conversion for {sample_id} ({genome_path.name})")
    # Converter failures may leave a partial VCF and sidecars. Publish only the
    # completed VCF; temporary outputs live on the same filesystem as the cache.
    with TemporaryDirectory(dir=output_dir, prefix=f".{sample_id}.") as staging:
        staged_vcf = Path(staging) / vcf_path.name
        cmd[2] = str(staged_vcf)
        run_command(
            cmd,
            live=True,
            heartbeat_seconds=30,
            heartbeat_label=f"convert_genome:{sample_id}",
        )
        if not staged_vcf.is_file() or staged_vcf.stat().st_size == 0:
            raise RuntimeError(f"convert_genome did not produce output: {staged_vcf}")
        staged_vcf.replace(vcf_path)
    debug(f"Finished conversion for {sample_id} in {_format_seconds(time.monotonic() - start)}")
    return vcf_path


def parse_sscore(path: Path) -> list[ScoreResult]:
    results: list[ScoreResult] = []
    with open(path, encoding="utf-8") as handle:
        header: list[str] | None = None
        for line in handle:
            if line.startswith("#REGION"):
                continue
            if header is None:
                header = line.strip().lstrip("#").split("\t")
                continue
            values = line.strip().split("\t")
            i = 1
            while i < len(values):
                if header[i].endswith("_AVG"):
                    results.append(
                        ScoreResult(
                            pgs_id=header[i].replace("_AVG", ""),
                            average=float(values[i]),
                            missing_pct=float(values[i + 1]),
                        )
                    )
                    i += 2
                else:
                    i += 1
    return results


def score_vcf(gnomon_bin: Path, score_file: Path, vcf_path: Path, assembly: str) -> Path:
    start = time.monotonic()
    build = "37" if assembly == "GRCh37" else "38"
    score_name = score_file.stem.replace(f"_hmPOS_{assembly}", "")
    debug(f"Scoring {vcf_path.name} with {score_name}")
    run_command(
        [str(gnomon_bin), "score", str(score_file), str(vcf_path), "--build", build],
        live=True,
        heartbeat_seconds=30,
        heartbeat_label=f"gnomon-score:{score_name}",
    )

    sscore = vcf_path.parent / f"{vcf_path.stem}_{score_file.stem}.sscore"
    if not sscore.exists():
        raise RuntimeError(f"Score output not found: {sscore}")
    debug(f"Finished scoring {score_name} in {_format_seconds(time.monotonic() - start)}")
    return sscore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assembly",
        choices=["GRCh37", "GRCh38"],
        default="GRCh37",
        help="Assembly for harmonized score downloads and gnomon scoring.",
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Optional FASTA reference path passed to convert_genome.",
    )
    return parser


def main() -> None:
    run_start = time.monotonic()
    args = build_parser().parse_args()

    gnomon = require_binary(
        "gnomon",
        "curl -fsSL https://raw.githubusercontent.com/SauersML/gnomon/main/install.sh | bash",
        preferred=(
            REPO_ROOT / "target" / "release" / "gnomon",
            REPO_ROOT / "target" / "debug" / "gnomon",
        ),
    )
    convert_genome = require_binary(
        "convert_genome",
        "cargo build --release --bin gnomon --bin convert_genome",
        preferred=(REPO_ROOT / "target" / "release" / "convert_genome",),
    )

    output_dir = OUTPUT_DIR / args.assembly
    output_dir.mkdir(parents=True, exist_ok=True)
    score_cache = output_dir / "scores"
    score_cache.mkdir(parents=True, exist_ok=True)
    converted_dir = output_dir / "converted"
    converted_dir.mkdir(parents=True, exist_ok=True)
    genome_cache = output_dir / "genomes"
    genome_cache.mkdir(parents=True, exist_ok=True)

    genomes: list[tuple[Path, str, str]] = []
    for url, sample_id, filename, input_build in SAMPLE_GENOMES:
        genome_path = genome_cache / filename
        stream_download(url, genome_path)
        genomes.append((genome_path, sample_id, input_build))

    all_results: dict[str, dict[str, ScoreResult]] = {}

    total_samples = len(genomes)
    total_scores = len(PGS_IDS)
    for sample_index, (genome_path, sample_id, input_build) in enumerate(genomes, start=1):
        sample_start = time.monotonic()
        debug(f"[sample {sample_index}/{total_samples}] Processing {sample_id} ({genome_path.name})")
        vcf_path = convert_genome_to_vcf(
            convert_genome,
            genome_path,
            sample_id,
            args.reference,
            converted_dir,
            args.assembly,
            input_build,
        )

        sample_scores: dict[str, ScoreResult] = {}
        for score_index, pgs_id in enumerate(PGS_IDS, start=1):
            debug(f"[sample {sample_index}/{total_samples}] [score {score_index}/{total_scores}] {pgs_id}")
            score_file = download_pgs_score(pgs_id, score_cache, args.assembly)
            sscore_path = score_vcf(gnomon, score_file, vcf_path, args.assembly)
            for result in parse_sscore(sscore_path):
                sample_scores[result.pgs_id] = result
        all_results[sample_id] = sample_scores
        debug(
            f"[sample {sample_index}/{total_samples}] Completed {sample_id} in "
            f"{_format_seconds(time.monotonic() - sample_start)}"
        )

    print("\n" + "=" * 60)
    print(f"SCORE SUMMARY ({args.assembly})")
    print("=" * 60)
    for sample_id, scores in all_results.items():
        print(f"\n{sample_id}:")
        for pgs_id, result in sorted(scores.items()):
            print(f"  {pgs_id}: avg={result.average:.6f}, missing={result.missing_pct:.1f}%")

    for sample_id, scores in all_results.items():
        missing = set(PGS_IDS) - set(scores)
        if missing:
            raise AssertionError(f"{sample_id} missing scores: {missing}")

    debug(f"All assertions passed. Total runtime: {_format_seconds(time.monotonic() - run_start)}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
