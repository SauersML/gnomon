In order to have a widely usable set of SNVs for PCA, we should intersect multiple files. Since PCA is not affected much by thinning, we don't have to worry about deleting SNVs.

- Sites with low missingness in the All of Us cohort's microarray data
- Sites present in GDA, all GSA versions
- Sites present in common DTC microarray chips

First, let's get sites with low missingness (99.99%+ call rate) in All of Us:
```
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display


def _vmiss_path_for_outprefix(out_prefix: Path) -> Path:
    # plink2 writes "<out>.vmiss" (string concat), NOT suffix replacement
    return Path(str(out_prefix) + ".vmiss")


def _looks_like_vmiss(p: Path) -> tuple[bool, str]:
    """
    plink2 .vmiss header (whitespace-delimited) looks like:
      #CHROM  ID  MISSING_CT  OBS_CT  F_MISS
    """
    try:
        if not p.exists():
            return (False, "missing")
        if p.stat().st_size < 64:
            return (False, "too_small")
        with p.open("r") as f:
            hdr = f.readline().strip().split()
        hs = set(hdr)
        ok = (("F_MISS" in hs) and ("ID" in hs) and (("#CHROM" in hs) or ("CHROM" in hs)))
        if not ok:
            return (False, "bad_header:" + " ".join(hdr[:8]))
        return (True, "ok")
    except Exception as e:
        return (False, f"error:{type(e).__name__}")


def _search_dirs(prefix: Path, out_dir_p: Path) -> list[Path]:
    # Real dirs in your environment; ordered by likelihood
    dirs = [
        out_dir_p.resolve(),                    # e.g. ../../workspaces -> /home/jupyter/workspaces
        Path.cwd().resolve(),
        Path.cwd().parent.resolve(),
        (Path.cwd() / "../..").resolve(),
        prefix.parent.resolve(),                # /home/jupyter
        (prefix.parent / "workspaces").resolve(),  # /home/jupyter/workspaces
        Path.home().resolve(),                  # /home/jupyter
        (Path.home() / "workspaces").resolve(), # /home/jupyter/workspaces
        Path("/home/jupyter/workspaces"),
        Path("/home/jupyter"),
        Path("/home"),
        Path("/tmp"),
    ]
    out = []
    seen = set()
    for d in dirs:
        s = str(d)
        if s in seen:
            continue
        seen.add(s)
        if d.exists():
            out.append(d)
    return out


def _find_cached_vmiss(prefix_name: str, out_prefix: Path, search_dirs: list[Path]) -> tuple[Path | None, list[tuple[Path, str]]]:
    checked: list[tuple[Path, str]] = []

    # 0) Most likely: exactly where THIS invocation would write it
    expected = _vmiss_path_for_outprefix(out_prefix)
    ok, why = _looks_like_vmiss(expected)
    checked.append((expected, why))
    if ok:
        return expected, checked

    # 1) Common known names
    want_names = [
        f"{prefix_name}.missingness.vmiss",
        f"{prefix_name}.missingness.variantonly.vmiss",
        f"{prefix_name}.vmiss",
    ]

    candidates: list[Path] = []

    for d in search_dirs:
        for nm in want_names:
            p = d / nm
            ok, why = _looks_like_vmiss(p)
            if p.exists():
                checked.append((p, why))
            if ok:
                candidates.append(p)

    # 2) Glob fallback
    for d in search_dirs:
        for p in sorted(d.glob(f"{prefix_name}*.vmiss")):
            ok, why = _looks_like_vmiss(p)
            checked.append((p, why))
            if ok:
                candidates.append(p)

    if not candidates:
        return None, checked

    best = sorted(set(candidates), key=lambda x: x.stat().st_mtime, reverse=True)[0]
    return best, checked


def _run_plink2_variant_missingness(prefix: Path, out_prefix: Path, threads: int) -> Path:
    plink2 = shutil.which("plink2")
    if not plink2:
        raise RuntimeError("plink2 not found on PATH.")

    cmd = [
        plink2,
        "--bfile", str(prefix),
        "--missing", "variant-only",
        "--threads", str(threads),
        "--out", str(out_prefix),
    ]

    vmiss_path = _vmiss_path_for_outprefix(out_prefix)
    log_path = Path(str(out_prefix) + ".log")
    stdout_path = Path(str(out_prefix) + ".stdout.txt")
    stderr_path = Path(str(out_prefix) + ".stderr.txt")

    print("STEP 2/4: CACHE MISS -> running plink2 now (PER-VARIANT missingness only).")
    print("         " + " ".join(cmd))
    print(f"         expected output: {vmiss_path}")

    status = display("  0%  |  plink2 starting", display_id=True)
    t0 = time.time()
    last_update = 0.0
    last_pct: int | None = 0
    last_stage = "plink2 running"

    with stdout_path.open("w") as f_out, stderr_path.open("w") as f_err:
        p = subprocess.Popen(
            cmd,
            stdout=f_out,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert p.stderr is not None

        for line in p.stderr:
            f_err.write(line)
            s = line.strip()
            if not s:
                continue

            if s.startswith("Calculating "):
                last_stage = s.split("...")[0].strip()

            m = re.search(r"(\d{1,3})%\s*$", s)
            if m:
                last_pct = int(m.group(1))

            now = time.time()
            if (now - last_update) >= 0.75:
                elapsed = now - t0
                pct_txt = f"{last_pct:3d}%" if last_pct is not None else "   ?%"
                status.update(f"{pct_txt}  |  {last_stage}  |  {elapsed:,.1f}s elapsed")
                last_update = now

        rc = p.wait()

    if rc != 0:
        raise RuntimeError(
            f"plink2 failed (exit={rc}). See:\n"
            f"  {log_path}\n  {stderr_path}\n  {stdout_path}"
        )

    ok, why = _looks_like_vmiss(vmiss_path)
    if not ok:
        raise FileNotFoundError(f"Expected vmiss not found/invalid: {vmiss_path} ({why}). See {log_path}")

    status.update("100%  |  done")
    print(f"STEP 2/4: plink2 DONE -> {vmiss_path}")
    return vmiss_path


def _derive_pos_from_id_if_possible(vmiss_df: pd.DataFrame) -> tuple[pd.Series, float]:
    """
    If ID is like chr1:598858:A:C, extract 598858.
    Returns (pos_series_int32_with_NA, success_fraction).
    """
    # extract digits between first and second colon
    pos = vmiss_df["ID"].astype("string").str.extract(r"^[^:]+:(\d+):", expand=False)
    ok_mask = pos.notna()
    ok_frac = float(ok_mask.mean()) if len(pos) else 0.0
    pos_int = pd.to_numeric(pos, errors="coerce").astype("Int64")  # nullable
    return pos_int, ok_frac


def snp_callrate_lists(
    bfile_prefix: str,
    out_dir: str,
    callrate_lo: float = 0.9999,
    threads: int | None = None,
    use_cache: bool = True,
) -> dict[str, Path]:
    prefix = Path(bfile_prefix).expanduser().resolve()
    bed = prefix.with_suffix(".bed")
    bim = prefix.with_suffix(".bim")
    fam = prefix.with_suffix(".fam")

    print("STEP 1/4: INPUT CHECK")
    print(f"  bfile prefix: {prefix}")
    if not (bed.exists() and bim.exists() and fam.exists()):
        raise FileNotFoundError(f"Missing bed/bim/fam:\n  {bed}\n  {bim}\n  {fam}")

    out_dir_p = Path(out_dir).expanduser().resolve()
    out_dir_p.mkdir(parents=True, exist_ok=True)
    if threads is None:
        threads = max(1, (os.cpu_count() or 1))

    out_prefix = out_dir_p / f"{prefix.name}.missingness"
    expected_vmiss = _vmiss_path_for_outprefix(out_prefix)

    print("STEP 2/4: FIND OR BUILD .vmiss (so we can skip plink2 if already present)")
    print(f"  expected vmiss: {expected_vmiss}")
    print(f"  cache enabled:  {use_cache}")

    search_dirs = _search_dirs(prefix=prefix, out_dir_p=out_dir_p)
    print("  searching dirs:")
    for d in search_dirs:
        print(f"   - {d}")

    vmiss_path: Path | None = None
    checked: list[tuple[Path, str]] = []
    if use_cache:
        vmiss_path, checked = _find_cached_vmiss(prefix_name=prefix.name, out_prefix=out_prefix, search_dirs=search_dirs)

    if vmiss_path is not None:
        print("STEP 2/4: CACHE HIT -> using existing vmiss (plink2 will NOT run).")
        print(f"  vmiss: {vmiss_path}")
    else:
        # if we saw anything and rejected it, print one concrete reason
        rejected = [(p, why) for (p, why) in checked if p.exists() and why != "ok"]
        if rejected:
            p, why = rejected[0]
            print(f"  note: found candidate but rejected it: {p} ({why})")
        vmiss_path = _run_plink2_variant_missingness(prefix=prefix, out_prefix=out_prefix, threads=threads)

    print("STEP 3/4: LOAD .vmiss + PRODUCE chr,pos LISTS")
    vmiss = pd.read_csv(
        vmiss_path,
        sep=r"\s+",
        usecols=["#CHROM", "ID", "F_MISS"],
        dtype={"#CHROM": "string", "ID": "string", "F_MISS": "float32"},
        engine="c",
    ).rename(columns={"#CHROM": "chr", "F_MISS": "f_miss"})

    # Fast path: parse pos from ID if it encodes it (your file does)
    pos_int, ok_frac = _derive_pos_from_id_if_possible(vmiss)
    if ok_frac >= 0.999:
        vmiss["pos"] = pos_int.astype("int32")
        using_bim = False
        print(f"  pos source: parsed from ID (success {ok_frac*100:.3f}%) -> NOT reading .bim")
        base_df = vmiss[["chr", "pos", "f_miss"]]
        n_total = int(base_df.shape[0])
    else:
        # Fallback: map ID -> BP via .bim (works for rsIDs etc.)
        using_bim = True
        print(f"  pos source: ID parsing insufficient ({ok_frac*100:.3f}%) -> mapping via .bim")

        bim_df = pd.read_csv(
            bim,
            sep=r"\s+",
            header=None,
            usecols=[0, 1, 3],
            names=["chr", "ID", "pos"],
            dtype={"chr": "string", "ID": "string", "pos": "int32"},
            engine="c",
        )
        fmiss_series = vmiss.set_index("ID")["f_miss"]
        bim_df["f_miss"] = bim_df["ID"].map(fmiss_series)

        n_unmapped = int(bim_df["f_miss"].isna().sum())
        if n_unmapped:
            print(f"  note: {n_unmapped:,} variants had no f_miss mapping; excluded from denominator.")
        base_df = bim_df.dropna(subset=["f_miss"])[["chr", "pos", "f_miss"]]
        n_total = int(base_df.shape[0])

    fmiss = base_df["f_miss"].to_numpy(dtype=np.float32, copy=False)
    mask_100 = (fmiss == 0.0)
    fmiss_max = np.float32((1.0 - float(callrate_lo)) + 1e-15)
    mask_lo = (fmiss <= fmiss_max)

    out_100 = out_dir_p / f"{prefix.name}.snps_callrate_100.tsv"
    out_lo  = out_dir_p / f"{prefix.name}.snps_callrate_ge_{callrate_lo:.4f}.tsv"

    base_df.loc[mask_100, ["chr", "pos"]].to_csv(out_100, sep="\t", index=False)
    base_df.loc[mask_lo,  ["chr", "pos"]].to_csv(out_lo,  sep="\t", index=False)

    c100 = int(mask_100.sum())
    clo = int(mask_lo.sum())
    p100 = (c100 / n_total) * 100.0 if n_total else 0.0
    plo = (clo / n_total) * 100.0 if n_total else 0.0

    print("STEP 4/4: SUMMARY")
    print(f"  Total SNPs considered:      {n_total:,}")
    print(f"  100% call rate (F_MISS=0):  {c100:,} ({p100:.4f}%)  -> {out_100}")
    print(f"  >= {callrate_lo*100:.4f}% call rate:   {clo:,} ({plo:.4f}%)  -> {out_lo}")
    print(f"  used .bim mapping:          {using_bim}")
    print("DONE")

    return {
        "missingness_file": vmiss_path,
        "snps_callrate_100_tsv": out_100,
        f"snps_callrate_ge_{callrate_lo:.4f}_tsv": out_lo,
    }


paths = snp_callrate_lists(
    bfile_prefix="../../arrays",
    out_dir="../../workspaces",
    callrate_lo=0.9999,
    threads=4,
    use_cache=True,
)
paths
```

## The list in `data/`

`data/snp_intersection_final_hg38_chrpos.txt` has the 56,330 sites that ten public files share: consumer
files of 23andMe and AncestryDNA, and the marker lists of 23andMe v4, HumanHap550, OmniExpress, Omni5 and
the Global Screening Array v3 and v4. The call rates from above do not enter it. This makes it again:

```
python3 -m pip install pyliftover
python3 scripts/build_intersection_snp_list.py
```

The script names its sources at the top. It downloads them, tells the genome build of each from its name,
its header and its positions, and intersects the seven on GRCh37 (58,234 sites) and the three on GRCh38
(416,842). It moves the first set to GRCh38 and keeps the sites that both have. The counts are those of
11 February 2026; `data/snp_intersection_summary.json`, which each run writes, has them for every source.

Three more lists on GRCh37 are left out, because nothing remained with them: UCSC's tables of Illumina 550
and Affymetrix 6.0, and the UK Biobank Axiom array.
