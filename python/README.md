# gnomon (Python)

Native, in-process Python bindings for the
[`SauersML/gnomon`](https://github.com/SauersML/gnomon) polygenic-score engine.
The wheel contains the Rust core through PyO3; it does not invoke a command-line
binary.

## Install

```bash
pip install gnomon-pgs
```

There are wheels for Linux and macOS, on x86-64 and on ARM. Those for x86-64 need a
processor with AVX2. Elsewhere `pip` builds from source, which needs nightly Rust.

## API

```python
import gnomon

# Every function that writes takes `out`, a prefix, and returns the path of its
# main file. Without `out` the files go beside the genotypes.

# Compute raw polygenic scores.
gnomon.score(
    "PGS004536,PGS001320",
    "/data/cohort/arrays",
    build="38",
    emit_components=False,
    out="/data/cohort/results",
    leave_out_joint_rows=False,
)

# Place one person's calls on the alleles of a reference panel before scoring.
gnomon.score(
    "PGS004536",
    "/data/genome.vcf.gz",
    reference="/cache/hg38.fa",
    panel="/cache/1kg_panel.vcf",
    inferred_sex="male",
)

# A genome from a sequencing laboratory: leave the calls missing whose FILTER is
# neither PASS nor missing. Without this they count. project and sex take it too.
gnomon.score("PGS004536", "/data/genome.vcf.gz", set_failed_calls_missing=True)

# Project genotypes onto a built-in HWE-PCA model.
gnomon.project(
    "/data/cohort/arrays",
    build="38",
    model="hwe_1kg_hgdp_gsa_v3",
    output_manifest="/data/cohort/projection.json",
)

# Write every sample's sex to /data/cohort/results.sex.tsv, or return the first
# sample's: "male", "female" or "unknown".
gnomon.sex("/data/cohort/arrays", out="/data/cohort/results")
gnomon.infer_sex("/data/cohort/arrays")

# Return a built-in model's variant-key document as JSON.
gnomon.model("hwe_1kg_hgdp_gsa_v3")
```

Rust failures are raised as Python exceptions by the native extension. Import
failure means the wheel or extension build is incomplete; no alternate runtime
is selected.
