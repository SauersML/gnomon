# gnomon
<img width="282" height="154" alt="Gnomon Logo" src="https://github.com/user-attachments/assets/73185e7e-09eb-4bc9-a82c-62d7102f4341" />

---

## Overview

Gnomon is a high-performance Rust engine for computing and calibrating polygenic scores at biobank scale. It combines streaming genotype processing with penalized generalized additive models to produce calibrated risk predictions that account for population structure and sex-specific effects.

## Architecture

- **[`cli/`](cli/)** – Run polygenic score calculations, fit ancestry models, and train calibration models from the command line. See [`cli/README.md`](cli/README.md) for usage.
- **[`score/`](score/)** – Calculate raw polygenic scores for individuals from genotype data and published score files. See [`score/README.md`](score/README.md) for examples.
- **[`map/`](map/)** – Infer genetic ancestry by fitting and projecting samples onto principal components that capture population structure. See [`map/README.md`](map/README.md) for details.
- **[`calibrate/`](calibrate/)** – Calibration and survival workflows.
- **[`terms/`](terms/)** – Infer sample-level metadata terms, starting with sex inference. See [`terms/README.md`](terms/README.md) for CLI usage and integration tips.
- **[`examples/`](examples/)** – Reproduce published polygenic score analyses and validate calibration performance.

## Installation

### Automatic Install (Recommended)
Installs the latest binary for your platform (macOS/Linux/Windows):
```bash
# macOS / Linux / Windows (Git Bash)
curl -fsSL https://raw.githubusercontent.com/SauersML/gnomon/main/install.sh | bash
```
The installer bootstraps itself from the latest `main` commit SHA to avoid stale cached script bodies.

### Build from Source
To build the latest development version:
```
# Install Rust nightly
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y && { for f in ~/.bashrc ~/.profile; do [ -f "$f" ] || touch "$f"; grep -qxF 'source "$HOME/.cargo/env"' "$f" || printf '\n# Rust / Cargo\nsource "$HOME/.cargo/env"\n' >> "$f"; done; } && source "$HOME/.cargo/env" && rustup toolchain install nightly && rustup default nightly
```

Run some commands:
```
# Build gnomon
git clone https://github.com/SauersML/gnomon.git
cd gnomon
rustup override set nightly
cargo build --release
```

Or to update an existing gnomon repo:
```
git pull --ff-only origin main
```
A fast-forward pull refuses rather than discards when you have local commits or
uncommitted edits. Resolve those yourself, so that no update throws away work
you have not pushed.

```
# Compute a polygenic score
./target/release/gnomon score PGS003725 path/to/genotypes
```

```
# Fit a PCA model
./target/release/gnomon fit path/to/genotypes --components 10
```

```
# Fit a PCA model using common variants only
./target/release/gnomon fit path/to/genotypes --components 10 --maf 0.01
```

For array-scale biobank data, sample and marker missingness can be screened in
the fit itself without writing an intermediate PLINK fileset:

```
./target/release/gnomon fit path/to/aou-array.bed --components 20 \
  --mind 0.05 --geno 0.05 --maf 0.01 --threads 4 --out results/aou
```

The QC order matches PLINK: `--list`/`--markers`, then `--keep`, `--mind`,
`--geno`, and `--maf`. Thresholds are inclusive, so a sample or variant exactly
at its requested maximum missingness is retained. PCA frequencies, LD weights,
loadings, scores, and sample manifests are all computed from the final retained
sample set.

`--out PREFIX` writes the complete artifact set under that prefix (for example,
`results/aou.hwe.json` and `results/aou.hwe_scores.bin`) without touching the
genotype directory. This makes simultaneous ancestry-specific fits safe and
removes the need to stage or symlink PLINK files. Without `--out`, artifacts
remain beside the input for quick interactive runs.

`--ld` is safe by default on biobank arrays: when no expert overrides are
provided it uses a 500 kbp physical window and, on a PLINK or PGEN source, an
evenly spaced 100,000-marker budget. This matters because a full 1.2M-marker
array with 500 kbp local solves can take days. A streamed VCF or BCF cannot be
thinned before it is read, so there the fit keeps every variant it streams, or
every `--list` variant it matches; pass a shorter `--list` to fit on fewer.
Pass `--markers`, `--bp_window`, or `--sites_window` explicitly to override the
production defaults.

`--threads N` configures both the fit-local and process-wide Rayon pools before
any fit work starts, so library kernels cannot silently escape the requested
worker ceiling. Scheduler CPU affinity remains an additional deployment guard,
not a requirement for correct CLI behavior.

```
# Infer sample sex
./target/release/gnomon terms --sex path/to/genotypes
```

```
# Train a calibration model
./target/release/gnomon train training_data.tsv --num-pcs 6
```

```
# Apply calibration to new samples
./target/release/gnomon infer test_data.tsv --model model.json
```

Each subcommand writes outputs to the current directory or alongside the input data. `gnomon score`, `gnomon terms` and `gnomon fit` take `--out PREFIX` to write under a prefix instead, which leaves the input directory untouched and lets concurrent runs share inputs. Run `gnomon --help` or `gnomon <subcommand> --help` for detailed options.

## Inferring sample metadata

Use `gnomon terms --sex` to derive per-sample sex labels directly from genotype
data. The command accepts any input supported by the PCA and scoring pipelines
(PLINK trios, per-chromosome directories, or VCF/BCF files, including remote
URIs) and streams variants in blocks so even biobank-scale cohorts fit in memory.

`sex.tsv` is written next to the genotype source (or to `PREFIX.sex.tsv` with
`--out PREFIX`) with one row per individual and
two columns: `IID` (copied from the `.fam` record or VCF header) and the final
`Sex` call (`male`/`female`). The inference engine automatically selects the
appropriate genome build by inspecting the maximum X-chromosome position and
ignores any loci outside chromosomes X and Y. See [`terms/README.md`](terms/README.md)
for deeper implementation details and library integration examples.


## Corrected results

Earlier builds gave wrong numbers in these cases, without a message. If one of them concerns
your files, run them again with a newer build.

- **Homozygous reference calls** (corrected in December 2026). Where nobody in a file carries a
  second allele at a site, the file may leave that allele unnamed: `0` in a `.bim`, an ALT of `.`
  in a VCF, BCF or `.pvar`. Scores left such sites out. Consumer files (23andMe, AncestryDNA) lost
  every homozygous reference call this way, about 70% of the autosomal calls of a typical array.
  Principal components from `gnomon project` and `gnomon all` leave out the same sites. **They are
  not corrected yet.**
- **Fixed-width `.pgen` files** (wrong from 11 October 2025, corrected in December 2026). Each
  person got the call of the person four places later in the file. Only storage mode `0x02` is
  concerned, which `plink2` writes for `--make-pgen format=2`. Files made with `--make-pgen` alone
  are not concerned. To check a file, run `head -c 3 FILE.pgen | xxd -p`: a concerned one prints
  `6c1b02`.

## Why gnomon?

Wiktionary gives this etymology:
>Borrowed from French gnomon, or directly from its etymon Latin gnōmōn, or directly from its etymon Ancient Greek γνώμων (gnṓmōn, “discerner, interpreter; carpenter’s square; gnomon of a sundial; (geometry) gnomon”), from γιγνώσκω (gignṓskō, “to be aware of; to perceive; to know”), ultimately from Proto-Indo-European *ǵneh₃- (“to know”); the word is thus related to know.

The word "gnomon" shares a root with the Ancient Greek γνώμη (gnṓmē), meaning means of knowing or judgement, gnôma, meaning "sign" or "symptom," the Finnish word "kone," meaning "machine," "kunją," meaning "omen," Sanskrit ज्ञा (jñā), meaning "to know," Jñāna (knowledge, in Indian philosophy), and the English word "know."
