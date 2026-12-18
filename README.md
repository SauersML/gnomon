# gnomon
<img width="282" height="154" alt="Gnomon Logo" src="https://github.com/user-attachments/assets/73185e7e-09eb-4bc9-a82c-62d7102f4341" />

---

## Overview

Gnomon is a Rust engine for computing and calibrating polygenic scores at biobank scale. It combines streaming genotype processing with penalized generalized additive models to produce calibrated risk predictions that account for population structure and sex-specific effects.

## Architecture

- **[`cli/`](cli/)** – Run polygenic score calculations, fit ancestry models, and train calibration models from the command line. See [`cli/README.md`](cli/README.md) for usage.
- **[`score/`](score/)** – Calculate raw polygenic scores for individuals from genotype data and published score files. See [`score/README.md`](score/README.md) for examples.
- **[`map/`](map/)** – Infer genetic ancestry by fitting and projecting samples onto principal components that capture population structure. See [`map/README.md`](map/README.md) for details.
- **[`calibrate/`](calibrate/)** – Calibration and survival workflows.
- **[`terms/`](terms/)** – Infer each sample's sex from its X and Y genotypes. See [`terms/README.md`](terms/README.md) for how it decides.
- **[`examples/risk/`](examples/risk/)** – From genotypes and a score to calibrated risks in one command, with made-up people to try it on.

## Installation

### Automatic Install (Recommended)
Installs the latest binary for your platform (macOS/Linux/Windows):
```bash
# macOS / Linux / Windows (Git Bash)
curl -fsSL https://raw.githubusercontent.com/SauersML/gnomon/main/install.sh | bash
```
It installs the newest release into `~/.local/bin` after checking its SHA-256, and changes
nothing if that check fails. Add `-s -- --release TAG` to pin a release, or `-s -- --help` to see
the other options.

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
cargo build --release --bin gnomon
```

Or to update an existing gnomon repo:
```
git pull --ff-only origin main
```
A fast-forward pull refuses rather than discards when you have local commits or
uncommitted edits. Resolve those yourself, so that no update throws away work
you have not pushed.

## Commands

```
gnomon score PGS003725 path/to/genotypes              # polygenic scores
gnomon adapt PGS003725 --sites chip.bim --panel 1000G --build 38 --out new   # a score for a chip's variants
gnomon fit path/to/genotypes --components 10          # a PCA model
gnomon project path/to/genotypes                      # samples on that model
gnomon sex path/to/genotypes                          # each sample's sex
gnomon train training_data.tsv --num-pcs 6            # a calibration model
gnomon infer test_data.tsv --model model.json         # calibrated predictions
```

Every command that writes files takes `--out PREFIX`, which leaves the input directory
untouched and lets concurrent runs share inputs. [`cli/README.md`](cli/README.md) lists the
commands, and [`cli/OUTPUTS.md`](cli/OUTPUTS.md) describes every file and column.

## Speed and memory

| Task | Genotypes (`.bed`) | gnomon | plink2 |
|---|---|--:|--:|
| One score | 500,000 people, 20,000 variants | 4.2–4.5 s, 0.4 GB | 10.7–19.4 s, 1.1 GB |
| 100 scores | the same | 17.4–17.7 s, 1.2 GB | 32–35 s, 2.2 GB |
| Four principal components | the same | 16.7–18.2 s, 2.8 GB | 141–181 s, 41 GB |
| Four principal components | 50,000 of these people | 12.2–14.6 s, 2.7 GB | 22–35 s, 4.3 GB |
| A score of 1,000,000 rows | one person, 10,000,000 variants | 0.8 s, 0.2 GB | 2.9–3.0 s, 0.8 GB |
| 5,000 scores, about 14 million weights | 3,000 people, 500,000 variants | 9.2–9.6 s, 1.0 GB | not measured |
| One score | one person, 42,500 variants | 0.12 s, 25 MB | 0.07 s, 20 MB |

plink2 is better on small files such as the last one. It also needs less memory for one or 100
scores of 50,000 people: 0.1 to 0.3 GB, where gnomon takes 0.2 to 0.4 GB.

How it was measured: 15 threads of an AMD EPYC 7763 that other programs were using too, gnomon and
plink2 v2.0.0-a.7.4 in turn on the same processors, the median of four runs (two for the 5,000
scores in one of the measurements). A range spans two such measurements, of commits `e302797f` and
`f3eb8ce5`; the last row and the memory for 50,000 people come from the second alone. plink2 ran
`--score` and `--pca approx allele-wts 4`. The genotypes are made up. `python3 benches/parity.py
--size huge` and `--size large` make them again, repeat this, and check the results.

## Why gnomon?

Wiktionary gives this etymology:
>Borrowed from French gnomon, or directly from its etymon Latin gnōmōn, or directly from its etymon Ancient Greek γνώμων (gnṓmōn, “discerner, interpreter; carpenter’s square; gnomon of a sundial; (geometry) gnomon”), from γιγνώσκω (gignṓskō, “to be aware of; to perceive; to know”), ultimately from Proto-Indo-European *ǵneh₃- (“to know”); the word is thus related to know.

The word "gnomon" shares a root with the Ancient Greek γνώμη (gnṓmē), meaning means of knowing or judgement, gnôma, meaning "sign" or "symptom," the Finnish word "kone," meaning "machine," "kunją," meaning "omen," Sanskrit ज्ञा (jñā), meaning "to know," Jñāna (knowledge, in Indian philosophy), and the English word "know."
