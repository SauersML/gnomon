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
- **[`terms/`](terms/)** – Infer each sample's sex from its X and Y genotypes. See [`terms/README.md`](terms/README.md) for how it decides.
- **[`examples/`](examples/)** – Reproduce published polygenic score analyses and validate calibration performance.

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
gnomon fit path/to/genotypes --components 10          # a PCA model
gnomon project path/to/genotypes                      # samples on that model
gnomon sex path/to/genotypes                          # each sample's sex
gnomon train training_data.tsv --num-pcs 6            # a calibration model
gnomon infer test_data.tsv --model model.json         # calibrated predictions
```

Every command that writes files takes `--out PREFIX`, which leaves the input directory
untouched and lets concurrent runs share inputs. [`cli/README.md`](cli/README.md) lists the
commands, [`cli/OUTPUTS.md`](cli/OUTPUTS.md) describes every file and column, and
[`cli/MIGRATION.md`](cli/MIGRATION.md) says what changed for existing scripts.

## Why gnomon?

Wiktionary gives this etymology:
>Borrowed from French gnomon, or directly from its etymon Latin gnōmōn, or directly from its etymon Ancient Greek γνώμων (gnṓmōn, “discerner, interpreter; carpenter’s square; gnomon of a sundial; (geometry) gnomon”), from γιγνώσκω (gignṓskō, “to be aware of; to perceive; to know”), ultimately from Proto-Indo-European *ǵneh₃- (“to know”); the word is thus related to know.

The word "gnomon" shares a root with the Ancient Greek γνώμη (gnṓmē), meaning means of knowing or judgement, gnôma, meaning "sign" or "symptom," the Finnish word "kone," meaning "machine," "kunją," meaning "omen," Sanskrit ज्ञा (jñā), meaning "to know," Jñāna (knowledge, in Indian philosophy), and the English word "know."
