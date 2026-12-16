# What changed for scripts, December 2026

## Commands and options

| Before | Now |
| --- | --- |
| `gnomon terms --sex X` | `gnomon sex X` |
| `gnomon version` | `gnomon --version` |
| `fit --sites_window`, `--bp_window`, `--max_passes` | `--sites-window`, `--bp-window`, `--max-passes` |
| `train --model-family gam`, also the default, fitted a survival model to a table with survival columns | The default is `auto`, which does that. `gam` now fits a model of the phenotype |
| `train` accepted `--survival-*` options for any model | Refused unless the model is a survival model |
| `train` and `infer` wrote to fixed names | The same names, or `PREFIX.model.json` and `PREFIX.predictions.tsv` with `--out` |
| `all` had no `--inferred-sex` | It has |
| `score genome.txt` without `--out` wrote `genome.gnomon_cache/genotypes_<SCORES>.sscore`, and so did a VCF or BCF with `--panel` | `genome_<SCORES>.sscore`, beside the input |
| Hidden `--max-iterations`, `--convergence-tolerance`, `--reml-*` | Gone |
| Cargo targets `gnomon-score`, `gnomon-map`, `gnomon-terms`, `gnomon-calibrate` | Only `gnomon`. Releases still publish it under those names |

A wrong command line, an invalid value or no command at all exits with 2 instead of 1.
Status lines moved from standard output to standard error; standard output now has the path of the
main file.

## `sex.tsv`

| Before | Now |
| --- | --- |
| `Sex` was `male`, `female` or `indeterminate` | `male`, `female` or `unknown`. More samples are `unknown`: see [`terms/README.md`](../terms/README.md) |
| `Composite_Index` | Gone; `X_Copies` and `Y_Chromosome` say what the call rests on |
| `Build37`, `Build38` in `Build` | `GRCh37`, `GRCh38` |
| Column order | `IID Sex X_Copies Y_Chromosome X_AutoHet_Ratio Y_Density Auto_Valid ...`. Read columns by name |

## Python

`gnomon.terms(path, sex=True)` is `gnomon.sex(path, build=None, out=None)`.
`gnomon.infer_sex` returns `"unknown"` instead of `"indeterminate"` and takes `build`.
`gnomon.score` and `gnomon.project` take `out`, and return the path of the file they wrote
instead of the input path.

## `install.sh`

It installs the latest release that passed the full checks, not the newest build, and only if it
matches the SHA-256 that GitHub publishes. Otherwise it exits with 1 and changes nothing.
`--release TAG` pins a release, as `GNOMON_INSTALL_MAIN_SHA` still does. It no longer
replaces other copies of gnomon on `PATH`; it warns about them.
