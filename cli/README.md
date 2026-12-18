# The gnomon command line

```
gnomon <command> [options]
```

| Command | What it does | Writes |
| --- | --- | --- |
| `score SCORES GENOTYPES` | Polygenic scores | `PREFIX.sscore` |
| `adapt SCORES --sites FILE --panel GENOTYPES --out PREFIX` | Scores for genotypes that lack some of their variants | `PREFIX.scores/` and three tables |
| `project GENOTYPES` | Coordinates on a fitted or built-in PCA model | `PREFIX.projection_scores.bin` |
| `sex GENOTYPES` | Each sample's sex, from its X and Y genotypes | `PREFIX.sex.tsv` |
| `all SCORES GENOTYPES` | `score`, `project` and `sex` on one input | all of the above |
| `fit GENOTYPES --components N` | A PCA model | `PREFIX.hwe.json` and its tables |
| `train TABLE --num-pcs N` | A calibration model | `PREFIX.model.json` |
| `infer TABLE --model JSON` | Calibrated predictions | `PREFIX.predictions.tsv` |
| `model-keys MODEL` | The variants of a built-in PCA model | JSON on standard output |
| `correctability DESIGN_JSON` | How far PCs can correct a study design | JSON on standard output |

`gnomon <command> --help` lists every option, and [`OUTPUTS.md`](OUTPUTS.md) describes
every file and column. More on each step:
[score](../score/README.md), [fit and project](../map/README.md),
[sex](../terms/README.md), [train and infer](../calibrate/README.md).

## Rules every command follows

- **`--out PREFIX`** names the outputs `PREFIX.<name>`, creates missing directories and
  leaves the input's directory alone. Without it, outputs go beside the genotypes, or to
  the working directory for remote genotypes and for `train` and `infer`.
- **`--build 37|38`** names the genome build. Without it, a VCF header's contig lengths or the
  positions tell it, where they can.
- **Consumer DNA text files** (23andMe, AncestryDNA) end in `.txt` or `.csv`, or in `.txt.gz` or
  `.csv.gz`. A `.zip` is read too when it holds one such file. They are converted to a PLINK
  fileset, which `score`, `project`, `sex` and `all` share and keep in `<GENOTYPES>.gnomon_cache`,
  or in `gnomon_score_cache` beside `PREFIX`.
- **Standard output** carries results only: the path of the command's main file (one line for
  each phase of `all`), or the JSON of `model-keys` and `correctability`. Progress and errors go to
  standard error.
- **`--absent-is-reference`**, for `project` and `all`, says that everyone has the reference allele
  at the model's variants that the genotypes lack. A file that lists only variant sites is not
  projected without it.
- **`--set-failed-calls-missing`**, for `score`, `project`, `sex` and `all`, leaves the calls of VCF,
  BCF and `.pvar` records missing [that failed a filter](../score/README.md#records-that-failed-a-filter).
  Without it they count, and the run says how many there were.
- **Exit status** is 0 for success, 1 when the run failed, and 2 when the command line is
  wrong. A failed `all` still finishes the other phases, and names those that failed.
- **`gnomon --version`** prints the version and the release the binary came from.

## Training options

`train` fits a survival model when the table has survival columns, and otherwise a model of
`phenotype`; `--model-family gam|survival` decides it yourself. The columns of the tables are
listed in [calibrate/README.md](../calibrate/README.md#tables). The PCs enter as one joint
smooth whose size follows `--num-pcs`. `--latent-law` says which law of the score a
marginal-slope model is anchored on: `empirical`, the law of the training scores, or
`standard-normal`, a declaration that the score is standard normal given the PCs. In a survival
model the mean and spread of the empirical law follow sex, the PCs and the covariates where the
scores do.
`--survival-time-wiggle` needs `--latent-law standard-normal`.
