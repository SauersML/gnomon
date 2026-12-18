# Output files

Text tables are tab-separated with one header line, `NA` for a missing value, and one row
per sample in input order. `PREFIX` is `--out`, or the default location of the command.

## `score`

`PREFIX.sscore`. Lines that start with `#` come first; the last of them is the header.

| Column | Meaning |
| --- | --- |
| `#IID` | Individual ID |
| `<SCORE>_AVG` | Sum of weight times effect-allele count, divided by the number of the score's variants the person has a call for; 0 when there is none |
| `<SCORE>_MISSING_PCT` | Percentage of the score's matched variants without a call; 100 when none matched. What the genotypes lack of the score is not in it, but in `PREFIX.matched.tsv` |

`--emit-components` replaces the two with `<SCORE>_SUM` and `<SCORE>_MISSING_CT`, and adds
one `#SCORE_VARIANT_COUNT <SCORE> <COUNT>` line per score, so that scores of separate regions
can be added up. A score limited to a region has a `#REGION <SCORE> <INTERVAL>` line. Above the
lines of each kind stands one with their column names: `#SCORE_VARIANT_COUNT SCORE COUNT` or
`#REGION SCORE INTERVAL`.

With `--leave-out-joint-rows`, a score that lost rows for an interaction, a haplotype or a
diplotype has a line `#LEFT_OUT <SCORE> <ROWS> <SHARE_OF_ABSOLUTE_WEIGHT>`, below one with
these column names.

A score that `gnomon adapt` changed has a line `#MOVES <SCORE> <TABLE_SHA256>` in the same way, with the
version of the table that it was changed by.

`--blocks` adds the same two columns per block, named `<SCORE>_b<ID>_...`, and
`PREFIX.blocks.tsv` with `#BLOCK_ID`, `CHROM`, `START`, `END` (0-based, half-open) and `NAME`.

`PREFIX.matched.tsv` says how much of each score is in the results, which is the same for everybody.
Keep it with them.

| Column | Meaning |
| --- | --- |
| `#score` | The score |
| `rows_matched`, `rows_unmatched` | How many of its rows count, and how many are lost |
| `unmatched_weight_share` | The lost rows' share of the sum of all its absolute weights |
| `rows_turned` | Matched rows that were on the other strand |
| `rows_same_variant` | Matched rows that name a variant which another row names too. The weights add up |
| `rows_no_variant_at_position`, `rows_in_reference_block`, `rows_no_allele_pair`, `rows_several_alleles`, `rows_strand_unknown`, `rows_no_other_allele` | The lost rows by reason, as `--unmatched-report` names it |
| `rows_unplaced` | Lost rows without a position, an effect allele or a weight in the score file |
| `rows_joint` | Lost rows whose weight is for several variants together (`--leave-out-joint-rows`) |
| `weight_lost_by_adapt` | For a score that `gnomon adapt` made, the share of the original score's weight that was lost then, which is in no other column; `NA` for others |

The eight columns of reasons add up to `rows_unmatched`. A score limited to a region has only its rows inside it here.

`--unmatched-report FILE` has one row per weight that joined no variant: `#score`,
`variant_id`, `effect_allele`, `other_allele`, `reason` and `alleles_seen` (`.` for none).

## `adapt`

`PREFIX.scores/<SCORE>.txt` is each score for the listed variants alone, as a PGS Catalog file. `gnomon score`
takes the directory as its score files. Its line `#weight_lost=` gives the share of the original score's total
absolute weight that is not in it. The other files are written with `--panel`.

`PREFIX.moves.tsv` has one row per missing variant and neighbor, below a line `#genome_build=`.

| Column | Meaning |
| --- | --- |
| `missing_id`, `missing_allele`, `missing_other_allele` | The missing variant, with the allele that is counted first |
| `neighbor_id`, `neighbor_allele`, `neighbor_other_allele` | A listed variant near it |
| `weight` | How many copies of `missing_allele` one copy of `neighbor_allele` stands for |

`PREFIX.missing.tsv` has one row per missing variant, and per variant left out because its strand is unknown.

| Column | Meaning |
| --- | --- |
| `missing_id`, `missing_allele`, `missing_other_allele` | As in the table of neighbors |
| `status` | `moved`, `not_predicted` when its neighbors do not help, `not_in_panel`, or `strand_unknown` when neither its alleles nor the score's other rows say which strand it is on |
| `neighbors` | How many variants its weight moved to |
| `constant` | The copies that remain for a person with none of the neighbors' counted alleles, on average over the panel |
| `correlation_<GROUP>` | Correlation of the predicted with the true copies within populations, in people who were not used for the fit; `NA` where the group hardly has the variant |

`PREFIX.adapted.tsv` has one row per score and ancestry group of the panel. The scores it compares are
those of people who were not used to fit what predicts them.

| Column | Meaning |
| --- | --- |
| `score`, `ancestry`, `people` | The score, the group and how many people of the panel are in it |
| `weight_missing` | Share of the score's total absolute weight whose variants are not listed, or whose strand is unknown |
| `weight_lost` | The part of it that does not move |
| `correlation_before`, `correlation_after` | Correlation with the score of all variants within populations, without the missing variants and with their weight moved |
| `shift_before`, `shift_after` | How far the group's mean moves against the other groups', in standard deviations of the score of all variants |

## `sex`

`PREFIX.sex.tsv`.

| Column | Meaning |
| --- | --- |
| `IID` | Individual ID |
| `Sex` | `male`, `female`, or `unknown` when the genotypes cannot tell |
| `X_Copies` | `1` or `2` X chromosomes, or `NA` when the X does not tell |
| `Y_Chromosome` | `present`, `absent`, or `NA` when the Y does not tell |
| `X_AutoHet_Ratio` | Heterozygosity on X over heterozygosity on the autosomes |
| `Y_Density` | Call rate on Y over call rate on the autosomes |
| `Auto_Valid`, `Auto_Het` | Autosomal calls read, and how many were heterozygous |
| `X_NonPAR_Valid`, `X_NonPAR_Het` | The same on X outside the pseudoautosomal regions |
| `Y_NonPAR_Valid`, `Y_PAR_Valid` | Y calls outside and inside the pseudoautosomal regions |
| `Build` | `GRCh37` or `GRCh38`, or `NA` when nothing tells which. Then only variants that both place alike count |

## `project`

`PREFIX.projection_scores.bin` holds a header of 32 bytes, the samples × components matrix as
little-endian `f64` in column-major order, and the sample IDs.
`PREFIX.projection_scores.metadata.json` gives the byte offset and meaning of every part, and
is written last, so its presence means that the matrix is complete.

`PREFIX.projection_scores.quality.tsv` says how well each person is placed.

| Column | Meaning |
| --- | --- |
| `IID` | Individual ID |
| `variants_used` | Variants of the model at which the person has a call |
| `model_variants` | Variants of the model |
| `noise_factor` | How many times larger a coordinate's standard error is than with a call at every variant, for the coordinate where that is most; `inf` for too few calls to place the person, whose coordinates are NaN |

`--output-manifest FILE` writes a JSON object with the paths of the three files: `scores`,
`scores_metadata` and `quality`.

## `fit`

| File | Content |
| --- | --- |
| `PREFIX.hwe.json` | The model |
| `PREFIX.hwe.projection-model` | The model in the form that `project` maps; made again when it is missing |
| `PREFIX.hwe_scores.bin`, `PREFIX.hwe_scores.metadata.json` | The fitted samples' coordinates, in the format of `project` |
| `PREFIX.samples.tsv` | The samples used: `FID`, `IID` and `SEX`, which is 1 for male, 2 for female and 0 where the input does not say |
| `PREFIX.hwe_summary.tsv` | `metric` and `value`: counts, variance explained, how far from zero new people land compared with the fitted ones (`new_person_scale`), how many components are determined one by one, and how the solver ended |

## `train` and `infer`

`PREFIX.model.json` is the complete model. The columns of `PREFIX.predictions.tsv` depend on it.

| Model | Columns |
| --- | --- |
| Binary phenotype | `sample_id`, `probit_index`, `standard_error_probit_index`, `prediction`, `probability_lower_95`, `probability_upper_95` |
| Continuous phenotype | `sample_id`, `prediction`, `standard_error_mean`, `mean_lower_95`, `mean_upper_95`, `standard_deviation` |
| Survival | `sample_id`, `age_entry`, `age_exit`, `absolute_risk`, `net_risk` |

`prediction` is the probability or the mean of the phenotype, and `standard_deviation` how far
people with the same predictors spread around that mean. `absolute_risk` is the risk
of the target event between the two ages for a person free of both events at `age_entry`, when the
competing event may come first; it is the one to compare with how often the event happens. It is
`NA` when the model has no fit of the competing event, and in a single row where a cumulative
hazard falls between the two ages or the risk cannot be computed to 1e-6. `net_risk` is the same
risk if the competing event could not occur. Both are `NA` when the two ages leave the ages the
model was trained on. `infer` warns in each case.

## `model-keys` and `correctability`

`model-keys` prints `model`, `genome_build`, `n_variants` and `variant_keys`.
[`map/README.md`](../map/README.md#correctability-diagnostic) describes `correctability`.
