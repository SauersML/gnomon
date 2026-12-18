# Principal components

`gnomon fit` finds the principal components of a panel of genotypes, and `gnomon project`
places new people on them. Both are also there as library calls.

Each variant is centered on its mean and divided by `√(2p(1−p))`, its standard deviation
under Hardy–Weinberg proportions at the allele frequency `p`, so that rare and common
variants count alike. A new person is standardized with the panel's `p`.

## CLI entry points
| Command | Purpose | Required input | Primary outputs |
| --- | --- | --- | --- |
| `gnomon fit --components <N> [--threads N] [--allow-unconverged] [--maf MAF] [--geno RATE] [--mind RATE] [--list PATH] [--all-chromosomes] [--keep PATH] [--ld] [--out PREFIX] <GENOTYPE_PATH>` | Train a Hardy–Weinberg PCA model | Genotype source (PLINK trio or VCF/BCF files, local or remote) | `hwe.json`, `samples.tsv`, `hwe_summary.tsv`, `hwe_scores.bin` plus `hwe_scores.metadata.json` |
| `gnomon project [--model NAME\|PATH] [--absent-is-reference] [--set-failed-calls-missing] [--out PREFIX] <GENOTYPE_PATH>` | Place samples on the axes of a fitted model | Genotypes on the model's genome build | `projection_scores.bin` plus `projection_scores.metadata.json`, `projection_scores.quality.tsv` |

Both commands print sample and variant counts, resolved source paths, and
stage-aware progress while running.

### `gnomon fit`
`gnomon fit` estimates the PCA loadings, explained variance, and per-locus
scalers and saves them as `hwe.json`. Use it when you want a reusable PCA basis
for later projections.

Required arguments:

* `GENOTYPE_PATH` – Path or URI pointing to the genotype data. Remote objects
  and per-chromosome directories are supported, as long as the loader can infer
  the associated `.bim`/`.fam` metadata or VCF headers.
* `--components <N>` – Number of principal components to retain in the model.

Optional arguments:

* `--threads <N>` – Use `N` threads, to match a scheduler's allocation or leave room on a
  shared machine. Without it the fit uses the processors it may run on. The number
  changes the speed and never the answer: the model and the scores are the same bytes on
  any number of threads.
* `--list <PATH>` – Restrict fitting to a variant subset. The file (local or
  remote) should contain two whitespace-separated columns—chromosome and
  1-based position—with an optional header. Any variants that cannot be found
  are reported before the command exits.
* `--all-chromosomes` – Fit on the variants on X, Y, MT and unplaced contigs as
  well. Without it a fit uses chromosomes 1 to 22 only, also where `--list` names
  others, and says how many variants it left out. On X and Y people differ by sex,
  and on MT by maternal line, and those differences would take up components.
  Projection has no such rule: it uses the variants its model holds. Three of the
  published models were fitted with variants on X, and a new fit on their sites leaves
  those out: 22,699 of 583,240 in `hwe_1kg_hgdp_gsa_v2`, 21,522 of 570,709 in
  `hwe_1kg_hgdp_gsa_v3` and 47,346 of 1,461,734 in `hwe_1kg_hgdp_gda_v1`.
  `hwe_1kg_hgdp_intersection` has none.
* `--keep <PATH>` – Restrict fitting to a sample subset. The file holds one
  individual ID (`IID`) per line, the same format `gnomon score --keep` takes;
  blank lines are ignored and an ID that is not in the dataset is an error, not
  a silent drop. Allele frequencies, the screens, LD weights and components all come
  from these samples alone, so a PCA within one ancestry needs no file of its own.
  They keep the order they have in the dataset.
* `--markers <N>` – Fit at most `N` of the variants that `--list` left, evenly spaced, and
  the same ones for the same request everywhere. A fit takes time in proportion to its
  variants. The model can only project onto the ones it kept. This needs a `.bed` or `.pgen`,
  as a VCF does not say how many variants it has, and goes with `--bp-window` rather than
  `--sites-window`, since the variants left are no longer neighbours.
* `--maf <MAF>` – Retain only variants whose minor allele frequency in the samples fitted is
  at least `MAF`, between `0` and `0.5`.
* `--geno <RATE>` – Retain only variants of which at most the fraction `RATE` of the calls is
  missing in the samples fitted. `0` requires complete calls and `1` disables the screen.
* `--mind <RATE>` – Retain only samples whose missing-call fraction is at most
  `RATE`. The screens run in PLINK's order: `--list` and `--markers`, `--keep`,
  `--mind`, `--geno`, `--maf`. Their thresholds are inclusive.
* `--out <PREFIX>` – Write `PREFIX.hwe.json` and the other artifacts there
  instead of beside the genotypes, so that several fits can share one input.
* `--allow-unconverged` – Write the model even when a component is not computed
  at the pass limit (see [Axes past the structure](#axes-past-the-structure)).
  `hwe.json` and `hwe_summary.tsv` then record `converged=false` and the residual.
  Without it such a fit is refused.
* `--ld` – Enable linkage disequilibrium flattening. When present, LD weights
  use a 500 kbp window unless `--sites-window <SITES>` (odd number of variants)
  or `--bp-window <BP>` (total genomic span in base pairs) is supplied. Every
  window is clipped to its chromosome, and to the stretch of it over which
  positions rise: a PLINK file has the pseudoautosomal part of X after the rest.
  The r² of two markers is the one they have in the matrix the fit decomposes,
  where a missing call is at the mean. A marker that is independent of its
  neighbours has weight 1, and none has more; one that they cover without it takes
  the smallest weight, 1e-6. The resulting weights are stored inside `hwe.json` so
  projections can apply the same normalization. Windows too large for the memory of
  the machine, as those of a whole genome with every variant are, are refused with
  their size.

### `gnomon project`
Places new samples on the axes of a fitted model: the `hwe.json` beside the
genotypes, a model file given by `--model PATH.json`, or a built-in model given by
`--model NAME`, which is downloaded once and checked against its SHA-256.

It writes `projection_scores.bin`, a column-major `f64` matrix with the row IDs
(`IID`) in the same file, `projection_scores.metadata.json` with its shape and
layout, and `projection_scores.quality.tsv` with how many model variants each
sample has a call for and how much noisier that makes it. See
[Projection](#projection).

## Fitting workflow
1. `--keep`, `--list` and `--markers` select samples and variants, then `--mind`
   removes samples and `--geno` and `--maf` remove variants. Everything after
   this step sees the remaining samples and variants only. Variants outside
   chromosomes 1 to 22 are left out before `--markers`, unless
   `--all-chromosomes` is given.
2. Each variant is centered on its mean and divided by √(2p(1−p)). A missing call
   does not count towards the mean and is 0 afterwards.
3. `--ld` multiplies each variant by its weight, estimated within its window.
4. The leading axes are found (see [The eigensolver](#the-eigensolver)).
5. Components beyond the rank of the data are dropped, and the driver reports how
   many are left.

### Outputs written next to the genotype source
* **`hwe.json`** – Serialized `HwePcaModel` capturing the scaler, eigenvalues,
  sample/variant counts, component loadings, optional LD weights, and the
  chromosome, position and alleles of every fitted variant. It deliberately
  excludes cohort-sized sample coordinates; those are stored once, with row IDs,
  in `hwe_scores.bin` rather than duplicated as much larger decimal JSON matrices.
* **`samples.tsv`** – Tab-delimited list (`FID`, `IID`, `SEX`) of the samples the
  fit actually used — the whole cohort unless `--keep` or `--mind` narrowed it. The
  sex is 1 for male, 2 for female and 0 where the input does not say.
* **`hwe_summary.tsv`** – Key/value table with overall counts, per-component
  explained variance, explained-variance ratios, and `new_person_scale`: about how far
  from zero new people land on an axis, compared with the fitted ones. An axis that does
  not stand out of the noise has none.
* **`hwe_scores.bin`** (+ **`hwe_scores.metadata.json`**) – The fitted samples'
  own PC scores, in the same self-contained matrix container `gnomon project`
  writes (column-major `f64`, `IID` row IDs embedded, `kind = "scores"`), so the
  same readers work on both. Row order matches `samples.tsv`.

The sign of a component means nothing, and rounding would pick it. The fit gives the person
farthest from zero on each component a positive coordinate, so that two fits of the same data
agree in sign, from any format. Of people equally far, to a millionth, the first decides.

## The eigensolver

A pass over the genotypes is what a fit pays for, and a pass multiplies the covariance
`C = XXᵀ/(n−1)` by fifty vectors as readily as by one. So the search space grows by a whole
block of vectors a pass: a randomized block Lanczos method with full reorthogonalization,
its block `k + min(32, max(8, k/2))` wide for `k` components.

* **The residual of every component is known after each pass**, without another one, and
  decides when to stop: at 1e-6 of the component's variance, or 1e-9 where the covariance is
  formed. Where the passes left cannot bring the next component there, even at four times the
  rate measured, the fit ends once all are within 1%.
* **The loadings cost no pass.** `C·Q` is computed as `X(XᵀQ)`, and the loadings are a
  combination of the `XᵀQ` of all passes. If these do not fit in memory beside the basis,
  the fit makes one more pass.
* **A small cohort has its covariance formed**, in one pass, where that is less work: up to 64
  people for every column of the block, which is 1,920 people for twenty components. The
  solver and its tests are the same.

The derivation is at the top of `map/blocklanczos.rs`.

**Memory.** Hard calls of PLINK files are multiplied where they lie, at 2 bits each. A `.pgen`
with dosages among the chosen variants is read again in every pass. A VCF or
BCF is read once and kept the same way, at 2 bits a genotype while all of them are hard
calls, and at 8 bytes from the first dosage on. If that takes more than 31% of the available
memory, the fit says so and reads the file again in every pass. How large the solver's basis
may grow, and whether the covariance is formed, follows from the memory of the machine and
not from what is free, so that a fit gives the same bytes on a busy machine. Where less is
free than that needs, the fit halves it and says so.

### Axes past the structure

A cohort of five populations has four axes of structure. Ask for twenty, and the
other sixteen lie in a bulk of noise whose eigenvalues are almost equal. All twenty
are given, and the fit says how many of them are determined one by one: those that
are at 1e-6 and explain at least 0.1% more variance than the next. The first axis
that does not ends the count. It and those behind it are a basis of a space they
share: each explains the variance reported for it, and a small change of the data
may mix them differently. The console says where that starts, `hwe_summary.tsv` has
the count as `determined_components`, and `hwe.json` as `determined`.

The four axes do not depend on how many are asked for. In a large cohort they are at
roundoff after a few passes, while those in the bulk would take many times as many to reach
1e-6, which is why the solver settles for 1% there. An axis that is further off than that at
the pass limit (`--max-passes`) is not computed, and the fit is refused unless
`--allow-unconverged` is given.

In a small cohort the eigenvalues of the noise lie further apart, so axes of noise
can be determined too. The count says that the data fix an axis, not that it is
ancestry.

`benches/parity.py` fits made-up cohorts and holds their axes to PLINK2's, and those of
small ones, with `--ld` and `--markers` too, to exact ones worked out from the definition.

## Projection
**Coordinates.** With `V` the loadings of the variants a sample has calls for and
`y` its standardized calls, its coordinates are the least-squares solution
`(VᵀV)⁻¹ Vᵀy`. A missing variant leaves both factors, so it makes a coordinate
noisier without pulling it towards zero. `noise_factor` in the quality table says how
many times larger a coordinate's standard error is than with every model variant, for
the coordinate where that is most. A sample whose calls do not determine every coordinate gets
`NaN` in all of them and a factor of `inf`.

A sample's coordinates depend on its own calls, on the model and on how the file
writes alleles. They have the same bits whoever else is in the file, on any number
of threads, and from a `.bed` as from a VCF with the same calls.

**How far off a person is.** Two things move a new person, and they are different.

* *Missing calls* add noise and no pull. With a share `f` of the calls missing at random, a
  coordinate moves by `√(f/(1−f))` times the spread among people of one population, if no two
  sites are linked: 0.23 of it at 5 %, 0.5 at 20 % and 1.22 at 60 %. Linkage widens that
  spread and not the move, so with linked sites the move is a smaller part of it.
  `noise_factor` takes every site as evidence of its own, so it is the cautious number.
* *Shrinkage* pulls every new person towards zero, by the same factor on an axis whatever
  calls they have. An axis is drawn through the fitted people, their own noise included, and a
  new person does not share that noise. Axes far above the noise hardly shrink. The fit says
  the factor it expects on each axis in `hwe_summary.tsv`: a `new_person_scale_PC4` of 0.73
  means that on PC4 new people lie at about 73 % of the distance of those the map was made
  from. It follows from the variance of the axis and from the mean and the spread of the
  variances of noise. On real people it is right for the strong axes and only rough for the
  weak ones, as the last table here shows.

gnomon does not correct the shrinkage. So compare new people with other projected people, and
not with the scores of the fit, on any axis where the factor is not close to 1. More people in the fit
bring it closer to 1.

`python3 benches/projection_accuracy.py` measures both on made-up people. Its tables here are from commit
5e9da3f4 and seed 1: 2,400 people of twelve populations fitted at 20,000 variants, and 1,200 other
people of the same populations projected from a `.bed`.

What missing calls do to the same 1,200 people. *Moved by* is how far, in spreads among people of one
population, and the column after it is `√(f/(1−f))`. *Slope* is 1 where nothing pulls them.

| calls missing | moved by | if no sites were linked | slope | `noise_factor` | own population nearest |
|---:|---:|---:|---:|---:|---:|
| 5 % | 0.10 | 0.23 | 1.000 | 1.03 | 100.0 % |
| 20 % | 0.22 | 0.50 | 0.999 | 1.12 | 99.9 % |
| 60 % | 0.54 | 1.22 | 1.003 | 1.60 | 100.0 % |

What shrinkage does to them with all of their calls. PC1 to PC3 part four groups that are far apart, and
PC4 to PC11 the close populations within each. *Scale of new people* is the factor itself, measured
between where the fitted and the new people of each population are on average, and the last column is
what the fit expected.

| people fitted | axes | variance of each | scale of new people | `new_person_scale` |
|---:|---|---:|---:|---:|
| 600 | PC1 to PC3 | 3.91 % | 0.96 | 0.96 |
| 600 | PC4 to PC11 | 0.28 % | 0.39 | 0.40 |
| 2,400 | PC1 to PC3 | 3.79 % | 0.99 | 0.99 |
| 2,400 | PC4 to PC11 | 0.16 % | 0.73 | 0.73 |

`python3 benches/projection_people.py` asks the same of real people: 2,492 of the 1000 Genomes Project,
from 26 populations, at the sites of an Affymetrix 6.0 array. Each population is split at random. A map
is made from one half, or from 600 people of it, and the other half is projected. Then the halves change
places. These are the 30 axes, of 80, that have an expected factor and whose own was measured to .015 (commit 5e9da3f4,
seed 1).

| people fitted | axes | `new_person_scale` | scale of new people minus that |
|---:|---|---:|---:|
| 600 | PC1 to PC3 | 0.87 to 0.99 | 0.00 to +0.02 |
| 600 | 8 weaker ones | 0.29 to 0.51 | −0.16 to +0.13 |
| 1,246 | PC1 to PC3 | 0.93 to 0.99 | 0.00 to +0.01 |
| 1,246 | 10 weaker ones | 0.38 to 0.66 | −0.17 to +0.08 |

So where the factor is far from 1, it says that new people are pulled in, and only roughly how far. That is
why gnomon does not divide by it. Calls that go missing in stretches are not measured here.

**Matching.** A record is a model variant when it has the same chromosome (under
any of its usual names), position and two alleles, in either order and on either
strand. Some records need the rest of the file to be read correctly:

* An A/T or C/G SNP looks the same on both strands. It is read on the strand that
  99% of the other SNPs show, and left out if they do not agree.
* `T/TA` and `TA/T` are different variants, an insertion and a deletion. They are
  told apart by the allele order that 99% of the other records follow.
* A `.bim` row with allele `0`, or a VCF record with ALT `.` or `<NON_REF>`, says
  that everyone called there has two copies of the allele it names. A gVCF's block
  says the same of every SNP up to its END. Which allele the reference is there, the
  other records show, and only if the model lists it on the same side at every one of
  them. Otherwise the file is refused. A variant that the model lists the other way
  round and that lies in a block does not show, so if all of those do, the file is
  accepted and they are read backwards. A call in a block with a depth or genotype
  quality of 0 (DP, MIN_DP, GQ or RGQ) is missing.
* Joint calling can write `0/0` for someone the file has no reads for. In any record of a
  VCF or BCF, a call of the reference alone with a depth (DP) of 0 is missing, in a fit
  too, unless the person has a DS or GP there. A GP of zeros alone, which files made from
  Oxford's have for a person without data, makes any call without a DS missing by itself.
  The run says how many calls that were, and of how many people.
* Without a `DS`, a `GP` counts as the copies its probabilities expect, by their shares of
  their sum. The run says how many calls have a sum below 0.9 or, by more than rounding,
  above 1. A single value above 1 stops the run, since VCF 4.2 and older define `GP` as
  phred-scaled. If the header itself calls `GP` phred-scaled, it is not read: a person
  counts by their `DS` or `GT`, and the run says so.
* A haploid call, as of a man's X in a VCF, counts as the homozygous call a `.bed` has
  for it, in a fit too.
* Someone with a third allele counts as having it in place of the reference, whether
  the file gives the site's alleles in one record or in one each, in a fit too.
* Of two records of one variant the first counts, for everyone. In a VCF or BCF, one in
  which nobody has a call gives way to the other, and so does one, in a `.pgen` too, whose
  calls `--set-failed-calls-missing` leaves out. A model fitted on a file that lists a
  variant twice holds it twice, and its rows take the records of that variant in turn.

**What is refused.** Genotypes on another genome build than the model, by the
contig lengths, the positions, `--build`, or alleles that do not fit. Also genotypes whose
positions fit no build, or not the one that `--build` or their header tells. And files
that list only variant sites: they leave out exactly the variants at which everyone
in them has the reference allele, so the rest would misplace everyone, by an amount
that depends on who is in the file. If every other model variant was genotyped and
found to be reference, `--absent-is-reference` says so, for a model that lists the
reference on the same side at every variant. The variants in the file have to agree
on that, but nothing shows it for the absent ones. Otherwise call genotypes at the
model's positions, which `gnomon model-keys` lists.

**The model file.** The first use of a model writes `<model>.projection-model`
beside it, with the variants sorted by position and everything projection needs in
the form it is used in. Later runs map it instead of parsing the JSON. It is built
again whenever the JSON is another one.

## Correctability diagnostic

`gnomon correctability DESIGN_JSON` evaluates a specified ancestry axis
against each available marker class. The input uses LD-adjusted effective
marker counts, not raw SNP counts:

```json
{
  "sample_size": 400000,
  "subgroup_size": 1000,
  "fitted_pcs": 40,
  "marker_classes": [
    {"name": "common", "effective_independent_markers": 100000, "differentiation": 0.0001, "theoretical_pc_rank": 12},
    {"name": "rare", "effective_independent_markers": 1000000, "differentiation": 0.001, "theoretical_pc_rank": 3}
  ],
  "application": {
    "susceptibility": 0.00001,
    "expected_pgs_variants": 10000,
    "effect_sd": 0.1,
    "directional_amplification": 2.0,
    "count_inflation": 0.0,
    "confounder": 0.5,
    "critical_signal": 3.85
  }
}
```

For each class the report gives the rank-one spike `4 F m_eff`, with `F` on
the Hudson `F_ST` scale, the BBP edge `sqrt(n / M_eff)`, and the
Johnstone–Paul sample-PC overlap proxy above the edge. Sample-PC overlap is
reported independently of whether that PC is among the requested covariates;
the removed-axis and residual-axis fractions record what the requested PC set
actually corrects. The report also gives the minimum sufficient PC count (or
that no PC count suffices),
residual susceptibility `H'`, predicted standardized bias, and the critical
confounder magnitude. It also reports the differentiation-matched
frequency weights and total information `sum M_c F_c^2`. The cross-class
quantity is labeled an information index rather than a combined BBP overlap:
the single-spike theorem does not identify an overlap curve for heterogeneous
marker classes. These are model-based
design quantities: linkage, uncertainty in `F_c`, or violation of the rank-one
spike model must be reflected in the effective marker counts or external error
bounds rather than hidden by the calculator.
