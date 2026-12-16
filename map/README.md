## Overview
The `map` crate implements gnomon's Hardy–Weinberg–standardized PCA pipeline.
It powers the `gnomon fit` and `gnomon project` subcommands and also offers
library APIs for model fitting, serialization, and projection. The
implementation streams genotype data in fixed-width blocks so it can operate on
everything from small cohorts to biobank-scale datasets, forming the covariance
only where that is less work than multiplying by the genotypes.

## Why Hardy–Weinberg scaling?
Principal component analysis expects comparable per-locus variance. Genotype
counts drawn from a bi-allelic site follow the Hardy–Weinberg variance
`2p(1−p)` where `p` is the allele frequency. gnomon centers each locus and
divides by `√(2p(1−p))`, which keeps well-imputed common and rare variants on
the same footing without forcing mean imputation up front. This scaling also
means out-of-sample projections can reuse the same transformation without
recomputing cohort-specific statistics.

## CLI entry points
| Command | Purpose | Required input | Primary outputs |
| --- | --- | --- | --- |
| `gnomon fit --components <N> [--threads N] [--allow-unconverged] [--maf MAF] [--geno RATE] [--mind RATE] [--list PATH] [--all-chromosomes] [--keep PATH] [--ld] <GENOTYPE_PATH>` | Train a Hardy–Weinberg PCA model | Genotype source (PLINK trio or VCF/BCF files, local or remote) | `hwe.json`, `samples.tsv`, `hwe_summary.tsv`, `hwe_scores.bin` plus `hwe_scores.metadata.json` |
| `gnomon project <GENOTYPE_PATH>` | Project samples with an existing `hwe.json` located next to the genotype data | Matching genotype source aligned to the model's variant set | `projection_scores.bin` plus `projection_scores.metadata.json` |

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

* `--threads <N>` – Run the fit in a dedicated `N`-worker pool, to match a
  scheduler allocation or cap a shared machine; without it, Rayon uses the
  process's available parallelism (its CPU affinity and cgroup quota). The fit
  prints the active worker count before reading genotypes. The count changes
  speed, never the answer: every product in the fit runs on row leaves whose
  size depends only on the matrix shape, so the model and scores are the same
  bytes at any thread count. Free memory is the same: products take variants in
  chunks sized by the sample count alone, whatever tile width the memory budget
  affords, and the budgets that steer the solver (how deep its basis grows,
  whether it keeps factor images, whether it forms the covariance) follow the
  machine's memory limit rather than what is free at startup. When less is free
  than that plan assumes, the fit halves those budgets until they fit and says
  so on stderr.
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
  a silent drop. The subset is applied before anything else reads genotypes, so
  allele frequencies, the `--maf` screen, LD weights and the covariance are all
  computed from the retained samples alone — a within-ancestry PCA needs no
  pre-subset callset. Retained samples keep their dataset order, and
  `samples.tsv` plus the score rows list exactly those samples. Indexed PLINK
  hard calls keep their physical row indices, so statistics and narrow-block
  covariance read the retained 2-bit calls directly instead of decoding every
  full-cohort row into a temporary matrix first.
* `--markers <N>` – Cap the variants the fit reads, as an evenly spaced
  subsample of whatever `--list` left. Every stage scales linearly in the
  variant count while the leading axes are estimated well before the last
  marker is read: on the benchmark cohort, a quarter of the markers ran 2.5×
  faster and still recovered every structured component (between-population
  variance 0.977 against 0.994 on the full set). The stride is exact integer
  arithmetic, not a random draw, so the same request selects the same markers
  everywhere. A thinned model can only project onto the markers it kept. Needs
  an indexed source (PLINK/PGEN) — a streamed VCF has no index to stride over —
  and pairs with `--bp_window` rather than `--sites_window`, since thinned
  variants are no longer genomic neighbours.
* `--maf <MAF>` – Retain only variants whose observed minor allele frequency in
  the fitting cohort is at least `MAF`. The threshold must be between `0` and
  `0.5`; filtering runs after `--list` and `--keep` selection and before LD
  weighting or PCA. Indexed PLINK/PGEN inputs are screened once and then reopened
  through the retained physical-marker selection, so repeated PCA passes keep
  the packed hard-call path instead of recomputing MAF on every traversal. MAF
  is counted directly from the packed 2-bit hard calls, including only the
  physical rows selected by `--keep`; the fitting cohort, not the full callset,
  therefore defines the observed MAF without materializing decoded genotypes.
* `--geno <RATE>` – Retain only variants whose observed missing-call fraction
  in the fitting cohort is at most `RATE`, matching PLINK's threshold
  convention. The value must be between `0` and `1`; `0` requires complete
  calls and `1` disables the screen. `--geno` is fused with `--maf` in the same
  packed 2-bit scan, so combining realistic microarray call-rate and frequency
  QC does not add another genome traversal. Like MAF, call rate is computed
  after `--list`, `--markers`, and `--keep`, and the exact retained marker list
  defines subsequent LD windows and PCA passes.
* `--mind <RATE>` – Retain only samples whose missing-call fraction is at most
  `RATE`, between `0` and `1`. As in PLINK it is taken over the variants that
  `--list` and `--markers` leave and before `--geno` and `--maf`, which then see
  the retained samples only.
* `--allow-unconverged` – Emit the solver's best available model when it stops
  without converging: at its bounded pass budget, or sooner once its measured
  progress shows the requested boundary cannot resolve before that budget (see
  the eigensolver section below). This never labels the result converged:
  `hwe.json` and `hwe_summary.tsv` retain the measured residual, subspace
  change, boundary gap and `converged=false`. Use it when a requested boundary
  lies inside a nearly degenerate ancestry/noise cluster and a fixed component
  count is operationally required; without it, an unconverged fit is refused.
* `--ld` – Enable linkage disequilibrium flattening. When present, LD weights
  use a 500 kbp window unless `--sites_window <SITES>` (odd number of variants)
  or `--bp_window <BP>` (total genomic span in base pairs) is supplied. Without
  `--markers`, a PLINK or PGEN fit also keeps at most 100,000 evenly spaced
  markers. A streamed VCF/BCF cannot be thinned before it is read, so it keeps
  every variant it streams, or every `--list` variant it matches. Every window
  is clipped to its chromosome, and to the stretch of it over which positions
  rise: a PLINK file has the pseudoautosomal part of X after the rest. A marker that its
  neighbours already cover more than once takes the smallest weight, 1e-6. The
  resulting weights are stored inside `hwe.json` so projections can apply the
  same normalization.

### `gnomon project`
`gnomon project` projects new samples into the PCA space defined by a previously
fit model. Place the model files generated by `gnomon fit` (especially
`hwe.json`) alongside the genotype data being projected; the command validates
that the variant subsets match before producing scores. The CLI writes a
self-contained `projection_scores.bin` that stores the numeric score matrix plus
the projected row IDs (`IID`s) in the same artifact, along with a
`projection_scores.metadata.json` sidecar that records matrix shape and layout.
Alignment diagnostics can be requested through the library API when
finer-grained monitoring is needed.

## Fitting workflow
1. `--keep`, `--list` and `--markers` select samples and variants, then `--mind`
   removes samples and `--geno` and `--maf` remove variants. Everything after
   this step sees the remaining samples and variants only. Variants outside
   chromosomes 1 to 22 are left out before `--markers`, unless
   `--all-chromosomes` is given.
2. Each variant is centered on its mean and divided by √(2p(1−p)). A missing call
   does not count towards the mean and is 0 afterwards.
3. `--ld` multiplies each variant by its weight, estimated within its window.
4. The leading axes are found. With up to 64 people, and up to 4,096 where it is
   less work, the fit forms the covariance and decomposes it. Every other fit only
   multiplies by the genotypes (see the eigensolver section).
5. Components beyond the rank of the data are dropped, and the driver reports how
   many are left.

### Outputs written next to the genotype source
* **`hwe.json`** – Serialized `HwePcaModel` capturing the scaler, eigenvalues,
  sample/variant counts, component loadings, optional LD weights, and the
  chromosome, position and alleles of every fitted variant. It deliberately
  excludes cohort-sized sample coordinates; those are stored once, with row IDs,
  in `hwe_scores.bin` rather than duplicated as much larger decimal JSON matrices.
* **`samples.tsv`** – Tab-delimited manifest built from `.fam` content or the
  VCF/BCF sample list (`FID`, `IID`, `PAT`, `MAT`, `SEX`, `PHENOTYPE`), listing
  the samples the fit actually used — the whole cohort unless `--keep` narrowed
  it.
* **`hwe_summary.tsv`** – Key/value table with overall counts, per-component
  explained variance, and explained-variance ratios.
* **`hwe_scores.bin`** (+ **`hwe_scores.metadata.json`**) – The fitted samples'
  own PC scores, in the same self-contained matrix container `gnomon project`
  writes (column-major `f64`, `IID` row IDs embedded, `kind = "scores"`), so the
  same readers work on both. Row order matches `samples.tsv`.

  Emitting them here saves a second whole-genome pass, which is the actual
  argument: recovering the training samples' coordinates by re-running
  `gnomon project` over the same genotypes costs another full traversal to
  recompute numbers the fit already holds. On the benchmark cohort the two
  agree to six decimal places on the structured components (|corr| = 1.000000,
  scale 1.0000), so this is a saved pass rather than a different quantity —
  the spectral shrinkage discussed below arises from *missing* loci and
  out-of-sample projection, not from projecting a complete training cohort.

Every component is stated in one sign. An eigenvector's sign carries no
information and roundoff picks it, so two fits that agree on every eigenvalue and
every span can still hand back a component negated. The fit decides by the data
instead: each component's largest-magnitude loading is positive (the lowest
variant index wins a tie in magnitude), and the component's sample basis and
scores are negated with it. Models fitted before this convention may state some
components in the opposite sign, so comparing PCs across versions can show
one-time flips; `gnomon project` keeps whatever signs a stored model carries.

## What stays in memory

PLINK and PGEN hard calls are multiplied where they lie, at 2 bits a genotype. A
VCF or BCF is read once, and its genotypes are kept the same way: 2 bits each
while all of them are hard calls, 8 bytes from the first dosage on. If they do
not fit in 31% of the available memory, the fit says so and reads the file again
for every solver pass.

## The eigensolver, and why it is block-structured

The fit's expensive resource is **a traversal of the genotype data**, not
arithmetic. Everything in the solver follows from that.

`gnomon` never forms the sample covariance `C = XXᵀ/(n−1)` in the streaming
regime; it exposes only the product `Q ↦ CQ`, evaluated as `X(XᵀQ)` one variant
tile at a time. Crucially that product costs **one pass whether `Q` has one
column or fifty** — the pass is spent reading and standardizing genotypes, and
the extra columns ride along inside the same tile.

A vector-at-a-time Krylov method throws that away. It grows its search space by
one column per operator application, so a 64-dimensional Krylov space costs 64
whole-genome passes before restarts, spending the expensive resource to buy the
cheap one. `map/blocklanczos.rs` replaces it with an adaptive randomized block
Lanczos: every pass advances every requested component at once.

* **Oversampling.** The block is `k + min(32, max(8, k/2))` columns wide. The
  guard band beyond `k` is what makes `θ_{k+1}` observable, and extra columns
  are paid for *inside* a pass while extra depth costs a whole new one.
* **The projection is free.** The block recurrence's own coefficients assemble
  `T = KᵀCK` directly, so Rayleigh–Ritz is an eigendecomposition of a few
  hundred rows — no genotype access at all.
* **Convergence is measured, not assumed.** The Lanczos identity
  `CK = KT + Q_{j+1}B_jE_jᵀ` gives every Ritz pair's exact residual
  `‖Cu − θu‖ = ‖B_j·s_tail‖` from the trailing block, again with no extra pass.
  That is what makes an adaptive pass count possible instead of a fixed
  iteration count chosen for someone else's dataset.
* **The loadings cost no pass either.** Each pass computes `XᵀQ_j` on the way
  to `CQ_j`, and every Ritz vector is a combination of blocks already applied,
  so the variant cross-products `XᵀU = Σ_j (XᵀQ_j)·s_j` that the loadings,
  eigenvalues and scores are refined from are assembled from products the
  solver already holds. They are kept under the Krylov basis budget; a basis
  whose products would not fit falls back to one more traversal.
* **Subspaces, not vectors.** Near-degenerate components rotate freely within
  their eigenspace, so a per-vector test can report failure forever on a
  subspace that has in fact settled. A second criterion tracks the mean
  explained variance between successive top-`k` bases, which is invariant to
  that rotation. Both must pass.
* **A clustered `k/k+1` boundary is reported, not papered over.** When
  `θ_k ≈ θ_{k+1}` the requested truncation cuts through a near-degenerate
  eigenspace and "the first exactly `k` PCs" is not a well-conditioned object.
  The solver widens its guard band rather than spending more passes on a
  distinction the data does not support.
* **A boundary no pass can resolve is recognised before the ceiling.** Ask for
  more components than the data has structure and the boundary lands in the
  noise bulk, whose top eigenvalues sit a few parts in ten thousand apart. The
  axes above it reach roundoff within about eight passes; the boundary's own
  residual then falls by roughly a seventh a pass, the Chebyshev rate for a gap
  that narrow, and would need some eighty passes to reach the tolerance. Once
  the gap is below `cluster_gap`, the axes above the cluster are at the residual
  floor, and the boundary's measured rate — granted four times over — cannot
  reach the tolerance in the passes left, the solver stops and reports exactly
  what the ceiling would have: `converged=false`, the residual, subspace change
  and gap. Without `--allow-unconverged` the fit is refused with the same
  message, sooner. A cluster that is resolving shows it in its rate, so a fit
  that converges runs exactly as before.

### Axes past the structure

A cohort of five populations has four axes of structure. Ask for twenty, and the
other sixteen lie in a bulk of noise whose eigenvalues are almost equal, so the
gap at the boundary is a tenth of a percent and no number of passes tells those
axes apart. That is a property of the question. The fit is refused unless
`--allow-unconverged` is given, and the model and the summary then record
`converged=false`, the residual, the subspace change and the boundary gap. The
four axes above the bulk are exact to roundoff either way.

`scripts/bench_fit_solver.py` generates such cohorts, times a fit, checks that
the between-population variance sits on the axes it should (`verify`), and
compares scores with PLINK2's (`compare-plink`).

### The starting vector is not the all-ones vector

Every variant column is centered on its own observed allele frequency, with
missing calls landing on zero, so each standardized column sums to zero:
`Xᵀ1 = 0`, and therefore `C·1 = 0` **exactly**. The all-ones vector is precisely
the sample covariance's null direction, and a Krylov sequence seeded with it —
`1, C1, C²1, …` — is identically zero in exact arithmetic. Seeding with it
"works" only because rounding leaves a little noise for the first application to
amplify into a generic direction, which is a property of the floating-point
error rather than of the algorithm. The start block is drawn from a fixed
pseudo-random stream with the constant direction projected out, and the stream is
fixed so that a fit reproduces bit-for-bit across runs and machines.

### Memory follows the same logic

Genotypes with dosages are decoded into tiles of `n_samples × tile_width` f64s, two
at a time, so a tile width that is reasonable at a thousand samples would take
gigabytes at half a million. It is therefore derived from the sample count and the
machine's memory, and not from measured speed. The products do not depend on it.
The iterative solver never decodes 2-bit hard calls into such tiles.

## High-dimensionality projection
Because the biobank and the single individual are standardized on the same reference, the input feature scaling is consistent. However, projecting onto the fitted biobank principal components inherently subjects new data to spectral shrinkage, placing them in a compressed variance space relative to the training set. Attempting to reverse this requires estimating the genome's effective independent dimensionality, which is obscured by linkage disequilibrium. Consequently, gnomon avoids de-shrinkage or OADP/AP rotations, preferring a stable projection over the risk of inaccurate coordinate re-inflation and needless perturbation.

## Missing SNVs
If we project onto a unit vector made only from the SNVs we have, missing SNVs don’t contribute signal or variance; their loading mass is subtracted from the denominator and the axis is renormalized. The projection for each PC is then computed only from those overlapping SNVs, producing the same weighted sum we would obtain from mean-imputed, standardized genotypes before the final rescaling. We take the standardized genotype values at the overlapping loci, weight them by the corresponding loadings, and sum. Because loadings for missing loci were effectively dropped, we renormalize the axis using the amount of loading mass that remains—i.e., divide by the Euclidean norm of the retained loadings—so we're still projecting onto a unit-length axis defined solely by the SNVs we actually have. Drop missing SNVs, rebuild the axis from the overlap, rescale it to unit length.

## Alignment diagnostics
When projections encounter missing loci, gnomon keeps track of how much loading mass each sample retained on every component. That information can be exported via the library API by enabling `ProjectionOptions::return_alignment`, which produces `projection_alignment.bin` plus `projection_alignment.metadata.json`. Each value represents the squared-norm scaling factor applied to keep the projection axis at unit length. Values near `1` indicate a complete overlap with the training loci, while smaller values highlight PCs that lost signal because of missing variants. The CLI defaults to score output only, but the saved model always contains enough metadata to reconstruct alignment diagnostics when requested.

## Projection workflow
* `gnomon project` loads `hwe.json`, reconstructs any stored variant subset,
  aligns projection variants by stored allele-aware keys, and fails only when
  there is no overlap with the model variant set.
* Projections reuse the block streaming interface, so missing loci are handled
  via the renormalization described above and the resulting scores share the
  training scale.
* Where a file names one allele, `0` standing for the other in a `.bim` and `.` in a
  VCF, BCF or `.pvar`, everyone called has two copies of it, and the row counts for each
  model SNP with that allele that no other row names in full. In a VCF or BCF, a call
  there with a depth or genotype quality of 0 (DP, MIN_DP, GQ or RGQ) is missing.
* A haploid call, as of a man's X in a VCF, counts as the homozygous call a `.bed` has
  for it, in a fit too.
* A sample's scores depend on its own calls, the model, and which model variants
  the dataset has. They are the same bits whoever else is in the dataset.
* The CLI writes `projection_scores.bin` with a JSON sidecar describing matrix
  shape and layout. The score binary embeds the projected sample IDs so the row
  labels travel with the matrix. Callers that enable alignment diagnostics
  through the library API also receive `projection_alignment.bin` with matching
  metadata.

## Progress and validation
The driver reports progress for allele statistics, optional LD weighting, Gram
matrix construction, and loading computation.  Stored models include
eigenvalues, explained-variance ratios, sample counts, variant counts (after
filtering), optional LD weights, and any variant key list.  Reloading verifies
that saved metadata are internally consistent and that projection datasets
match the recorded variant subset before computation begins, preventing
mismatched cohorts from being processed.

## Correctability diagnostic

`gnomon-map correctability DESIGN_JSON` evaluates a specified ancestry axis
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

The corresponding Lean proof graph can be checked on MSI without rebuilding
the full `Calibrator` library:

```bash
sbatch scripts/msi-pc-proof-fast.sbatch
```

Pass a leaf target such as `Calibrator.PCCorrectability.Phase` while iterating.
The job deliberately preserves Lake's incremental state; using `lake -R` here
forces a project-wide replay and defeats the fast path.

`Threshold`, `Geometry`, `Design`, and `Nonidentifiability` separate scalar
definitions, sharp design criteria, and the two proof families; `Overlap`,
`Phase`, and `Frequency` are independent sibling leaves. Target the file being
edited and reserve the umbrella target for final integration, avoiding
recompilation of unrelated layers.
