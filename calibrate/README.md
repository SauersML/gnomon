# Calibration adapter crate

`gnomon/calibrate` is the domain adapter layer for Gnomon's calibration and
survival workflows. It owns schema/data policy, PGS/PC/sex feature semantics,
artifact mapping, and stable `gnomon::calibrate::*` entrypoints.

Training writes `model.json`, an atomic, versioned bundle containing the model
configuration and gam's saved model: the fitted predictor, the feature schema
and ranges, and, for a marginal-slope model, the score's law given the context and the latent law the
fit anchored on; a survival bundle also holds the competing event's saved model. Phenotype and
sample weights are never prediction features. A bundle loads only in a gnomon with the
same bundle version and the same gam model version; any other is refused by name and
has to be trained again.

Core numerical engine modules (basis construction, PIRLS/REML, the
marginal-slope kernels, persistence, prediction, and shared math types) live in
the separate solver engine repository and are imported by this crate. Every model
trains through gam's formula route (`fit_formula_to_payload`), the path gam's CLI
and gamfit use, so the saved model is the one those tools save for the same fit.

## Statistical model

The crate dispatches three model families from `estimate.rs`. They share one
context skeleton over sex, the principal components and the covariates the user names:

```
c(x) = β₀ + γ_sex·sex + f(PC₁, …, PC_k) + g₁(covariate₁) + …
```

`--covariates age,site` (`ModelConfig::covariates`) adds columns of the training
table. The column decides the term: gam's default smooth `s(x)` for numbers, a
linear effect for a 0/1 column, one effect per label for text. Numbers that are only
codes, such as a site from 1 to 5, need a letter in front to be labels. A covariate's
name may hold only letters, digits, `_` and `.`, and starts with a letter or `_`. Training prints
how each covariate enters, and refuses a column that mixes numbers and text. The same terms enter
the slope of a marginal-slope model, so the score's effect may depend on them too.

A prediction needs every covariate of its model, and its risk holds for the values given there. For a
yes/no phenotype read from records, how long a person was observed is such a covariate: with `age` at the
start and `years` of planned follow-up, the prediction at `years` = 10 is the risk of the event within
ten years, deaths before it counted as no event. Give everybody the same `years` to compare people.
Take the years planned, not those until the event or a death, which would give the answer away. Where
people leave observation early for other reasons, use the survival model.

`f` is one joint Duchon smooth over the leading `k` principal components
(`s(PC1, …, PCk, bs=duchon, centers=m)`), never a smooth per component, and
`γ_sex` is a penalized linear term. The kernel is gam's scale-free structural
default: no length scale, an affine null space (`k + 1` columns) and spectral
power `s = (k − 1)/2`, the kernel `r³` in every dimension, which meets both of
gam's conditions on a pure Duchon kernel, `2s < k` and `2(p + s) > k + 2` (`p = 2`),
at every `k`. The formula text is assembled in [`construction.rs`](construction.rs);
the Gaussian model's terms are gam's own term builder applied to that text.

`PcSmoothConfig::for_pcs(k)` derives the joint smooth's center counts from
`k`: `⌈3k/2⌉` in the context and `⌈5k/4⌉` in the slope (9 and 8 at `k = 6`,
24 and 20 at `k = 16`), never fewer than `k + 2`, since gam needs more centers
than the null space has columns. A continuous phenotype's mean and spread get
`5k + 10` centers, at most 45 and at most one per six people (20 at `k = 2`, 40 at
`k = 6` from 240 people on), where that is more: `PcSmoothConfig::for_model`. The smooth works for any `k`; the examples use
6 PCs. A configuration with too few centers is refused before any fit.
`--pgs-centers` (at least four) sizes the score smooth of the Gaussian model;
the marginal-slope models do not smooth the score as a covariate, because the
score is their latent coordinate.

### Binary path — Bernoulli marginal-slope

For `phenotype ∈ {0,1}` (every value exactly 0 or 1), recorded as
`LinkFunction::Probit`: the base link is probit, and a configuration naming another
binary link is refused. With `z` the score, the model is

```
P(Y=1 | x, z) = Φ(η(x, z)),   η(x, z) = α(x) + b(x)·z + b(x)·δ_h(z) + δ_w(α(x) + b(x)·z)
```

where `z` is the score [in the units of its law](#the-score-in-the-units-of-its-law), `q(x)` the marginal
index over the context formula, `b(x)` the slope over `1 + f(PC₁, …, PC_k)`, the score's spread and the
covariates (its own smooths), `δ_h` the score-warp and `δ_w` the link-deviation
cubic blocks (`linkwiggle()` on the slope and marginal formulas), and `α(x)` is
defined by the anchoring equation on the declared law `{(u_k, w_k)}` of the
score:

```
Σ_k w_k Φ(η(x, u_k)) = Φ(q(x))
```

`ModelConfig::latent_law` (CLI `--latent-law`) declares the law of the score:

- `empirical` (the default): the weighted empirical law of the training rows'
  scores in the units below, from the same rows, weights and eligibility the outcome
  model is fitted on. gam compresses it to at most 65 equal-mass nodes and standardizes
  it to mean 0 and sd 1.
- `standard-normal`: an explicit declaration that the score is already standard
  normal given the context, the case in which the anchor has the closed form
  `α = q·√(1 + b²)`. The score then enters as given.

The saved model persists the law, and prediction replays it.

#### The score in the units of its law

A polygenic score's mean and spread move with ancestry, so a point of it does not say the same of everybody.
Under the empirical law a marginal-slope model, binary or survival, therefore reads

```
z = (score − m(x)) / s(x)
```

`m(x)` and `s(x)` are the mean and the standard deviation of the score given the context: a Gaussian location-scale
model of the score over the terms of `c(x)`, fitted first and saved with the model
([`score_law.rs`](score_law.rs)). `q(x)` is then the risk at `x` averaged over the scores found there.

Whether a score's effect is the same for each of its points or for each standard deviation within an ancestry
is not known beforehand: it depends on why the spread moves. So the slope has the spread as a penalized linear term,
`b(x) = β₀ + β₁·(s(x)/s̄ − 1) + f(PC₁, …, PC_k) + …`. With `β₁ = 0` it is the same for each standard deviation, with
`β₁ = β₀` for each point, and the data choose. The law of `z` is pooled: a shape that changes with the context, beyond
mean and spread, is not followed.

The intervals take `m(x)` and `s(x)` as known.

### Identity path — Gaussian location-scale (GAMLSS)

For a continuous `phenotype`, a distributional regression in which the
conditional mean and the conditional log scale are smoothed jointly:

```
y | x  ~  N( μ(x), σ(x)² )
μ(x)      = f_score^μ(score) + c^μ(x)
log σ(x)  = f_score^σ(score) + c^σ(x)
```

`f_score` is a Duchon smooth of the score (gam's default kernel, `--pgs-centers`
centers) and `c` the context skeleton above;
both channels share the same terms. The mean is a sum of these terms: a trait whose
mean levels off or jumps in the score, sex and the components together is
followed only as far as such a sum can. In the tables of
[`sims/continuous_fits.py`](../sims/continuous_fits.py) (500 to 8,000 people, noise
0.5) the prediction for the worst tenth of new people is off by 0.25 to 0.48 where
the true mean levels off at both ends and by 0.62 to 0.67 where it jumps; where the
mean is a sum of the model's terms, by at most 0.08.
In the log scale gam gives the smooth of a covariate fewer centers than in the mean,
because the scale is seen only in noisy squared residuals.
gam standardizes the response for the fit; the saved model records that scale,
so prediction reproduces it.

### Survival path — Survival marginal-slope

The outcome is `Surv(age_entry, age_exit, event_target)` on the context above,
the slope formula is that of the binary path, and the score is the latent coordinate.
The base link is probit.

gam's I-spline time basis carries the baseline at gam's default degree and knot
count unless `SurvivalModelConfig.baseline_knots` / `baseline_degree` (CLI
`--survival-baseline-knots` / `--survival-baseline-degree`) name them; the
`--survival-time-wiggle-*` options likewise fall back to gam's `timewiggle()`
defaults. The baseline
target is gam's default. gam chooses the time anchor: marginal-slope centres the time basis at the median exit age, because an
earliest-entry anchor on delayed-entry ages inflates the unpenalized time column
until every smoothing seed is refused (gam #751). gam persists the anchor, knots and
offsets. Under the empirical law gam anchors the index on a rigid baseline:
there are no score-warp or link-deviation blocks, and a baseline time wiggle is
refused before fitting. `--survival-time-wiggle*` therefore requires
`--latent-law standard-normal`.

#### Net and absolute risk

Training fits the target event and, when any row with positive weight has
`event_competing = 1`, the competing event. Each is its own cause-specific model on
the same rows, formulas and latent law, with the other event as censoring: under
independent censoring and truncation the likelihood factors by cause, so the two
fits are the joint fit. Write `ΔH_k(u)` for cause `k`'s cumulative hazard since
entry. For a person event-free at `age_entry`, a prediction gives

- `absolute_risk = ∫ exp(−ΔH_target(u) − ΔH_competing(u)) dH_target(u)` over the
  window: the probability of having the target event by `age_exit` when the
  competing event may come first. This is the one to compare with observed
  incidence.
- `net_risk = 1 − exp(−ΔH_target(age_exit))`: what the risk would be if the competing
  event could not occur. It is never below the absolute risk.

Both are risks over the window, and there is none from birth. A person followed from age `a`
tells the fit only `S(age_exit) / S(a)`, so two populations that differ only before the first
`age_entry` give the same training table and have different risks from birth. Where people
were followed from birth, a window with `age_entry` 0 asks for that risk.

The integral uses cumulative hazards only. Each row halves the cells of its own age
window until its risk settles to 1e-6, so a person's risk does not depend on who is
predicted beside them.

`absolute_risk` is `NA`, never the net risk, when the model has no fit of the
competing event: no training row had one, or gam refused that fit (the target event's
model stays, and the bundle keeps gam's reason). `train` and `infer` both say which.
The two fits run in parallel. Training waits for both, and fitting the competing
event can take much longer than fitting the target event. For net risk alone,
code `event_competing` as 0 in every row.
`absolute_risk` is also `NA` in a single row where a cumulative hazard
falls over the age window or the integral does not settle; prediction warns with the
count and the first such row.

Every risk of a row is `NA` when its age window leaves the ages of training, from the
lowest `age_entry` to the highest `age_exit` of the rows with positive weight. Nobody was
followed there, so the model would only continue its trend, which can be close or far off.
Prediction warns with the count and the ages.

## Penalties and smoothing selection

Each Duchon smooth carries gam's default operator penalty, respecting its
linear nullspace, so intercepts and linear components remain unpenalized by
construction. The score-warp and link-deviation blocks use gam's cubic
triple-operator default (multiple operator orders, double penalty, monotonicity
epsilon).

Smoothing parameters (`λ`) are learned rather than fixed. The solver engine
implements a nested optimization à la Wood (2011): inner PIRLS for fixed `λ`,
outer optimization on marginal likelihood — **REML** for Gaussian fits, **LAML**
for non-Gaussian (binary, survival). Both objectives include stabilization
priors and null-space accounting. This is **empirical Bayes**: hyperparameters
are estimated from the data via marginal likelihood, then coefficients are
inferred conditional on those point estimates. gnomon passes no outer bounds of
its own: the outer loop runs under gam's defaults (60 iterations at 1e-5 for the
Gaussian location-scale fit, gam's own certificates on the marginal-slope formula
route), and the inner solver runs to gam's own certificates. No smooth carries a
length scale, so no spatial length-scale search runs, and calibrate sets no
iteration cap or tolerance anywhere.

## Uncertainty

A binary or continuous prediction comes with a standard error from the fit's penalized
Hessian, at the chosen smoothing parameters. It says how well the coefficients are known.
It does not cover smoothing bias: penalized splines flatten peaks and round corners, so an
interval can sit in the wrong place at extreme scores or in an ancestry with few training
rows (Ruppert, Wand and Carroll, *Semiparametric Regression*, 6.6 to 6.9). Survival
predictions have no standard error.

A binary prediction is gam's posterior mean of the risk, `E[Φ(η(β))]` over
`β ~ Normal(β̂, H⁻¹)` with the anchor re-solved at every posterior node, the same point
`gam predict` and `gamfit` report. The probit index beside it is `η(β̂)`, with its
posterior SD. A continuous prediction's interval is that of the mean `μ(x)`; one person's
value varies around it by `standard_deviation`, the fitted `σ(x)`.

## What lives where

Adapter/domain files in `gnomon/calibrate`:
- [`table.rs`](table.rs): reads and checks the training and prediction tables.
- [`construction.rs`](construction.rs): column names and the formula text for
  the context and slope formulas.
- [`estimate.rs`](estimate.rs): `train_model` fits the model a table's outcomes
  ask for (Gaussian location-scale, Bernoulli marginal-slope or survival
  marginal-slope) and records the predictor-only schema.
- [`model.rs`](model.rs): `ModelConfig`, `LatentLaw`, `TrainedModel` and prediction.
- [`output.rs`](output.rs): the prediction tables.

Engine-owned modules live in the separate `gam` workspace (`gam-models`:
`bms`, `survival::marginal_slope`, `gamlss`, `fit_orchestration`, `inference`;
`gam-terms`: Duchon bases and formula parsing; `gam-predict`: predictors).

## Training flow at a glance

1. **Read the table** – `table::load_training_table` reads the columns with gam's
   loader, orders them as `score | sex | PC1..PCk | covariates | outcomes |
   weights` and refuses what would be misread.
2. **Write the formulas** – `construction.rs` writes the context and slope
   formulas over those columns.
3. **Fit** – `fit_formula_to_payload` resolves the formula and `FitConfig`
   (family, slope formula, `z_column = score`, the declared `latent_measure`,
   the outer-loop bounds) and fits the family. The engine alternates PIRLS
   (inner) and optimization over `log λ` (outer), maximizing REML (Gaussian) or
   LAML (binary/survival).
4. **Persist** – gam assembles the `FittedModelPayload` (frozen bases, lambdas,
   coefficients, declared latent law, survival time metadata); gnomon records
   the predictor-only schema and wraps it in `TrainedModel` with the
   `ModelConfig`.

## Prediction path

`table::load_prediction_table` reads the model's own predictors, in their saved
order and with their saved labels, and gam's predictor evaluates the saved model:

- **Identity** — evaluates `μ(x)` and `log σ(x)` from the mean and noise
  term collections and reports `μ` and `σ`.
- **Binary** — evaluates `q(x)` and `b(x)`, solves the anchor on the saved
  latent law, applies the stored deviation blocks, and averages `Φ(·)` over
  the coefficient posterior.
- **Survival** — evaluates each cause's plug-in cumulative hazard at ages from
  each row's entry to its exit on one coefficient vector, and reports the net and
  absolute risks above.

## Tables

TSV, CSV or Parquet, by extension, with columns by exact name in any order. A missing,
non-finite or non-numeric cell in a column that is read is refused by name.

| Column | Training | Prediction |
|---|---|---|
| `score` | the polygenic score | the same |
| `sex` | 0 or 1; any other coding (PLINK's 1/2) is refused | the same |
| `PC1`…`PCk` | the `--num-pcs` leading components | the same |
| covariates | those `--covariates` names | the same, with labels seen in training |
| `phenotype` | 0/1, or a continuous trait of three or more values; PLINK's 1/2 and -9 are refused | not read |
| `age_entry`, `age_exit` | survival: the ages a person was followed between | survival: the window of the risk |
| `event_target`, `event_competing` | survival: 0/1, at most one of them 1 | not read |
| `weights` | optional, not negative | not read |
| `sample_id` | not read | required, copied as written |

Training needs at least 20 rows. It names the columns it did not use. Prediction warns of
numbers outside their column's training range, where the model only continues its trend.
