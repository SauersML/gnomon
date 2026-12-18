# From genotypes to calibrated risk

A polygenic score is not a risk. How much it says, and what is average, differ with ancestry and sex.
`risk.py` learns that from a cohort whose outcomes are known and gives other people their risk:

| Step | Command | Result in the output folder |
| --- | --- | --- |
| Score | `gnomon score` | `train.sscore`, `new.sscore` |
| Ancestry, as principal components | `gnomon project` | `*.projection_scores.bin` |
| Sex | `gnomon sex` | `*.sex.tsv` |
| Join the three with the outcomes | in `risk.py` | `train.tsv`, `new.tsv`, and `*.left_out.tsv`: who is missing, and why |
| Learn the risk | `gnomon train` | `risk.model.json` |
| Predict | `gnomon infer` | `risk.predictions.tsv` |

After an interruption, give the same command again: it goes on with the first step that has no result.
The folder remembers its inputs and refuses others.

## Try it on made-up people

```
python3 make_example.py demo                                  # genotypes, a score, outcomes; needs numpy
gnomon fit demo/panel --components 2 --build 38               # the axes of ancestry
python3 risk.py --scores demo/score.tsv --pca-model demo/panel.hwe.json --num-pcs 2 --build 38 \
    --train demo/train --outcomes demo/train.outcomes.tsv --new demo/new --out results
python3 check.py results/risk.predictions.tsv demo/new.outcomes.tsv --by ancestry
```

On 8 cores of an AMD EPYC 7763, `risk.py` took 101 seconds for 4,500 people to learn from and 4,500 new
ones, and the two steps before it 6 seconds together (commit e96f4588). `check.py` then printed:

```
                      people  predicted  observed  off by
everybody               4500      17.5%     17.8%     0.5
fifth 1 by risk          900       5.2%      5.6%     0.4
fifth 2 by risk          900       9.4%     10.7%     1.3
fifth 3 by risk          900      13.1%     14.3%     1.1
fifth 4 by risk          900      19.9%     20.6%     0.5
fifth 5 by risk          900      39.7%     37.7%    -1.3
ancestry A              1439      20.0%     18.5%    -1.6
ancestry B              1490      22.2%     24.1%     1.8
ancestry C              1571      10.6%     11.1%     0.6
```

`off by` is the difference in standard errors. With right risks it is beyond 2 in one line of twenty.

## With your own data

Replace the files. Three things are different:

- **The axes of ancestry.** Skip `gnomon fit` and take a built-in model, such as
  `--pca-model hwe_1kg_hgdp_gsa_v3`, so that both groups are placed on the same published axes.
  [map/README.md](../../map/README.md) lists the models. Don't fit the axes on the training cohort
  itself: the people of a fit lie further out on its axes than others like them.
- **The score** may be a PGS Catalog ID: `--scores PGS000018`.
- **The variants.** Where the genotypes of the two groups lack different variants of the score, their scores
  cannot be compared. `risk.py` warns when the two lose different shares of the score's weight. Use the
  same chip or the same imputation for both.

The outcomes are a table with `sample_id`, as in the genotypes, and `phenotype` (0 or 1, or a
measured trait). For the risk between two ages it has `age_entry`, `age_exit`, `event_target` and
`event_competing` in its place, and `--about` gives the two ages of the new people.
`--covariates age,site` names further columns that the risk may depend on; both tables need them.
[calibrate/README.md](../../calibrate/README.md#tables) says what each column means.

`check.py` needs people who were in neither the training cohort nor the study that made the score.
