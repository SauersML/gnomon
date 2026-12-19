# Polygenic scores

```
gnomon score PGS003725 cohort                    # a score of the PGS Catalog
gnomon score my_score.txt cohort                 # a score file of your own, or a directory of them
gnomon score PGS003725 cohort --keep keep.txt    # only the people in keep.txt, one ID (IID) a line
gnomon score PGS003725 'gs://BUCKET/plink/*'     # all genotypes there, read without a copy
```

`cohort` is a prefix: its `.bed` fileset is scored, or its `.pgen` fileset when there is no `.bed`.
Name one of the files, such as `cohort.pgen --build 38`, to choose yourself. A folder, here or in a
bucket with the folders in it, is one cohort: each chromosome is read from the file that has it. Where
one lies there twice, its VCF or BCF files go first, then its `.bed` and then its `.pgen` filesets, and the
run says which it read. All files that it reads must list the same people, in any order from one kind of
files to the next; one that has no chromosome to give is named and left out. Beside filesets a VCF without people, such
as a list of sites, does not count. Every command reads the same of a folder.
For a bucket whose readers pay, set `GOOGLE_PROJECT` to the project that is billed.

The front page says how to [install gnomon](../README.md#installation), and
[`examples/risk/`](../examples/risk/) goes on from a score to a risk.

## Genome builds

A score named by its PGS ID is downloaded for GRCh38. Without `--panel`, a VCF or BCF is
scored at the positions it has, and so is a PLINK fileset, so its build has to be the
score's. gnomon finds it from the genotypes themselves and refuses two builds that differ, and
genotypes whose build nothing shows. `--build` states it there, or where a header is wrong.
With `--panel PANEL.vcf`, a file of one person on GRCh37 is moved to GRCh38 first.

## Choosing where outputs go

By default the results land beside the genotypes as `<genotypes>_<score stem>.sscore`
(`cohort_my_score.sscore` for the second command above), or in the working directory for
`gs://` and `https://` inputs. For PGS IDs the stem is their number and a short code made from the
argument, as in `cohort_pgs1_` and eight characters. gnomon refuses to overwrite an existing `.sscore`. Beside it,
under the same name, goes `.matched.tsv` (see [Matched score rows](#matched-score-rows)).

`--out PREFIX` writes the results to `PREFIX.sscore` instead. Everything else the run
keeps goes into `gnomon_score_cache/` under PREFIX's directory: downloaded PGS Catalog
files and converted genotypes.
```
gnomon score PGS003725 cohort --out results/cohort_pgs003725
```

Nothing is written beside the genotypes or the score files, so the inputs may sit in a
read-only or shared directory. Concurrent runs on the same inputs are safe when their
prefixes differ. DTC and `--panel` inputs are converted to PLINK into a
`<stem>.<key>.gnomon_cache/` directory under `gnomon_score_cache/`.

Without `--out`, the conversion cache stays in `<stem>.gnomon_cache/` beside the input.
Each conversion is written to a private temporary directory and
renamed into place as `g-<key>/` once complete. The key covers the source file's size
and modification time and the `--build`, `--inferred-sex`, `--set-failed-calls-missing`,
`--panel` and `--reference` in use, so a run never reads a partial conversion or one made
from something else. Once a newer conversion under the same parameters is published, the
older one is removed.

Results are written to a temporary file in their destination directory
and renamed into place once complete, so another process never reads a partial
`.sscore`.

## Score files

A score file is a PGS Catalog file as published, or a tab-separated table headed
`variant_id`, `effect_allele`, `other_allele` and one column per score, whose ids are
`chr:pos`. It may be gzipped, and its rows may come in any order. A directory scores
every file in it.

A row that names no variant is left out, and the run says how many were, why, and on
which lines: it has no position on chromosomes 1-22, X, Y or MT, or an allele is missing
or N. A weight that is not a finite number stops the run.

So does a PGS Catalog file with rows that weigh several variants together (`is_interaction`,
`is_haplotype`, `is_diplotype`) or count only under a condition (a text in
`inclusion_criteria`), since a score without them is another score. The message names every
such file. `--leave-out-joint-rows` scores the others, and the `.sscore` header then has a
line for each such score, `#LEFT_OUT SCORE ROWS SHARE_OF_ABSOLUTE_WEIGHT`.

Of `d` copies of the effect allele, a dominant row (`is_dominant`) counts `min(d, 1)` and a
recessive one (`is_recessive`) `max(d - 1, 0)`, dosages too, as `plink2 --score` does with
`dominant` and `recessive` on chromosomes 1 to 22. plink2 refuses both on X, Y and MT, so the
rule there is gnomon's own: where a person has one allele, every row counts it alike. A
man's allele on X is two copies, and one on Y or MT is one.

A PGS Catalog file says which genome build its positions are on, and so does any score file
with a line `#genome_build=GRCh38` or `#genome_build=GRCh37` at its top. The genotypes have to
be on the same one. What tells theirs is, in this order:

1. `--build`, or the conversion of a consumer file or of a `--panel` input (always to GRCh38
   without `--build`).
2. The contig lengths in the header of a VCF or BCF.
3. A position past the end of its chromosome in one of the two builds.
4. The alleles at the positions where both have a SNP. On one build nearly all are the same, and
   on two at most half are. About twenty SNPs decide.

The run stops when these are at odds with each other or with the score file, `--build`
included, and when none of them tells the build. A score file that states no build is scored,
and gets a warning when its alleles leave the matter open. A score named by its PGS ID is
downloaded for GRCh38. For a file of one person on GRCh37, `--panel PANEL.vcf` moves the calls
there.

## Sites with one allele

A file whose people all carry one allele at a site may leave the other unnamed: `0` in a
`.bim`, an ALT of `.` in a VCF, BCF or `.pvar`, and in a gVCF an ALT of `<NON_REF>` or
`<*>` alone. Such a site is scored like any other when
the allele it holds is one of the score row's two. A person's copies of it are known, and
they have none of the other. Alleles are taken as written, so an A/T or C/G site counts as
it would with both alleles named. When the score's other allele goes on from the one the
file holds, as C>CA does from C, the site does not say whether anyone carries it, and the
row does not match. Where another row at the position names both alleles, as a second probe
of an array does, a person's call there goes first, and the row with one allele fills in
where that call is missing. In a VCF record that names no other allele, a call with a copy
of an allele that is not named is missing.

Joint calling can write `0/0` for someone the file has no reads for. Such a call is missing:
one of the reference allele alone with a depth (DP) of 0, in any record of a VCF or BCF, and
in one that names no other allele also with a MIN_DP, GQ or RGQ of 0. A person with a dosage
of their own there (DS or GP), as imputation gives, keeps their call. Beside a GP of
zeros alone, and no DS, any call is missing, as in plink2: files made from Oxford's have
it for a person without data. The run says how many calls are missing for this, of how
many people, and where. plink2 counts those without reads as reference.

A gVCF writes a stretch without variants as one record, a block, with the reference's base
at the first position alone. `--reference GENOME.fa`, the genome the file was called on,
gives the others, and the score rows inside blocks are scored like the rest. Without it they
are not, since the file does not say which of their alleles the reference is: the run says
how many there are, and `--unmatched-report` names them.

## Rows on the other strand

Some score files name the alleles of some variants on the other strand than the genotypes. A row
of single bases that fits a site only when both its alleles are complemented is turned, and counts
as it would on the genotypes' strand.

An A/T or C/G row fits on both strands, so its alleles do not say which it is on. The score's other
rows do: with up to a quarter of them on the other strand, it is taken as written, and from three
quarters on it is turned. In between nothing tells, and it is left out.

A row that names no other allele follows its score too, even if it fits on one strand alone. Genotypes need
not name an allele that nobody has: where the row's G is not among the alleles of a site with a C, it
can be that C on the other strand, or the G of a C>G variant that nobody here carries. In a score that is as
written it is not turned. Where the score's other rows show no strand, or both, it counts only if it fits as
written and is left out otherwise.
The same holds for a row that lists candidates for its other allele, such as `A/C`, if the REF is among them on
the strand on which the row does not fit. There its effect allele can be an ALT that nobody here carries.
The exception is a PGS Catalog file whose missing other alleles the Catalog looked up at Ensembl
(`hm_inferOtherAllele`, where `hm_source` is `ENSEMBL`). It finds the alleles known at the place beside the effect
allele as written, on the strand of the genotypes:

- A row for which it found none has an effect allele that is not known there as written, so that row is turned by
  itself where it fits on the other strand alone.
- Of a row for which it found some, only the effect allele is turned. That allele is known at the place as written
  too, and genotypes may be without it. So the row is turned only in a score that is on the other strand or has
  rows on both, and does not show the strand itself.

PGS000041 is such a score. About half of its rows are as written and about half on the other strand. For most of the
latter the Catalog found no other allele. For the rest it found one, because the effect allele as written is known
there as a rare one.

The run says how many variants were turned, and how many were left out for this with their share of the score's weight, and `.matched.tsv` says
it for each score. The share is that among the rows the genotypes hold, so a score with a share close to
one of the limits can count its A/T and C/G rows with one cohort and not with another.

Versions of gnomon before 18 December 2026 left out every row that is on the other strand, and took A/T and
C/G rows as written. So a score made by one of them can differ from a new one. Do not put both into one
analysis: score everybody again with one version.

## Records that failed a filter

The FILTER column of a VCF, BCF or `.pvar` says `PASS`, or which of the caller's filters
a record failed. Calls that failed one count like any others: reference panels and
imputed cohorts often use the column for something else than wrong calls. The run says
how many of the scored sites failed a filter, and which. `--set-failed-calls-missing`
leaves their calls missing, dosages too, also with `--panel`. Use it for a single genome
from a sequencing lab, where a failed record is a call the lab does not stand behind.
`gnomon project`, `gnomon sex` and all three phases of `gnomon all` treat them alike.

## Reference panels

`--panel PANEL.vcf` places each SNV call of a DTC file or a single-sample VCF or BCF on
the panel's alleles at its site before scoring. A call that fits none of them, or fits
only once complemented, is left missing, so an A/C call at a site the panel knows as A>G
is never scored as A/G. Indels and sites the panel lacks pass through as called. The
conversion reads a reference genome: `--reference PATH`, or a download without it.
`--inferred-sex` states the person's sex, for a DTC file also without a panel; otherwise it is
inferred from the file. Where the file does not tell it, the run says so, and calls on X and
Y count as they are written, even those that one sex cannot have. A PLINK fileset is scored
with the alleles it has. gnomon refuses these options where they would do nothing.

Two header lines of an input VCF or BCF change this. `##pgsStrandFlipPrior=<p>` gives the
probability that a site is reported on the other strand. From 0.01, a call that fits only
once complemented is complemented; above 0, an A/T or C/G homozygote is kept, complemented
or left missing by the panel's allele frequency. `##pgsAbsentGenotypes=HomRef` says the
input is a complete call set, so the panel sites it does not mention are homozygous
reference. Such a file, and a gVCF, cannot be moved to GRCh38 and placed on a panel in one
run: the two builds have different bases at some of the sites it leaves out. The run stops
and asks for `--build GRCh37`, with a panel and score files on GRCh37.

## Per-block partial scores

`--blocks` adds, beside each score, the same weighted sum restricted to each block
of a genomic partition: the genetic feature interface a phenotype-supervised
calibrator needs.

```
gnomon score PGS003725 cohort --blocks chrom
gnomon score PGS003725 cohort --blocks ld_blocks.bed
```

`chrom` gives one block per chromosome, with PLINK's number as its id (`b0001`-`b0022`,
X = `b0023`, Y = `b0024`, MT = `b0026`). The pseudoautosomal part of X, which PLINK files call
`25`, `XY`, `PAR1` or `PAR2`, counts as X everywhere, so `b0025` is always empty.
A BED file gives one block per row in file order
(`chrom start end [name]`, 0-based and half-open, so a variant on a boundary belongs
to exactly one block; rows on one chromosome must not overlap). Block `b0000` holds
the variants outside every block, so for every person and score the block partials
sum to the unsplit score. The columns are `<SCORE>_b<ID>_AVG` and
`<SCORE>_b<ID>_MISSING_PCT` (`_SUM` and `_MISSING_CT` under `--emit-components`); a
block holding no variant of a score reports `0.0` and `100.0`. The sidecar
`<output>.blocks.tsv` maps each block id to its interval.

Each weight counts in its score's column and in its block's, with the same exact
arithmetic. The cost is `people x scores x (blocks + 2)` accumulator cells; more than 500 blocks
needs `--blocks-max <n>` to proceed. Without `--blocks` nothing changes.

## Matched score rows

`_MISSING_PCT` is about one person: the share of the variants found for the score at which they
have no call. It is 100 when none was found. What the genotypes lack of a score is the same for
everyone in them, and `_MISSING_PCT` does not show it. The run says it at its end:

```
> Score 'S1': 812 of its 1000 rows count. Lost: 188 rows with 12.3% of its absolute weight.
>   160 rows (10.9%): the genotypes have no variant at the position
>   20 rows (1.1%): the genotypes have other alleles at the position
>   8 rows (0.3%): the score file gives no position, allele or weight that can be read
>   31 rows on the other strand: turned, and counted
>   2 rows naming a variant that another row names: the weights add up, which is wrong if a row is a repeat
```

A lost row adds nothing to anybody's score. The percentages are shares of the sum of all the score's absolute
weights. People who are scored on different parts of a score cannot be compared, so compare only those
whose genotypes lose the same rows. The line is a warning when a score loses more than half of its rows or
weight. Of several scores, the run tells of the five that lose most.

Every run also writes `<results>.matched.tsv`, with a line for each score and a column for each reason
([its columns](../cli/OUTPUTS.md#score)). Keep it with the results.

What helps depends on the reason:

- **No variant at the position:** genotypes with more variants, such as imputed ones, or
  [`gnomon adapt`](#genotypes-that-lack-variants-of-a-score).
- **A reference block covers the position:** `--reference` with the genome that the gVCF was called on.
- **More than one allele fits:** a file that says which allele is the reference (`.pgen`, VCF or BCF) in place
  of a `.bed`, or only the variant that the row means.

Rows outside a score's region are in no count.

## Unmatched score rows

`--unmatched-report PATH` writes each weight of a score row that adds no variant to its
score, one line a weight: the score, the row's variant and alleles, why, and the
alleles the genotypes hold at its position (each row's pair without the trailing bases
it shares, in text order). For every score, the weights its rows hold are its
`#SCORE_VARIANT_COUNT` and its lines here, exactly.

```
#score	variant_id	effect_allele	other_allele	reason	alleles_seen
S1	1:100	C	A	no_allele_pair	A/G,A/T
S1	1:300	A	G	no_variant_at_position	.
```

The reasons are `no_variant_at_position`, `in_reference_block` (a gVCF's block covers the
position without giving its base), `no_allele_pair`, `several_alleles` (the row's alleles
are more than one allele there, or a `.bim`, which writes no REF, leaves open which: an
insertion and a deletion of the same bases, say),
`outside_region`, `no_other_allele` (an N other allele), `strand_unknown` (see
[Rows on the other strand](#rows-on-the-other-strand)) and `same_variant`: a variant
counts once in its score however many rows name it, every row's weight adding to its
dose, and the rows after the first by allele text are listed here. Every format is read by
one site rule, so a joined or split VCF, a BCF and a PGEN of the same genotypes
give the same file, and so does a `.bed` wherever its alleles read as the REF the others
declare (a `.bim` declares none). Rows without a position, an effect allele or a weight have no
line here. `.matched.tsv` counts them, and the run names the first few lines of the score file.

## Genotypes that lack variants of a score

A chip or an imputation panel lacks some of a score's variants, and their weight is lost. The lost ones are
often common, and differ in frequency between ancestries, so some people's scores lose more than others'.
`gnomon adapt` moves the weight of each missing variant to variants nearby that the genotypes have:

```
gnomon adapt PGS003725 --sites cohort.bim --panel all_hg38 --build 38 --out adapted/cohort
gnomon score adapted/cohort.scores cohort
```

- `--sites` lists the variants that the genotypes have: a `.bim`, a `.pvar` or a VCF. The genotypes
  themselves are not read, so one run serves everybody with that chip or imputation panel.
- `--panel` is a set of whole genomes of people from several populations, such as the
  [1000 Genomes files for PLINK 2](https://www.cog-genomics.org/plink/2.0/resources#phase3_1kg). Its `.psam` gives
  each person's `Population` and `SuperPop`, and the parents `PAT` and `MAT` where families are in it. For
  a VCF, a BCF or a PLINK 1 fileset, `--populations TABLE` names a table with these columns and `IID`.
  Children of people in the panel are not used.
- The panel, the list and the scores have to be on one genome build.

The weight moves by the coefficients of the missing variant's regression on up to 16 variants within
500,000 base pairs. It is fitted on everybody at once, so it also learns from differences between
populations. That keeps the averages of populations closer to those of the full score, also of populations
that are not in the panel.

A weight moves only where that helps people who were not used for the fit. The panel's people are split
into five parts, and each part is predicted from the other four. Over all ancestry groups together, the
prediction has to come closer to the variant than leaving it out does, by 2 % of its variance or more.
Otherwise the weight stays lost, and `PREFIX.missing.tsv` says so. It also gives the correlation in each
ancestry group, where one that the neighbors serve badly shows. `PREFIX.adapted.tsv` compares each score with
the one that has all variants, in each ancestry group, before and after, also on people who were not used for
the fit.

Of a dominant or recessive row, only the half that counts copies moves.

Rows [on the other strand](#rows-on-the-other-strand) are turned here too, by the panel, or with `--moves` by the
list and the table. The new scores name every allele as the list does.

### The table of neighbors

`PREFIX.moves.tsv` holds all that the new scores are made from. It belongs to the panel and the list, not to a
score, and other programs can use it. A row says that one copy of `neighbor_allele` stands for `weight` copies
of `missing_allele`:

| missing_id | missing_allele | missing_other_allele | neighbor_id | neighbor_allele | neighbor_other_allele | weight |
| --- | --- | --- | --- | --- | --- | --- |
| 1:1030500 | G | A | 1:1005000 | T | C | 0.41250 |

A missing variant has a row for each of its neighbors, and none if they do not predict it. A score that counts
`missing_other_allele` takes the same rows with the opposite sign, unless the table has rows for that allele too, as
at sites with several ALTs. For another score, give the table instead of the panel:

```
gnomon adapt PGS000018 --sites cohort.bim --moves adapted/cohort.moves.tsv --out adapted/second
```

It moves the weights of the variants that were missing from the scores the table was made for. So make the
table for all scores that you will use.

The table's SHA-256 is its version. Each new score names it in a line `#moves_sha256=`, and `gnomon score`
prints it and writes `#MOVES SCORE TABLE_SHA256` above the results. Compare a person's score only with scores of
the same version: another table, or the original score, has another zero.

## X, Y and MT

Every format counts copies as `plink2 --score` does by default. A call of one allele, such as
`1` on a man's X, is two copies of it, as `1/1` is; a man's heterozygous calls on X stay one
copy of each. Two copies on Y or MT count as one. The sex in a `.fam` or `.psam` is not used,
so a woman's calls on Y count as the file writes them. `_AVG` divides by the variants a person
has calls at, on Y and MT too; plink2's divides by their alleles.

## VCF and BCF dosages

`DS` and `GP` values are read to nine decimal places. A REF effect allele has the copies
that a person's ALT dosages leave of the ploidy. Dosages that pass the ploidy by
rounding alone, such as 1.51 and 0.50, leave none. Ones that pass it by more are wrong,
and the person counts as missing there. `GP` values count by their shares of their sum,
as in plink2: 0.3,0.2,0.1 gives 0.667 copies of the ALT, and 0.1,0.5,0.5 gives 1.364.
The run says how many calls have a sum below 0.9 or, by more than rounding, above 1.
Without a `GT` the limit is two copies. A `GT` of `.` beside a `DS` stands for two
copies on chromosomes 1 to 22 and for one on X, Y and MT, where plink2 writes men's
missing calls like that; write a woman's there as `./.`. A `DS` beside one allele runs
from 0 to 1 and counts twice. One on X, Y or MT without a `GT` leaves the person
missing, since its scale is unknown. The pseudoautosomal region at the start of X counts
as chromosomes 1 to 22 do. A person whose `GT` has more than two alleles counts as
missing: a score is defined for one or two copies. A warning gives the number of such
doses. When each ALT has a record of its own, a weight on an ALT reads that record
alone.

Two values stop the run, because they say that the whole file counts in another way: a
`DS` above 1 beside a `GT` of one allele (men's dosages on X written from 0 to 2), and a
single `GP` above 1 (VCF 4.2 and older define `GP` as phred-scaled). When the header
itself calls `GP` phred-scaled, `GP` is not read: a person counts by their `DS` or `GT`,
and a warning says so.
