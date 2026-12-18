# Sex inference

```
gnomon sex GENOTYPES [--build 37|38] [--out PREFIX] [--set-failed-calls-missing]
```

Reads each sample's sex from its X and Y genotypes and writes `PREFIX.sex.tsv`
([columns](../cli/OUTPUTS.md#sex)). The input is a PLINK 1 or PLINK 2 fileset, a VCF or BCF,
a directory of per-chromosome files, local or remote, or a consumer DNA text file.

## The call

Two questions are answered separately, on variants outside the pseudoautosomal regions:

- **How many X chromosomes?** Heterozygosity on X relative to the sample's own autosomes. A
  single X is never heterozygous.
- **Is there a Y?** The call rate on Y relative to the sample's own autosomes. Without a Y those
  probes have nothing to read.

An answer needs a rate on one side of a gap, and enough variants that the other answer would
produce that rate less than once in a thousand times. X variants within 250 kb count as one
heterozygous call at most, because they are inherited together. The constants are at the top of
[`sex_call.rs`](sex_call.rs).

| | Y present | Y absent | Y does not tell |
| --- | --- | --- | --- |
| **One X** | male | unknown | male |
| **Two X** | unknown | female | female |
| **X does not tell** | male | unknown | unknown |

A missing Y alone is no call, because some men have lost it in the sampled tissue: 5 of 1,715 on
one array and 3 of 1,115 on another.

`unknown` therefore means one of two things, and `X_Copies` and `Y_Chromosome` say which. Either
there was too little to read, or the two contradict each other: an unusual karyotype such as X0 or
XXY, a lost Y, two mixed samples, or a long homozygous X.

## Cases to know

- **No Y on the array.** The X decides alone. A woman who has lost an X, as some cell lines have, is
  then called male: 6 of 1,735 and 9 of 1,160 women on two 1000 Genomes arrays read without their Y.
- **No X on the array.** Men are called and women are `unknown`.
- **Another array.** The constants were chosen on those two arrays, Affymetrix 6.0 and Omni 2.5, and
  have never been tested on one that had no part in the choice. So the counts here are not an
  independent test. With each array whole and thinned, and with and without its Y, 25 of 110,400 calls
  are wrong on Affymetrix and 30 of 72,800 on Omni, and more than half are `unknown`, mostly in the
  thinned files. Constants chosen on Omni alone did about as well on Affymetrix. Those chosen on
  Affymetrix alone did clearly worse on Omni, where some women have many more Y calls.
  [`benches/sex.py`](../benches/sex.py) makes the counts on this page.
- **Y calls that do not follow the Y.** Some files have the Y blanked or its missing calls filled in
  for everybody. When no sample misses a Y call, or at least ten samples and most of their kind
  contradict their X, the Y is ignored for the whole file.
- **A single sample.** A file that lists only the sites where that one sample has a call cannot show
  that a Y is missing, so the X decides.
- **Genome build.** `--build` states it. Otherwise the contig lengths of a VCF or BCF header tell it,
  or a position on any chromosome that only one of GRCh37 and GRCh38 has. When both have every
  position, none is assumed: the X and Y variants that only one of them has in a pseudoautosomal
  region are left out, and `Build` is `NA`. `--build` goes before a header. Positions that fit
  neither build, or not the one that is stated, are refused.
- **Codes of the pseudoautosomal regions.** A row on `25`, `XY`, `PAR1` or `PAR2` is read at its
  position on X. One that lies outside those regions in this build is left out, with any X row there.
- **No autosomes.** Refused, because both answers are relative to them. An even sample of
  autosomal variants is read, as many as the X has, but at least 2,000 and at most 20,000.
- **Dosages.** Genotype calls are read where a record has them. Otherwise a dosage within 0.1 of a
  whole number is a call and any other is missing. A dosage on X, Y or MT without a genotype call is
  refused, since a man's could be on either of two scales. A haploid call counts as homozygous, and
  a call of three or more alleles as missing.
- **Calls without a read.** Joint calling may write `0/0` for a person without a single read. A call
  of the reference allele alone with a depth (DP) of 0 is missing, by the same rule as
  [in a score](../score/README.md), and the run says how many there are.
- **Records that failed a filter.** Their calls count, and the run says how many there are.
  `--set-failed-calls-missing` leaves them missing, [as in a score](../score/README.md#records-that-failed-a-filter).
- **Damaged files.** Refused: a file that ends early, a VCF or BCF record without one call for each
  sample or with a call of an allele that it does not list, and a `.bed` or `.pgen` that does not fit
  its other files.

## Library

`terms::infer_sex_to_tsv` writes the table, and `infer_first_sample_sex` returns the first sample's
`Sex`.
