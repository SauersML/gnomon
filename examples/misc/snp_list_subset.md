# The list in `data/`

`data/snp_intersection_final_hg38_chrpos.txt` has the 56,330 sites that ten public files share: consumer
files of 23andMe and AncestryDNA, and the marker lists of 23andMe v4, HumanHap550, OmniExpress, Omni5 and
the Global Screening Array v3 and v4. A PCA fitted on them can place people from any of these arrays. This
makes the list again:

```
python3 -m pip install pyliftover
python3 scripts/build_intersection_snp_list.py
```

The script names its sources at the top. It downloads them, tells the genome build of each from its name,
its header and its positions, and intersects the seven on GRCh37 (58,234 sites) and the three on GRCh38
(416,842). It moves the first set to GRCh38 and keeps the sites that both have. The counts are those of
11 February 2026; `data/snp_intersection_summary.json`, which each run writes, has them for every source.

Three more lists on GRCh37 are left out, because nothing remained with them: UCSC's tables of Illumina 550
and Affymetrix 6.0, and the UK Biobank Axiom array.
