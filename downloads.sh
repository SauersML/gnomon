TAG=main-8040be56f03c08c09b1e58b8c1cced15694db04a
OLD=main-f3eb8ce5dce88ff0b387ed2745c03717ff957d03
# Checks the published Linux files of $TAG on consumer DNA files with known answers, and scores the
# same files with the release before it.
set -uo pipefail
O=$RUNNER_TEMP/o; K=$RUNNER_TEMP/k; TMPDIR=$RUNNER_TEMP
mkdir -p $O $K/home/.cache; df -h $K | tail -1; nproc
cat > $O/at.py <<'PY'
"""Make AncestryDNA-format files with known answers from public 1000 Genomes array calls, and
check a conversion to GRCh38 against them.

  make SITES CHAIN OUT SCORES...   SITES: chrom pos id ref alt gt_male gt_female (GRCh37, plus strand)
  sites SITES CHAIN OUT SCORES...
  scores SITES TRUTH OUT;  scored EXPECTED KIND SSCORE
  export TEXT CHAIN PREFIX [OLDER PREFIX]
  check TRUTH PREFIX     PREFIX.bed/.bim/.fam: one converted person
"""
import bisect, collections, gzip, json, os, random, sys

CODE = {"X": "23", "Y": "24", "MT": "26"}
PAR = ((60001, 2699520), (154931044, 155260560))
COMP = dict(zip("ACGT", "TGCA"))


def read_chain(path):
    """hg19 chrom -> (block starts, blocks); a block is (start, end, chrom38, pos38 of start, step)."""
    out = collections.defaultdict(list)
    head = None
    for line in gzip.open(path, "rt"):
        f = line.split()
        if not f:
            continue
        if f[0] == "chain":
            head = f
            t, q = int(f[5]), int(f[10])
            continue
        n = int(f[0])
        size, minus = int(head[8]), head[9] == "-"
        out[head[2]].append((t, t + n, head[7], size - 1 - q if minus else q, -1 if minus else 1))
        t += n + (int(f[1]) if len(f) > 1 else 0)
        q += n + (int(f[2]) if len(f) > 1 else 0)
    longest = {c: max(b[1] - b[0] for b in v) for c, v in out.items()}
    return {c: (sorted(v), longest[c]) for c, v in out.items()}


def lift(chains, chrom, pos):
    """Every GRCh38 (chrom, pos, step) that a GRCh37 position maps to."""
    if chrom == "MT":
        return [("MT", pos, 1)]  # both builds use the rCRS; UCSC's hg19 chrM is another sequence
    if "chr" + chrom not in chains:
        return []
    blocks, longest = chains["chr" + chrom]
    p, hits = pos - 1, []
    i = bisect.bisect_right(blocks, (p, float("inf"))) - 1
    while i >= 0 and blocks[i][0] > p - longest:
        s, e, c, q, step = blocks[i]
        if s <= p < e:
            hits.append((c[3:], q + step * (p - s) + 1, step))
        i -= 1
    return hits


def score_sites(scores):
    """GRCh37 (chrom, pos) of every variant in the PGS Catalog files that have under 10,000."""
    sites = set()
    for path in scores:
        rows = [l.rstrip("\n").split("\t") for l in gzip.open(path, "rt") if not l.startswith("#")]
        if len(rows) < 10000:
            c, p = rows[0].index("hm_chr"), rows[0].index("hm_pos")
            sites |= {(r[c], r[p]) for r in rows[1:]}
    return sites


def make(sites, chain, out, *scores):
    asked = score_sites(scores)
    chains = read_chain(chain)
    rng = random.Random(1)
    seen_id, seen_pos, rows = set(), set(), []
    for line in open(sites):
        chrom, pos, vid, ref, alt, *gts = line.rstrip("\n").split("\t")
        vid = vid.split(",")[0]
        if (vid == "." or vid in seen_id or (chrom, pos) in seen_pos or ref not in COMP or alt not in COMP
                or not (chrom in CODE or chrom.isdigit())):
            continue
        if chrom.isdigit() and (chrom, pos) not in asked and rng.random() > 0.3:
            continue
        seen_id.add(vid)
        seen_pos.add((chrom, pos))
        rows.append((chrom, int(pos), vid, ref, alt, gts))
    order = {c: i for i, c in enumerate([str(i) for i in range(1, 23)] + ["X", "Y", "MT"])}
    rows.sort(key=lambda r: (order[r[0]], r[1]))
    for who, name in enumerate(("male", "female")):
        kept = []
        for chrom, pos, vid, ref, alt, gts in rows:
            code = CODE.get(chrom, chrom)
            if chrom == "X" and any(a <= pos <= b for a, b in PAR):
                code = "25"
            gt = gts[who].split(":")[0].replace("|", "/").split("/")
            single = chrom == "MT" or (name == "male" and code in ("23", "24"))
            pair = None
            if "." not in gt and not (code == "24" and name == "female") and not (single and len(set(gt)) > 1):
                pair = tuple((ref, alt)[int(g)] for g in (gt * 2)[:2])
            kind = "no-call" if not pair else ("hom REF", "het", "hom ALT")[sum(a == alt for a in pair)]
            kept.append((vid, code, pos, pair, lift(chains, chrom, pos), kind))
        with open(os.path.join(out, name + ".truth.tsv"), "w") as t:
            for vid, code, pos, pair, hits, kind in kept:
                want = "none" if not hits else "many" if len(hits) > 1 else "%s:%d" % hits[0][:2]
                alleles = "00"
                if pair:
                    alleles = "".join(COMP[a] if len(hits) == 1 and hits[0][2] < 0 else a for a in pair)
                t.write("\t".join((vid, code, str(pos), want, alleles, "".join(pair or "00"), kind)) + "\n")
        kinds = (("plus", 0.0), ("mixed", 0.3), ("minus", 1.0), ("chr22minus", 0.0)) if name == "male" else (("plus", 0.0),)
        for kind, share in kinds:
            with open(os.path.join(out, "%s_%s.txt" % (name, kind)), "w") as f:
                f.write("#AncestryDNA raw data download\n#Made from public 1000 Genomes array calls.\n"
                        "#Genetic data is provided below as five TAB delimited columns, using human reference build 37.1.\n"
                        "rsid\tchromosome\tposition\tallele1\tallele2\n")
                for vid, code, pos, pair, *_ in kept:
                    a = pair or ("0", "0")
                    if pair and (rng.random() < share or kind == "chr22minus" and code == "22"):
                        a = tuple(COMP[x] for x in a)
                    f.write("%s\t%s\t%d\t%s\t%s\n" % (vid, code, pos, a[0], a[1]))
        plain = {"23": "X", "24": "Y", "25": "X", "26": "MT"}
        with open(os.path.join(out, name + "_23andme.txt"), "w") as f:
            f.write("# Made from public 1000 Genomes array calls, in the format of a 23andMe export.\n"
                    "# We are using reference human assembly build 37 (also known as Annotation Release 104).\n"
                    "# rsid\tchromosome\tposition\tgenotype\n")
            for vid, code, pos, pair, *_ in kept:
                single = code == "26" or (name == "male" and code in ("23", "24"))
                f.write("%s\t%s\t%d\t%s\n" % (vid, plain.get(code, code), pos, "".join(pair[:1] if single else pair) if pair else "--"))
        print(name, "rows", len(kept), dict(collections.Counter("23 24 25 26".split().count(k[1]) and k[1] or "autosome" for k in kept)))


def check(truth, prefix):
    want = {}
    for line in (gzip.open(truth, "rt") if truth.endswith(".gz") else open(truth)):
        vid, code, pos, place, alleles, _, genotype = line.rstrip("\n").split("\t")
        want[vid] = ({"23": "X", "24": "Y", "25": "X PAR", "26": "MT"}.get(code, "autosome"), place, alleles, genotype)
    bed = open(prefix + ".bed", "rb").read()
    assert bed[:3] == b"\x6c\x1b\x01"
    fam = [l.split() for l in open(prefix + ".fam")]
    assert len(fam) == 1, len(fam)
    count, examples, seen = collections.Counter(), collections.defaultdict(list), set()
    for i, line in enumerate(open(prefix + ".bim")):
        c, vid, _, pos, a1, a2 = line.split()
        if vid not in want:
            count[("-", "row with an unknown id")] += 1
            examples["row with an unknown id"].append(line.strip())
            continue
        kind, place, alleles, genotype = want[vid]
        seen.add(vid)
        c = {"23": "X", "24": "Y", "25": "X", "26": "MT", "M": "MT", "XY": "X"}.get(c.replace("chr", ""), c.replace("chr", ""))
        got = {0: a1 + a1, 1: "00", 2: a1 + a2, 3: a2 + a2}[bed[3 + i] & 3]
        if place in ("none", "many"):
            verdict = "kept though the chain has " + place
        elif place != "%s:%s" % (c, pos):
            verdict = "WRONG POSITION"
        elif alleles == "00":
            verdict = "no-call kept as no-call" if got == "00" else "WRONG: no-call became a genotype"
        elif got == "00":
            verdict = "call lost, " + genotype
        else:
            verdict = "exact, " + genotype if sorted(got) == sorted(alleles) else "WRONG GENOTYPE, " + genotype
        count[(kind, verdict)] += 1
        examples[verdict].append("%s want %s %s got %s:%s %s" % (vid, place, alleles, c, pos, got))
    for vid, (kind, place, alleles, genotype) in want.items():
        if vid not in seen:
            count[(kind, "absent: " + ("no single target" if place in ("none", "many") else "no-call" if alleles == "00" else "CALL MISSING, " + genotype))] += 1
            if place not in ("none", "many") and alleles != "00":
                examples["CALL MISSING"].append("%s %s %s" % (vid, place, alleles))
    print("sex column", fam[0][4])
    for (kind, verdict), n in sorted(count.items()):
        print("  %-9s %-38s %d" % (kind, verdict, n))
    for verdict, e in examples.items():
        if verdict.startswith("CALL") or verdict.startswith(("WRONG", "kept", "row", "call lost")):
            print("  e.g.", verdict, "|", " ; ".join(e[:4]))


def reasons(report):
    """The counts that a conversion's own report gives."""
    def walk(node, path):
        for k, v in sorted(node.items()):
            if isinstance(v, dict):
                walk(v, path + k + ".")
            elif isinstance(v, (int, float)) and not isinstance(v, bool) and v:
                flat.append("%s%s=%s" % (path, k, v))
    flat = []
    walk(json.load(open(report)), "")
    print("  the converter's own counts:", ", ".join(flat))


def calls(prefix):
    """One converted person: id -> (chrom:pos, sorted alleles or 00)."""
    bed, out = open(prefix + ".bed", "rb").read(), {}
    assert bed[:3] == b"\x6c\x1b\x01" and sum(1 for _ in open(prefix + ".fam")) == 1
    for i, line in enumerate(open(prefix + ".bim")):
        c, vid, _, pos, a1, a2 = line.split()
        got = {0: a1 + a1, 1: "00", 2: a1 + a2, 3: a2 + a2}[bed[3 + i] & 3]
        out[vid] = (c.replace("chr", "") + ":" + pos, "".join(sorted(got)))
    return out


def export(text, chain, prefix, old=None):
    """A real export: what became of each row, by chromosome code, and against an older conversion."""
    chains, got, count, eg = read_chain(chain), calls(prefix), collections.Counter(), collections.defaultdict(list)
    names = {"23": "X", "24": "Y", "25": "X", "26": "MT"}
    for line in open(text):
        f = line.split()
        if len(f) != 5 or not f[2].isdigit():
            continue
        vid, code, pos, a, b = f
        kind = code if int(code) > 22 else "autosome"
        hits = lift(chains, names.get(code, code), int(pos))
        if a in "ID0" or b in "ID0":
            verdict = "no-call or indel, " + ("kept" if vid in got else "absent")
        elif len(hits) != 1:
            verdict = "no single target, " + ("kept" if vid in got else "absent")
        elif vid not in got:
            verdict = "CALL MISSING"
        else:
            want = "".join(sorted(COMP[x] if hits[0][2] < 0 else x for x in a + b))
            place = {"23": "X", "24": "Y", "25": "X", "26": "MT", "M": "MT"}
            c, p = got[vid][0].split(":")
            same = "%s:%s" % (place.get(c, c), p) == "%s:%d" % hits[0][:2]
            verdict = "WRONG POSITION" if not same else "exact" if got[vid][1] == want else "call lost" if got[vid][1] == "00" else "WRONG GENOTYPE"
        count[(kind, verdict)] += 1
        if verdict.isupper():
            eg[verdict].append((vid, code, pos, hits[:1], got.get(vid)))
    for (kind, verdict), n in sorted(count.items()):
        print("  %-9s %-34s %d" % (kind, verdict, n))
    if old:
        was = calls(old)
        print("  against the older conversion:", len(was), "->", len(got), "rows; only old", len(was.keys() - got.keys()),
              "only new", len(got.keys() - was.keys()), "moved", sum(was[v][0] != got[v][0] for v in was.keys() & got.keys()),
              "genotype changed", sum(was[v][1] != got[v][1] for v in was.keys() & got.keys()))


def scores(source, truth, out):
    """One score file for each kind of genotype, 300 autosomal sites each with REF and ALT effects in
    turn, and the average that each must give: out/homref.txt, het.txt, homalt.txt, expected.tsv."""
    known = {}
    for line in open(truth):
        vid, code, _, place, alleles = line.rstrip("\n").split("\t")[:5]
        if int(code) < 23 and ":" in place and alleles != "00":
            known[vid] = (place, alleles, line.split("\t")[5])
    rng, picked = random.Random(3), collections.defaultdict(list)
    for line in open(source):
        _, _, vid, ref, alt = line.rstrip("\n").split("\t")[:5]
        vid = vid.split(",")[0]
        if vid in known and ref in COMP and alt in COMP and COMP[ref] != alt:
            place, alleles, original = known[vid]
            if original != alleles:
                ref, alt = COMP[ref], COMP[alt]
            kind = {0: "homref", 1: "het", 2: "homalt"}[sum(a == alt for a in alleles)]
            picked[kind].append((place, ref, alt, alleles))
    with open(os.path.join(out, "expected.tsv"), "w") as e:
        for kind, rows in sorted(picked.items()):
            total = 0
            with open(os.path.join(out, kind + ".txt"), "w") as f:
                f.write("variant_id\teffect_allele\tother_allele\t%s\n" % kind)
                for i, (place, ref, alt, alleles) in enumerate(sorted(rng.sample(rows, 300), key=lambda x: (int(x[0].split(":")[0]), int(x[0].split(":")[1])))):
                    effect, other = (alt, ref) if i % 2 else (ref, alt)
                    weight = rng.randrange(1, 100)
                    total += weight * alleles.count(effect)
                    f.write("%s\t%s\t%s\t%.2f\n" % (place, effect, other, weight / 100.0))
            e.write("%s\t%.12f\t300\n" % (kind, total / 100.0))


def scored(expected, kind, sscore):
    """A `--emit-components` result: its sum and count beside the expected ones."""
    want = {l.split("\t")[0]: l.split("\t") for l in open(expected)}[kind]
    lines = [l.rstrip("\n").split("\t") for l in open(sscore)]
    count = [int(l[2]) for l in lines if l[0] == "#SCORE_VARIANT_COUNT" and l[1] == kind]
    head = [l for l in lines if l[0] == "#IID"][0]
    row = dict(zip(head, lines[-1]))
    got, missing = float(row[kind + "_SUM"]), int(row[kind + "_MISSING_CT"])
    ok = abs(got - float(want[1])) < 1e-9 and count == [300] and missing == 0
    print("  %-7s %s  sum %.6f want %.6f, variants %s of 300, missing %d" % (kind, "ok   " if ok else "WRONG", got, float(want[1]), count, missing))


def sites(source, chain, out, *scores):
    """A few thousand array sites and where each belongs in GRCh38, without anyone's genotypes:
    id, AncestryDNA chromosome code, GRCh37 pos, REF, ALT, GRCh38 chrom:pos (or none, many), strand."""
    asked, chains, rng, keep = score_sites(scores), read_chain(chain), random.Random(2), collections.Counter()
    share = {"23": 0.012, "24": 0.1, "25": 0.2, "26": 0.5}
    order = {c: i for i, c in enumerate([str(i) for i in range(1, 23)] + ["X", "Y", "MT"])}
    ids, places, rows = set(), set(), []
    for line in open(source):
        chrom, pos, vid, ref, alt = line.rstrip("\n").split("\t")[:5]
        vid = vid.split(",")[0]
        if vid == "." or vid in ids or (chrom, pos) in places or ref not in COMP or alt not in COMP or chrom not in order:
            continue
        ids.add(vid)
        places.add((chrom, pos))
        code = "25" if chrom == "X" and any(a <= int(pos) <= b for a, b in PAR) else CODE.get(chrom, chrom)
        hits = lift(chains, chrom, int(pos))
        strand = "-" if len(hits) == 1 and hits[0][2] < 0 else "+"
        kind = "inverted" if strand == "-" else "unmapped" if len(hits) != 1 else code if int(code) > 22 else "autosome"
        odds = {"inverted": 0.02, "unmapped": 0.01}.get(kind, share.get(code, 0.0015))
        if (chrom, pos) in asked or rng.random() < odds:
            keep[kind] += 1
            place = "none" if not hits else "many" if len(hits) > 1 else "%s:%d" % hits[0][:2]
            rows.append((order[chrom], int(pos), "\t".join((vid, code, pos, ref, alt, place, strand)) + "\n"))
    with open(out, "wb") as raw, gzip.GzipFile("", "wb", 9, raw, 0) as f:
        f.write("".join(r[2] for r in sorted(rows)).encode())
    print("site file", len(rows), dict(keep), os.path.getsize(out), "bytes")


{"make": make, "check": check, "sites": sites, "export": export, "scores": scores, "scored": scored, "reasons": reasons}[sys.argv[1]](*sys.argv[2:])
PY
get() { [ -s "$2" ] || { curl -sSfL --retry 8 --retry-delay 20 --retry-connrefused -o "$2.part.$$" "$1" && mv "$2.part.$$" "$2"; }; }
R=https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502
( get $R/integrated_call_samples_v3.20130502.ALL.panel $K/panel
  get https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz $K/chain.gz
  for p in PGS000007 PGS000317 PGS004869 PGS000507; do for a in 37 38; do
    get https://ftp.ebi.ac.uk/pub/databases/spot/pgs/scores/$p/ScoringFiles/Harmonized/${p}_hmPOS_GRCh$a.txt.gz $K/${p}_hmPOS_GRCh$a.txt.gz; done; done
  if [ ! -s $K/sites.tsv ]; then
    V=$TMPDIR/omni.vcf.gz; get $R/supporting/hd_genotype_chip/ALL.chip.omni_broad_sanger_combined.20140818.snps.genotypes.vcf.gz $V
    zcat $V 2>/dev/null | grep -m1 '^#CHROM' | tr '\t' '\n' > $O/cols
    for s in male female; do awk -v s=$s 'NR==FNR{c[$1]=FNR;next} $4==s && ($1 in c){print $1, c[$1]; exit}' $O/cols $K/panel; done > $K/people; cat $K/people
    F=$(awk '{printf ",%s",$2}' $K/people); M=$(sed -n '1s/.* //p' $K/people); W=$(sed -n '2s/.* //p' $K/people)
    zcat $V | grep -v '^#' | cut -f1-5$F > $O/s.tsv
    # cut keeps file order, so swap the last two when the woman's column comes first
    if [ $M -lt $W ]; then mv $O/s.tsv $K/sites.tsv; else awk 'BEGIN{FS=OFS="\t"}{print $1,$2,$3,$4,$5,$7,$6}' $O/s.tsv > $K/sites.tsv; fi
  fi
  cut -f1 $K/sites.tsv | sort | uniq -c | sort -k1nr | head -30 | awk '{printf "%s:%s ",$2,$1}'; echo ) > $O/data.log 2>&1 &
(
set -euo pipefail
echo "### the installer, as people run it"; bash install.sh --release $TAG --dir $O/bin --no-modify-path
echo "### the program for every x86-64 processor"; mkdir -p $O/plain
curl -sSfL --retry 5 https://github.com/SauersML/gnomon/releases/download/$TAG/gnomon-linux-x64.tar.gz | tar xzf - -C $O/plain; mv $O/plain/gnomon-linux-x64 $O/plain/gnomon
for p in bin plain; do echo "$p: $(sha256sum $O/$p/gnomon | cut -c1-16) $($O/$p/gnomon --version)"; done
)
GATE=$?; echo "=== DOWNLOAD exit $GATE"; [ $GATE = 0 ] || exit $GATE
wait; cat $O/data.log
(
cat > $O/peak.py <<'PY'
import resource, subprocess, sys, time
t = time.time(); rc = subprocess.run(sys.argv[1:]).returncode
print("took %.1f s, peak %d MiB" % (time.time() - t, resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024)); sys.exit(rc)
PY
mkdir -p $O/f && python3 $O/at.py make $K/sites.tsv $K/chain.gz $O/f $K/PGS*_hmPOS_GRCh37.txt.gz || exit 94
wc -l $O/f/*; head -6 $O/f/male_plus.txt
printf 'variant_id\teffect_allele\tother_allele\ttest\n' > $O/score.txt
awk -F'\t' '$2=="1" && $4 ~ /^1:/ && $5!="00" && substr($5,1,1)!=substr($5,2,1){split($4,a,":"); print "1:" a[2] "\t" substr($5,1,1) "\t" substr($5,2,1) "\t0.1"}' $O/f/male.truth.tsv | head -200 >> $O/score.txt
python3 - $O/export.zip $O/f/export_real.txt <<'PY' || exit 95
import json, os, sys, urllib.request, zipfile
ask = urllib.request.Request("https://api.github.com/repos/SauersML/reagle/git/trees/main?recursive=1",
                             headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"]})
paths = [x["path"] for x in json.load(urllib.request.urlopen(ask))["tree"]]
path, = [p for p in paths if p.endswith("/dna-data-2023-09-26.zip")]
urllib.request.urlretrieve("https://raw.githubusercontent.com/SauersML/reagle/main/" + path, sys.argv[1])
z = zipfile.ZipFile(sys.argv[1])
name, = [n for n in z.namelist() if n.endswith(".txt")]
open(sys.argv[2], "wb").write(z.read(name))
PY
for f in male_plus female_plus male_mixed male_minus male_chr22minus male_23andme female_23andme export_real; do
  echo "=== $f"; s=$SECONDS
  env HOME=$K/home XDG_CACHE_HOME=$K/home/.cache python3 $O/peak.py $O/bin/gnomon score $O/score.txt $O/f/$f.txt > $O/$f.log 2>&1; rc=$?; grep -a "^took" $O/$f.log
  echo "exit $rc in $((SECONDS - s)) s"; grep -aiE 'strand|error|lift|build|refus|WARN' $O/$f.log | cut -c1-300 | sort | uniq -c | sort -rn | head -14
  P=$(find $O/f/$f.gnomon_cache -name '*.bim' 2>/dev/null | head -1)
  if [ -n "$P" ] && [ $f = export_real ]; then
    old=; [ -s $K/export_old.bim ] && old=$K/export_old; python3 $O/at.py export $O/f/$f.txt $K/chain.gz ${P%.bim} $old
  elif [ -n "$P" ]; then python3 $O/at.py check $O/f/${f%_*}.truth.tsv ${P%.bim}
    [ -s ${P%.bim}_report.json ] && python3 $O/at.py reasons ${P%.bim}_report.json
    if [ $f = male_plus ]; then
      mkdir -p $O/k; python3 $O/at.py scores $K/sites.tsv $O/f/male.truth.tsv $O/k
      R="env HOME=$K/home XDG_CACHE_HOME=$K/home/.cache"
      for via in txt; do [ $via = txt ] && in=$O/f/$f.txt || in=$O/k/$f.vcf; echo " scores from the .$via"
        for k in homref het homalt; do $R $O/bin/gnomon score $O/k/$k.txt $in --emit-components --out $O/k/$via.$k > $O/k/$via.$k.log 2>&1 && python3 $O/at.py scored $O/k/expected.tsv $k $O/k/$via.$k.sscore || tail -3 $O/k/$via.$k.log | cut -c1-300; done; done
    fi; else echo "no conversion left in the cache: $(find $O/f/$f.gnomon_cache 2>/dev/null | wc -l) entries"; tail -4 $O/$f.log | cut -c1-400; fi
done
echo "=== the program for every x86-64 processor gives the same scores"
cp $O/f/male_plus.txt $O/f/plain.txt; for k in homref het homalt; do
  env HOME=$K/home XDG_CACHE_HOME=$K/home/.cache $O/plain/gnomon score $O/k/$k.txt $O/f/plain.txt --emit-components --out $O/k/plain.$k > $O/k/plain.$k.log 2>&1 && python3 $O/at.py scored $O/k/expected.tsv $k $O/k/plain.$k.sscore || tail -3 $O/k/plain.$k.log | cut -c1-300; done
echo "=== packed consumer files give the scores of the plain one"
gzip -c $O/f/male_plus.txt > $O/f/packedgz.txt.gz; cp $O/f/male_plus.txt $O/f/packedzip.txt; (cd $O/f && python3 -m zipfile -c packedzip.zip packedzip.txt) && mv $O/f/packedzip.txt $O/packedzip.txt
for x in packedgz.txt.gz packedzip.zip; do for k in homref het homalt; do
  env HOME=$K/home XDG_CACHE_HOME=$K/home/.cache $O/bin/gnomon score $O/k/$k.txt $O/f/$x --emit-components --out $O/k/$x.$k > $O/k/$x.$k.log 2>&1 && python3 $O/at.py scored $O/k/expected.tsv $k $O/k/$x.$k.sscore || tail -3 $O/k/$x.$k.log | cut -c1-300; done; done
echo "=== a chain file that cannot be loaded: must stop and leave no conversion"
N=$O/nochain; mkdir -p $N/.cache/convert_genome; : > $N/.cache/convert_genome/chains
for x in $K/home/.[!.]* $K/home/*; do [ -e "$x" ] && [ "$(basename $x)" != .cache ] && ln -s $x $N/; done
for x in $K/home/.cache/*; do [ "$(basename $x)" != convert_genome ] && ln -s $x $N/.cache/; done
for x in $K/home/.cache/convert_genome/*; do [ "$(basename $x)" != chains ] && ln -s $x $N/.cache/convert_genome/; done
cp $O/f/male_plus.txt $O/f/nochain.txt; env HOME=$N XDG_CACHE_HOME=$N/.cache $O/bin/gnomon score $O/score.txt $O/f/nochain.txt > $O/nochain.log 2>&1; echo "exit $?"
tail -5 $O/nochain.log | cut -c1-500; echo "conversions left: $(find $O/f/nochain.gnomon_cache -name '*.bim' 2>/dev/null | wc -l), scores written: $(find $O/f -name 'nochain*.sscore' | wc -l)"
echo "=== the same file again, with the chain file there: a program with the fault uses the leftover"
for s in $O/k/het.txt $(ls -S $K/PGS*_hmPOS_GRCh38.txt.gz | head -1); do echo " $(basename $s)"
  env HOME=$K/home XDG_CACHE_HOME=$K/home/.cache $O/bin/gnomon score $s $O/f/nochain.txt --emit-components > $O/again.log 2>&1; echo " exit $?"
  grep -aE 'Using cached PLINK|Converting .* to PLINK|rror|overlap' $O/again.log | cut -c1-300; find $O/f -name 'nochain*.sscore' -newer $O/nochain.log -exec tail -n 1 {} + | cut -c1-200
done
F=$(find $O/f -name 'nochain*het*.sscore' | head -1); [ -n "$F" ] && python3 $O/at.py scored $O/k/expected.tsv het $F
P=$(find $O/f/nochain.gnomon_cache -name '*.bim' 2>/dev/null | head -1); [ -n "$P" ] && python3 $O/at.py check $O/f/male.truth.tsv ${P%.bim} | grep -E 'POSITION|exact'
echo "=== one line per ALT, with and without a panel"
cat > $O/split_job.py <<'PYSPLIT'
"""split_job.py GNOMON SITES TRUTH FASTA WORK: one line per ALT in a VCF, scored with and without --panel.

A GRCh38 VCF of one person made from public array calls. At three sites it has two ALTs, of which the
panel has only the second. "split" has a line for each ALT, "joined" one line for both.
"""
import os
import subprocess
import sys

gnomon, sites_file, truth, fasta, work = sys.argv[1:]
COMP = dict(zip("ACGT", "TGCA"))
os.makedirs(work, exist_ok=True)
index = {}
for line in open(fasta + ".fai"):
    name, *numbers = line.split("\t")[:5]
    index[name.replace("chr", "")] = [int(n) for n in numbers]
handle = open(fasta, "rb")


def base(contig, position):
    _, offset, bases, width = index[contig]
    handle.seek(offset + (position - 1) // bases * width + (position - 1) % bases)
    return handle.read(1).decode().upper()


alleles = {}
for line in open(sites_file):
    _, _, vid, ref, alt = line.rstrip("\n").split("\t")[:5]
    alleles[vid.split(",")[0]] = (ref, alt)
contigs = [str(n) for n in range(1, 23)] + ["X"]
rows, seen = [], set()
for line in open(truth):
    vid, code, _, place, got = line.rstrip("\n").split("\t")[:5]
    contig = place.split(":")[0]
    if ":" not in place or got == "00" or contig not in contigs or code not in contigs[:22] + ["23"] or place in seen:
        continue
    ref, alt = alleles[vid]
    if len(ref) != 1 or len(alt) != 1 or COMP.get(ref) == alt:
        continue
    if not set(got) <= {ref, alt}:
        ref, alt = COMP[ref], COMP[alt]
    position = int(place.split(":")[1])
    here = base(contig, position)
    if here == alt:
        ref, alt = alt, ref
    if here != ref:
        continue
    seen.add(place)
    count = got.count(alt)
    rows.append((contigs.index(contig), position, contig, vid, ref, alt, count, code == "23"))
rows.sort()
auto = [r for r in rows if not r[7]]
special = {}
for number, (first, second, joined, want) in enumerate((("0/0", "0/1", "0/2", 1), ("0/0", "1/1", "2/2", 2), ("1/0", "0/1", "1/2", 1)), 1):
    row = auto[len(auto) * number // 4]
    other = next(x for x in "ACGT" if x not in row[4:6])
    special[row[3]] = (number, other, first, second, joined, want)
    with open("%s/case%d.txt" % (work, number), "w") as out:
        out.write("variant_id\teffect_allele\tother_allele\tcase%d\n%s:%d\t%s\t%s\t1\n" % (number, row[2], row[1], row[5], row[4]))
print(len(rows), "sites;", {number: "%s then %s" % (first, second) for number, _, first, second, _, _ in special.values()})

head = "##fileformat=VCFv4.2\n" + "".join("##contig=<ID=%s,length=%d>\n" % (c, index[c][0]) for c in contigs)
columns = "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"
with open(work + "/panel.vcf", "w") as out:
    out.write(head + '##INFO=<ID=AC,Number=A,Type=Integer,Description="Allele count">\n'
              '##INFO=<ID=AN,Number=1,Type=Integer,Description="Allele number">\n' + columns + "\n")
    for _, position, contig, vid, ref, alt, _, _ in rows:
        out.write("%s\t%d\t%s\t%s\t%s\t.\tPASS\tAC=50;AN=100\n" % (contig, position, vid, ref, alt))
for form in ("split", "joined"):
    with open("%s/%s.vcf" % (work, form), "w") as out:
        out.write(head + '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n' + columns + "\tFORMAT\tperson\n")
        for _, position, contig, vid, ref, alt, count, single in rows:
            lines = [(alt, str(count // 2) if single else ("0/0", "0/1", "1/1")[count])]
            if vid in special:
                _, other, first, second, joined, _ = special[vid]
                lines = [(other, first), (alt, second)] if form == "split" else [(other + "," + alt, joined)]
            for allele, gt in lines:
                out.write("%s\t%d\t%s\t%s\t%s\t.\tPASS\t.\tGT\t%s\n" % (contig, position, vid, ref, allele, gt))
for form, panel in (("split", True), ("joined", True), ("split", False)):
    for number, _, first, second, _, want in special.values():
        out = "%s/%s%d%s" % (work, form, number, "p" if panel else "")
        command = [gnomon, "score", "%s/case%d.txt" % (work, number), "%s/%s.vcf" % (work, form), "--emit-components", "--out", out]
        command += ["--panel", work + "/panel.vcf"] if panel else []
        run = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
        what = "%-6s %-10s case %d (%s, %s)" % (form, "--panel" if panel else "no panel", number, first, second)
        if run.returncode:
            print(what, "exit", run.returncode, "|", " ".join(run.stdout.split())[-400:])
            continue
        lines = [line.rstrip("\n").split("\t") for line in open(out + ".sscore")]
        row = dict(zip(next(l for l in lines if l[0] == "#IID"), lines[-1]))
        got, missing = float(row["case%d_SUM" % number]), row["case%d_MISSING_CT" % number]
        verdict = "right" if got == want else "missing" if missing != "0" else "WRONG"
        print(what, "sum", got, "want", want, "missing", missing, verdict)
for name in ("split",):
    for folder, _, files in os.walk(work):
        for file in files:
            if file.endswith(".bim") and "/" + name + "." in folder + "/":
                places = {"%s:%d" % (r[2], r[1]) for r in rows if r[3] in special}
                print("rows at the three sites after the conversion:", [line.split() for line in open(os.path.join(folder, file))
                                                                          if "%s:%s" % (line.split()[0].replace("chr", ""), line.split()[3]) in places])
PYSPLIT
env HOME=$K/home XDG_CACHE_HOME=$K/home/.cache python3 $O/split_job.py $O/bin/gnomon $K/sites.tsv $O/f/male.truth.tsv $K/home/.gnomon/refs/GRCh38_reference.fa $O/split 2>&1 | cut -c1-900
echo "=== a VCF in plain gzip"
gzip -c $O/split/joined.vcf > $O/split/plaingz.vcf.gz
env HOME=$K/home $O/bin/gnomon sex $O/split/plaingz.vcf.gz > $O/gz.out 2> $O/gz.log; echo "sex exit $?"; tail -2 $O/gz.log | cut -c1-300; cut -f1,3- $(cat $O/gz.out | tail -1) 2>/dev/null | tail -1
env HOME=$K/home $O/bin/gnomon sex $O/split/joined.vcf --out $O/split/text > /dev/null 2>&1; echo "sex of the text exit $?"
env HOME=$K/home $O/bin/gnomon score $O/split/case1.txt $O/split/plaingz.vcf.gz --out $O/split/gz > /dev/null 2>&1; echo "score exit $?"
echo "=== help of both builds"; mkdir -p $O/before
curl -sSfL --retry 5 https://github.com/SauersML/gnomon/releases/download/main-f3eb8ce5dce88ff0b387ed2745c03717ff957d03/gnomon-linux-x64.tar.gz | tar xzf - -C $O/before; mv $O/before/gnomon-linux-x64 $O/before/gnomon
for c in score project all fit train infer sex terms model-keys correctability; do
  for p in before bin; do $O/$p/gnomon $c --help 2>/dev/null | grep -oE '(^|[ ,])--[a-zA-Z_-]+' | tr -d ' ,' | sort -u > $O/$p.$c; done
  echo "$c: gone $(comm -23 $O/before.$c $O/bin.$c | tr '\n' ' ')| new $(comm -13 $O/before.$c $O/bin.$c | tr '\n' ' ')"
done
echo "=== consumer files scored by both releases"
for f in male_plus female_plus male_mixed male_minus male_chr22minus male_23andme female_23andme export_real; do
  for p in before bin; do mkdir -p $O/cmp/$f/$p; cp $O/f/$f.txt $O/cmp/$f/$p/person.txt; done
  for s in $K/PGS*_hmPOS_GRCh38.txt.gz; do n=$(basename $s | cut -d_ -f1); c=
    for p in before bin; do
      env HOME=$K/home XDG_CACHE_HOME=$K/home/.cache $O/$p/gnomon score $s $O/cmp/$f/$p/person.txt --out $O/cmp/$f/$p.$n > $O/cmp/$f/$p.$n.log 2>&1; c="$c $?"; done
    echo "BOTH $f $n exit$c: $(python3 benches/parity.py --compare $O/cmp/$f/before.$n.sscore $O/cmp/$f/bin.$n.sscore 2>&1 | tail -1 | cut -c1-300)"
  done; done
echo "=== VCFs scored by both releases, with and without a panel"
for f in joined split; do for w in "" "--panel $O/split/panel.vcf" "--build 38"; do for s in $K/PGS*_hmPOS_GRCh38.txt.gz; do n=$(basename $s | cut -d_ -f1); c=; t=${w%% *}
  for p in before bin; do mkdir -p $O/cmp/v/$p; cp $O/split/$f.vcf $O/cmp/v/$p/$f.vcf
    env HOME=$K/home XDG_CACHE_HOME=$K/home/.cache $O/$p/gnomon score $s $O/cmp/v/$p/$f.vcf $w --out $O/cmp/v/$p.$f.$n$t > $O/cmp/v/$p.$f.$n$t.log 2>&1; c="$c $?"; done
  echo "BOTH $f.vcf ${w%% *} $n exit$c: $(python3 benches/parity.py --compare $O/cmp/v/before.$f.$n$t.sscore $O/cmp/v/bin.$f.$n$t.sscore 2>&1 | tail -1 | cut -c1-300)"
done; done; done
du -sh $K
)
echo "=== array check exit $?; GATE exit $GATE"
exit $GATE
