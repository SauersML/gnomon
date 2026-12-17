set -uo pipefail
export TMPDIR=${TMPDIR:-$RUNNER_TEMP}; df -h $TMPDIR; free -g
B=$TMPDIR/refrows; mkdir -p $B/old $B/new $B/older $B/s; HERE=$PWD
U=https://github.com/SauersML/gnomon/releases/download
get() {
  curl -sSfL --retry 5 --retry-delay 10 -o $B/$1.tar.gz $U/main-$2/gnomon-linux-x64-v3.tar.gz || return 1
  echo "$3  $B/$1.tar.gz" | sha256sum -c - || return 1
  tar xzf $B/$1.tar.gz -C $B/$1 || return 1
  f=$(find $B/$1 -type f -name 'gnomon*' | head -1); [ -n "$f" ] || return 1
  [ "$f" = $B/$1/gnomon ] || mv "$f" $B/$1/gnomon
  chmod +x $B/$1/gnomon; echo "$1: $($B/$1/gnomon --version)"
}
get old f3eb8ce5dce88ff0b387ed2745c03717ff957d03 f38c09dc342dfa8abc441391d30aaafdc64445e50c303d10a493aa19e965584e || { echo "NOT RUN: old program"; exit 3; }
get new 8040be56f03c08c09b1e58b8c1cced15694db04a c51454a99f2396bd62162ca9dcce1fe944630692652c36ad17b4a2df5e762a4b || { echo "NOT RUN: new program"; exit 3; }
get older 8b8688d48d97803e55c585f07df2e06a139cd848 390b45abdebc5f886e63b4a99d9cb0a4438c06327af9fe5e5051e38cd3601a87 || echo "NOT RUN: older program"
P2=$(python3 -c "import sys; sys.path.insert(0,'benches'); import parity; print(parity.find_plink2(None))" | tail -1); echo "plink2: $P2"
cd $B
curl -sSfL --retry 5 "https://www.dropbox.com/s/j72j6uciq5zuzii/all_hg38.pgen.zst?dl=1" | zstd -dc > a.pgen &
curl -sSfL --retry 5 -o a.pvar.zst "https://www.dropbox.com/s/ngbo2xm5ojw9koy/all_hg38_noannot.pvar.zst?dl=1" &
curl -sSfL --retry 5 -o a.psam "https://www.dropbox.com/scl/fi/u5udzzaibgyvxzfnjcvjc/hg38_corrected.psam?rlkey=oecjnk4vmbhc8b1p202l0ih4x&dl=1" &
cat > choose.py <<'PY'
"""The first hundred scores of the PGS Catalog, by the SHA-256 of their id, with a GRCh38 file, both alleles and additive weights."""
import concurrent.futures, gzip, hashlib, http.client, time, urllib.error, urllib.request
base = "https://ftp.ebi.ac.uk/pub/databases/spot/pgs/"
def fetch(url):
    """The whole file, None if the server has none. A cut transfer goes on where it stopped."""
    got = b""
    for wait in (2, 5, 10, 20, 40, 60, 60, 60, 60, 60, 60, 0):
        headers = {"User-Agent": "python-urllib"}
        if got:
            headers["Range"] = "bytes=%d-" % len(got)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as answer:
                if answer.status != 206:
                    got = b""
                try:
                    while True:
                        piece = answer.read1(1 << 20)
                        if not piece:
                            break
                        got += piece
                finally:
                    size = answer.headers.get("Content-Range", "").rpartition("/")[2] or answer.headers.get("Content-Length")
            if size is None or len(got) == int(size):
                return got
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(wait)
    raise SystemExit("not loaded: " + url)
ids = [line for line in fetch(base + "pgs_scores_list.txt").decode().split() if line.startswith("PGS")]
ids.sort(key=lambda name: hashlib.sha256(name.encode()).hexdigest())
print(len(ids), "scores in the catalog")
taken, passed, places = [], [], set()
def files():
    where = lambda name: base + "scores/%s/ScoringFiles/Harmonized/%s_hmPOS_GRCh38.txt.gz" % (name, name)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        for start in range(0, len(ids), 12):
            some = ids[start:start + 12]
            yield from zip(some, pool.map(fetch, map(where, some)))
            print(start + len(some), "looked at,", len(taken), "taken", flush=True)
for name, packed in files():
    if len(taken) == 100:
        break
    if packed is None:
        passed.append(name + " no file"); continue
    text = gzip.decompress(packed).decode("utf-8", "replace")
    lines = [l for l in text.split("\n") if l and l[0] != "#"]
    head = lines[0].split("\t")
    if not {"effect_allele", "other_allele", "effect_weight", "hm_chr", "hm_pos"} <= set(head) or {"is_interaction", "is_haplotype", "is_diplotype", "is_dominant", "is_recessive", "inclusion_criteria", "dosage_0_weight"} & set(head):
        passed.append(name + " other columns"); continue
    chrom, pos = head.index("hm_chr"), head.index("hm_pos")
    for line in lines[1:]:
        cells = line.split("\t")
        if len(cells) > max(chrom, pos) and cells[pos].isdigit() and cells[chrom].isdigit():
            places.add((int(cells[chrom]), int(cells[pos])))
    open("s/%s.txt" % name, "w").write(text); taken.append(name)
print("taken", len(taken), " ".join(taken)); print("passed over", len(passed), "; ".join(passed))
with open("places.bed", "w") as out:
    for chrom, pos in sorted(places):
        out.write("%d\t%d\t%d\n" % (chrom, pos, pos))
print(len(places), "positions")
PY
python3 -I choose.py || exit 4
wait; ls -l a.*
df -h $TMPDIR
$P2 --pfile a vzs --allow-extra-chr --chr 1-22 --extract bed1 places.bed --make-pgen erase-phase --out raw --threads 4 --memory 11000 | tail -3 || exit 4
# Names of their own, and no record whose ALT is no sequence.
python3 -I - <<'PY'
import re
out = open("names.pvar", "w"); no = open("symbolic.txt", "w"); joined = count = 0
for line in open("raw.pvar"):
    if line[0] != "#":
        cells = line.rstrip("\n").split("\t"); cells[2] = "v%d" % count; count += 1
        joined += "," in cells[4]
        if not re.match("[ACGTN,]+$", cells[4]):
            no.write(cells[2] + "\n")
        line = "\t".join(cells) + "\n"
    out.write(line)
print(count, "records,", joined, "with more than one ALT")
PY
$P2 --pgen raw.pgen --pvar names.pvar --psam raw.psam --exclude symbolic.txt --make-bed --out panel --threads 4 --memory 11000 | tail -2 || exit 4
$P2 --pgen raw.pgen --pvar names.pvar --psam raw.psam --exclude symbolic.txt --make-pgen --out panel --threads 4 --memory 11000 | tail -2 || exit 4
cat > split.py <<'PY'
"""Rows that count the REF where the panel has several records at the place: how many, and a file of them for each score."""
import collections, glob, os, pickle
sites = collections.defaultdict(list)
for number, line in enumerate(l for l in open("panel.pvar") if l[0] != "#"):
    chrom, pos, _, ref, alt = line.rstrip("\n").split("\t")[:5]
    sites[chrom, pos].append((ref, alt, number))
os.mkdir("ref"); told = {}
for path in sorted(glob.glob("s/PGS*.txt")):
    name = os.path.basename(path)[:-4]
    comments, head, kept, rows, counts = [], None, [], [], collections.Counter()
    for line in open(path):
        if line[0] == "#":
            comments.append(line); continue
        cells = line.rstrip("\n").split("\t")
        if head is None:
            head = line; at = {c: i for i, c in enumerate(cells)}; continue
        cells += [""] * (len(at) - len(cells))
        here = sites.get((cells[at["hm_chr"]], cells[at["hm_pos"]]), [])
        effect, other = cells[at["effect_allele"]], cells[at["other_allele"]]
        weight = float(cells[at["effect_weight"]])
        counts["rows"] += 1; counts["weight"] += abs(weight)
        own = [n for ref, alt, n in here if {ref, alt} == {effect, other}]
        if len(own) != 1:
            counts["no record with the pair, or two"] += 1; continue
        counts["matched"] += 1
        if len(here) > 1:
            counts["several records"] += 1
            if [ref for ref, alt, n in here if n == own[0]] == [effect]:
                counts["REF, several records"] += 1; counts["REF weight"] += abs(weight)
                kept.append(line); rows.append((weight, own[0], [n for _, _, n in here], len({ref for ref, _, _ in here})))
    told[name] = counts, rows
    if kept:
        open("ref/%s.txt" % name, "w").write("".join(comments) + head + "".join(kept))
pickle.dump(told, open("told.pickle", "wb"))
total = sum((c for c, _ in told.values()), collections.Counter())
print({k: round(v, 3) for k, v in total.items() if "eight" not in k})
print("scores with such rows:", sum(bool(r) for _, r in told.values()), "of", len(told))
PY
python3 -I split.py || exit 5
for who in old new; do for what in s ref; do
  mkdir -p run/$who/$what
  if $B/$who/gnomon score $what panel.pgen --build 38 --emit-components --out run/$who/$what/r > run/$who/$what.log 2>&1; then
    echo "$who $what: all in one run"; continue
  fi
  echo "$who $what: refused together, so one by one: $(tail -1 run/$who/$what.log | cut -c1-300)"
  export B who what
  ls $what | sed 's/.txt$//' | xargs -P 2 -I NAME bash -c '$B/$who/gnomon score $what/NAME.txt panel.pgen --build 38 --emit-components --out run/$who/$what/NAME > run/$who/$what/NAME.log 2>&1 || echo "REFUSED $who $what NAME $(tail -1 run/$who/$what/NAME.log | cut -c1-200)"'
done; done
# The older release has no --out and leaves files beside its input.
mkdir -p older_run run/older/ref; cp -r ref older_ref; ln panel.pgen panel.pvar panel.psam older_run/
$B/older/gnomon score older_ref older_run/panel.pgen --build 38 --emit-components > run/older/ref.log 2>&1; echo "older ref: exit $?"; tail -1 run/older/ref.log
mv older_run/*.sscore run/older/ref/r.sscore
cat > table.py <<'PY'
import collections, glob, pickle, statistics
import numpy as np
told = pickle.load(open("told.pickle", "rb"))
n = sum(1 for _ in open("panel.fam")); m = sum(1 for _ in open("panel.bim"))
bed = np.memmap("panel.bed", np.uint8, "r", 3).reshape(m, -1)
table = np.array([[(2, np.nan, 1, 0)[b >> s & 3] for s in (0, 2, 4, 6)] for b in range(256)])
alt = lambda number: table[bed[number]].reshape(-1)[:n]
def read(pattern):
    found = {}
    for path in sorted(glob.glob(pattern)):
        found.update(one(path))
    return found
def one(path):
    head, rows = None, []
    for line in open(path):
        if line.startswith("#IID"):
            head = line.rstrip("\n").split("\t")
        elif line[0] != "#":
            rows.append(line.rstrip("\n").split("\t")[1:])
    values = np.array(rows, float)
    return {c[:-4]: values[:, i] for i, c in enumerate(head[1:]) if c.endswith("_SUM")}
got = {(who, what): read("run/%s/%s/*.sscore" % (who, what)) for who in ("old", "new") for what in ("s", "ref")}
for what in ("s", "ref"):
    a, b = got["old", what], got["new", what]
    both = sorted(set(a) & set(b))
    print("f3eb8ce5 and 8040be56, %s: %d and %d scores, %d in both; people whose sum differs: %d; largest difference %g" % (
        {"s": "all rows", "ref": "only rows for the REF at several records"}[what], len(a), len(b), len(both),
        sum(int((a[k] != b[k]).sum()) for k in both), max([np.abs(a[k] - b[k]).max() for k in both], default=float("nan"))))
    apart_sd = sorted(((np.abs(a[k] - b[k]).max() / a[k].std() if a[k].std() > 0 else np.abs(a[k] - b[k]).max(), k) for k in both), reverse=True)
    print("  in SD of the score: largest %s; scores over 1e-9 SD: %d, over 0.001 SD: %d" % (
        " ".join("%s:%.3g" % (k, d) for d, k in apart_sd[:5]), sum(d > 1e-9 for d, _ in apart_sd), sum(d > .001 for d, _ in apart_sd)))
    print("  only f3eb8ce5: %s; only 8040be56: %s" % (" ".join(sorted(set(a) - set(b))) or "none", " ".join(sorted(set(b) - set(a))) or "none"))
older = read("run/older/ref/*.sscore")
rows, apart = [], []
for name, (counts, some) in told.items():
    if not some or name not in got["new", "s"]:
        continue
    right, own = np.zeros(n), np.zeros(n)
    for weight, number, all_here, _ in some:
        copies = {k: alt(k) for k in all_here}
        left = 2 - sum(copies.values())
        known = ~np.isnan(left) & (left >= 0)
        right += np.where(known, weight * np.nan_to_num(left), 0)
        own += np.where(np.isnan(copies[number]), 0, weight * (2 - np.nan_to_num(copies[number])))
    whole = got["new", "s"][name]; sd = whole.std()
    miss = [np.abs(got[who, "ref"].get(name, np.full(n, np.nan)) - right).max() for who in ("old", "new")]
    gap = own - right
    if name in older:
        apart.append((np.abs(older[name] - own).max(), np.abs(older[name] - right).max()))
    rows.append((np.abs(gap - gap.mean()).max() / sd, gap.std() / sd, abs(gap.mean()) / sd, name, counts, miss, len(some)))
rows.sort(reverse=True, key=lambda r: r[:3])
print("rows for the REF at several records, counted from the calls: largest distance of f3eb8ce5 %g, of 8040be56 %g" % tuple(max(r[5][k] for r in rows) for k in (0, 1)))
print("8b8688d4 on these rows, %d scores: largest distance from two less the row's own ALT %g, from two less all ALTs %g" % (
    len(apart), max([a for a, _ in apart], default=float("nan")), max([b for _, b in apart], default=float("nan"))))
print("how far a score moves if such a row counts two less its own ALT only, in SD of the score over all people; %d scores" % len(rows))
for what, k in (("the person who moves most", 0), ("SD between people", 1), ("mean of all people", 2)):
    v = sorted(r[k] for r in rows)
    print("  %-26s median %.4g, highest tenth %.4g, largest %.4g; over 0.01 SD in %d, over 0.05 SD in %d" % (what, statistics.median(v), v[-1 - len(v) // 10], v[-1], sum(x > .01 for x in v), sum(x > .05 for x in v)))
share = [r[4]["REF, several records"] / r[4]["rows"] for r in rows] + [0] * (len(told) - len(rows))
heavy = [r[4]["REF weight"] / r[4]["weight"] for r in rows] + [0] * (len(told) - len(rows))
print("share of a score's rows: median %.4f, largest %.4f; of its absolute weight: median %.4f, largest %.4f" % (statistics.median(share), max(share), statistics.median(heavy), max(heavy)))
print("score rows such_rows share_of_weight moves_most between_people mean")
for r in rows[:25]:
    print(r[3], r[4]["rows"], r[6], "%.4f %.4f %.4f %.4f" % (r[4]["REF weight"] / r[4]["weight"], r[0], r[1], r[2]))
PY
python3 -m venv $B/py && $B/py/bin/pip -q install numpy && $B/py/bin/python table.py; echo "table: exit $?"
cd "$HERE"; echo "=== rows for the REF finished"
