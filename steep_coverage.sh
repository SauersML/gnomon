# Decides: which 95 % limits of `train` are right where two versions differ, those of f3eb8ce5 or those of 8040be56.
# The version whose limits hold the true risk in 95 % of cases stays; if it is the older one, the newer needs a repair.
set -uo pipefail
B=${TMPDIR:-/tmp}/coverage; mkdir -p $B/old $B/new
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
cd $B
cat > coverage.py <<'PY'
"""How often the 95 % interval of a trained model holds the true risk, for two programs on the same simulated tables.

The table is that of the harness's train/skewed: 64 people whose skewed scores run from -3 to 8, and a risk that rises
with the score. There the cases came from a fixed wave, so the true risk was unknown; here each person's case is drawn
from the risk itself. `coverage.py OLD NEW MINUTES`
"""
import collections, concurrent.futures, math, os, queue, random, statistics, subprocess, sys, time

programs = {"f3eb8ce5": sys.argv[1], "8040be56": sys.argv[2]}
ends = time.time() + 60 * float(sys.argv[3])
Z = 1.959964
wave = [1.3 * math.sin(i * 2.3) for i in range(64)]
fixed = [math.exp((i + 0.5) / 64 * 2.5) - 4.0 for i in range(64)]
signal = [0.6 * x + w for x, w in zip(fixed, wave)]
middle, noise = sorted(signal)[32], statistics.pstdev(wave)
true_index = lambda x: (0.6 * x - middle) / noise
phi = lambda z: 0.5 * math.erfc(-z / math.sqrt(2))

def table(people, seed):
    """Scores, sexes and cases. Seed 0 with 64 people is the harness's own table."""
    if people == 64 and seed == 0:
        return fixed, [i % 2 for i in range(64)], [int(s > middle) for s in signal]
    rng = random.Random("%d %d" % (people, seed))
    x = fixed if people == 64 else [math.exp(2.5 * rng.random()) - 4.0 for _ in range(people)]
    return x, [i % 2 for i in range(people)], [int(rng.random() < phi(true_index(v))) for v in x]

processors = queue.Queue()
for processor in sorted(os.sched_getaffinity(0)):
    processors.put(processor)

def run(job):
    people, seed, name = job
    if time.time() > ends:
        return job, None, "no time left", 0.0
    folder = "fits/%d-%d-%s" % (people, seed, name); os.makedirs(folder)
    x, sex, case = table(people, seed)
    with open(folder + "/t.tsv", "w") as out:
        out.write("phenotype\tscore\tsex\n" + "".join("%d\t%r\t%d\n" % row for row in zip(case, x, sex)))
    with open(folder + "/p.tsv", "w") as out:
        out.write("sample_id\tscore\tsex\n" + "".join("T%d\t%r\t%d\n" % (i, v, s) for i, (v, s) in enumerate(zip(x, sex))))
    processor = processors.get(); began = time.time()
    try:
        for words in (["train", "t.tsv", "--num-pcs", "0"], ["infer", "p.tsv", "--model", "model.json"]):
            done = subprocess.run([programs[name]] + words, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                                  timeout=900, env=dict(os.environ, RAYON_NUM_THREADS="1"), preexec_fn=lambda: os.sched_setaffinity(0, {processor}))
            if done.returncode:
                return job, None, words[0] + ": " + " ".join(done.stdout.split())[-260:], time.time() - began
    except subprocess.TimeoutExpired:
        return job, None, "over 900 s", time.time() - began
    finally:
        processors.put(processor)
    lines = [line.rstrip("\n").split("\t") for line in open(folder + "/predictions.tsv")]
    at = {c: i for i, c in enumerate(lines[0])}
    rows = [[float(r[at[c]]) for c in ("probit_index", "standard_error_probit_index", "prediction", "probability_lower_95", "probability_upper_95")] for r in lines[1:]]
    return job, (x, rows), "", time.time() - began

# Five tables of 64 people, then one of 500, so that both have an answer when the time ends.
jobs = [(people, seed, name) for turn in range(20) for people, seed in [(64, 5 * turn + i) for i in range(5)] + [(500, turn)] for name in programs]
got, failed, seconds = {}, collections.defaultdict(list), collections.defaultdict(list)
with concurrent.futures.ThreadPoolExecutor(processors.qsize()) as pool:
    for job, result, why, took in pool.map(run, jobs):
        if took:
            seconds[job[0], job[2]].append(took)
        if result:
            got[job] = result
        else:
            failed[job[0], job[2]].append((job[1], why))

def told(people, name, seeds):
    """Shares over tables; the error is that of a mean of tables, since the people of one table share its fit."""
    each = collections.defaultdict(list)
    for seed in seeds:
        x, rows = got[people, seed, name]
        order = sorted(range(people), key=x.__getitem__)
        third = {i: 3 * place // people for place, i in enumerate(order)}
        cell = collections.defaultdict(list)
        for i, (index, se, risk, low, high) in enumerate(rows):
            true = true_index(x[i])
            above, below = index - Z * se <= true, true <= index + Z * se
            cell["interval holds the truth"].append(above and below)
            cell["lower limit is under the truth"].append(above)
            cell["upper limit is over the truth"].append(below)
            cell["interval, " + ("lowest", "middle", "highest")[third[i]] + " third of the scores"].append(above and below)
            cell["width of the interval"].append(high - low)
            cell["standard error of the index"].append(se)
            cell["error of the index, squared"].append((index - true) ** 2)
            cell["error of the risk, squared"].append((risk - phi(true)) ** 2)
        for what, values in cell.items():
            each[what].append(sum(values) / len(values))
    for what, values in each.items():
        error = statistics.pstdev(values) / math.sqrt(len(values))
        print("  %-46s %.4f +- %.4f" % (what, statistics.mean(values), error))

for people in (64, 500):
    print("=== %d people" % people)
    for name in programs:
        took, bad = seconds[people, name], [f for f in failed[people, name] if f[1] != "no time left"]
        skipped = len(failed[people, name]) - len(bad)
        print("%s: %d fits, %d failed, %d not started; seconds median %.1f, longest %.1f" % (
            name, sum(j[0] == people and j[2] == name for j in got), len(bad), skipped, statistics.median(took or [0]), max(took or [0])))
        for seed, why in bad[:5]:
            print("  failed", seed, why)
    first = 1 if people == 64 else 0
    both = [seed for seed in range(first, 101) if all((people, seed, name) in got for name in programs)]
    print("tables that both fitted:", len(both), "(target: interval 0.95, each limit alone 0.975)")
    for name in programs:
        if both:
            print(name); told(people, name, both)
        alone = [seed for seed in range(first, 101) if (people, seed, name) in got]
        if len(alone) > len(both):
            print(name, "on all", len(alone), "tables it fitted"); told(people, name, alone)
print("=== the harness's own table: score, true risk if the wave were noise, then risk and limits of each program")
if all((64, 0, name) in got for name in programs):
    for i in range(0, 64, 7):
        print("%7.3f %.4f  " % (fixed[i], phi(true_index(fixed[i]))) + "  ".join("%s %.4f [%.3g, %.4f]" % ((name,) + tuple(got[64, 0, name][1][i][2:])) for name in programs))
print("=== coverage finished")
PY
python3 coverage.py $B/old/gnomon $B/new/gnomon ${MINUTES:-24}
echo "coverage: exit $?"
