"""Runs install.sh against a fake curl, so nothing is downloaded and only a temporary HOME is written."""
import hashlib, io, json, os, subprocess, sys, tarfile, tempfile, platform
script = os.path.abspath(sys.argv[1])
bashes = [b for b in ("/bin/bash", "/opt/homebrew/bin/bash", "/usr/bin/bash") if os.path.exists(b)]
suffix = {"Darwin": {"arm64": "macos-arm64", "x86_64": "macos-intel"}, "Linux": {"x86_64": "linux-x64", "aarch64": "linux-arm64"}}[platform.system()][platform.machine()]
FAKE = """#!/bin/sh
out=""; url=""
while [ $# -gt 0 ]; do case "$1" in -o) out="$2"; shift ;; https://*) url="$1" ;; esac; shift; done
echo "$url" >> "$FIX/urls"
cat > /dev/null < /dev/null
case "$url" in
  *api.github.com*) [ -f "$FIX/api.json" ] || { echo "curl: (22) 403" >&2; exit 22; }; cat "$FIX/api.json" ;;
  *) [ -f "$FIX/archive" ] || exit 22; cat "$FIX/archive" > "$out" ;;
esac
"""
def archive(member, body):
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w:gz") as t:
        i = tarfile.TarInfo(member); i.size = len(body); i.mode = 0o755; t.addfile(i, io.BytesIO(body))
    return b.getvalue()
def release(tag, assets, pretty):
    d = {"tag_name": tag, "name": "Release " + tag, "body": 'text with "name": "gnomon", commas', "assets": [
        {"url": "https://api.github.com/x", "name": n, "uploader": {"login": "bot"}, "size": 3, "digest": g,
         "browser_download_url": f"https://github.com/SauersML/gnomon/releases/download/{tag}/{n}"} for n, g in assets]}
    return d
def run(bash, api, arc, args=(), env=(), seed=None, pretty=True):
    with tempfile.TemporaryDirectory() as t:
        fix, home, bin_ = (os.path.join(t, d) for d in ("fix", "home", "bin"))
        for d in (fix, home, bin_): os.mkdir(d)
        if api is not None: open(f"{fix}/api.json", "w").write(json.dumps(api, indent=2 if pretty else None))
        if arc is not None: open(f"{fix}/archive", "wb").write(arc)
        open(f"{bin_}/curl", "w").write(FAKE); os.chmod(f"{bin_}/curl", 0o755)
        target = f"{home}/.local/bin/gnomon"
        if seed: os.makedirs(os.path.dirname(target)); open(target, "wb").write(seed)
        e = {"PATH": f"{bin_}:/usr/bin:/bin:/usr/sbin:/sbin", "HOME": home, "FIX": fix, "SHELL": "/bin/zsh", "TMPDIR": t, **dict(env)}
        p = subprocess.run([bash, "-s", "--", *args], stdin=open(script), capture_output=True, text=True, env=e)
        files = sorted(os.path.relpath(os.path.join(r, f), home) for r, _, fs in os.walk(home) for f in fs)
        body = open(target, "rb").read() if os.path.exists(target) else None
        urls = open(f"{fix}/urls").read().split() if os.path.exists(f"{fix}/urls") else []
        left = sorted(x for x in os.listdir(t) if x not in ("fix", "home", "bin"))
        return p, files, body, urls, left
good_body = b"#!/bin/sh\n[ \"$1\" = --help ]\n"; bad_body = b"#!/bin/sh\necho 'illegal instruction' >&2; exit 1\n"
name = f"gnomon-{suffix}"; good = archive(name, good_body); dig = "sha256:" + hashlib.sha256(good).hexdigest()
bad = archive(name, bad_body); bdig = "sha256:" + hashlib.sha256(bad).hexdigest()
ok = [(f"gnomon-score-{suffix}.tar.gz", "sha256:" + "0" * 64), (name + ".tar.gz", dig)]
models = release("models-v3", [("model.json.zst", dig)], True); main1 = release("main-abc", ok, True); main0 = release("main-old", [(name + ".tar.gz", "sha256:" + "1" * 64)], True)
old = b"previous install\n"; n = 0
def check(label, cond, p):
    global n; n += 1
    if not cond: print("FAIL", label, p.returncode, p.stdout, p.stderr); sys.exit(1)
for bash in bashes:
    for pretty in (True, False):
        p, f, b, u, left = run(bash, [models, main1, main0], good, pretty=pretty)
        check("newest release with a binary", p.returncode == 0 and b == good_body and u[1].endswith(f"main-abc/{name}.tar.gz") and ".zshrc" in f and not left, p)
    p, f, b, u, left = run(bash, [main1] + [main0] * 2000, good); check("a long release list", p.returncode == 0 and b == good_body, p)
    p, f, b, u, left = run(bash, [main1], good, ["--no-modify-path"], seed=old); check("replaces", p.returncode == 0 and b == good_body and f == [".local/bin/gnomon"], p)
    p, f, b, u, left = run(bash, main1, good, env=[("GNOMON_INSTALL_MAIN_SHA", "abc")]); check("pin", p.returncode == 0 and u[0].endswith("/tags/main-abc"), p)
    for label, api, arc, args in [("tampered archive", [main1], good + b"x", []), ("truncated archive", [main1], good[:-9], []), ("binary does not run", [release("main-abc", [(name + ".tar.gz", bdig)], True)], bad, []),
            ("no digest", [release("main-abc", [(name + ".tar.gz", None)], True)], good, []), ("no asset", [models], good, []), ("api down", None, good, []), ("download down", [main1], None, []), ("pin missing asset", models, good, ["--release", "models-v3"])]:
        p, f, b, u, left = run(bash, api, arc, args, seed=old); check(label, p.returncode == 1 and b == old and f == [".local/bin/gnomon"] and not left and p.stderr.startswith(("install.sh:", "Downloading", "curl")), p)
        if bash == bashes[0]: print(f"{label}: {p.stderr.strip().splitlines()[-1][:170]}")
    for args in (["--bogus"], ["--release"], ["--binary", "nope"], ["--release", "a/../b"]):
        p, f, b, u, left = run(bash, [main1], good, args, seed=old); check(str(args), p.returncode == 2 and b == old and not u, p)
    text = open(script).read(); cut = text[: text.rindex('main "$@"')]
    p = subprocess.run([bash, "-s"], input=cut, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"}); check("truncated script", p.returncode == 0 and not p.stderr, p)
print("ok", n, "checks in", bashes)
