"""Runs install.sh against a fake curl: python3 -I cli/tests/install.py install.sh

Nothing is downloaded, and only a temporary HOME is written.
"""

import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from types import SimpleNamespace

SCRIPT = Path(sys.argv[1]).read_text()
PLATFORMS = {
    ("Darwin", "arm64"): "macos-arm64",
    ("Darwin", "x86_64"): "macos-intel",
    ("Linux", "x86_64"): "linux-x64",
    ("Linux", "aarch64"): "linux-arm64",
}
NAME = "gnomon-" + PLATFORMS[platform.system(), platform.machine()]
DOWNLOADS = "https://github.com/SauersML/gnomon/releases/download"
OLD_BINARY = b"previous install\n"
INSTALLED = ".local/bin/gnomon"

FAKE_CURL = """#!/bin/sh
while [ $# -gt 0 ]; do
  case "$1" in -o) out="$2"; shift ;; https://*) url="$1" ;; esac
  shift
done
echo "$url" >> "$FIX/urls"
case "$url" in
  *api.github.com*) cat "$FIX/api.json" || exit 22 ;;
  *) cat "$FIX/archive" > "$out" || exit 22 ;;
esac
"""


def archive(body):
    """A .tar.gz with the one file a release archive holds, and its digest."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        member = tarfile.TarInfo(NAME)
        member.size, member.mode = len(body), 0o755
        tar.addfile(member, io.BytesIO(body))
    data = buffer.getvalue()
    return data, "sha256:" + hashlib.sha256(data).hexdigest()


def release(tag, **digests):
    """A release as the GitHub API describes it, with one asset per digest."""
    names = {"gnomon": f"{NAME}.tar.gz", "score": NAME.replace("-", "-score-", 1) + ".tar.gz"}
    assets = [
        {
            "name": names.get(key, key),
            "uploader": {"login": "bot"},
            "digest": digest,
            "browser_download_url": f"{DOWNLOADS}/{tag}/{names.get(key, key)}",
        }
        for key, digest in digests.items()
    ]
    body = 'text with "name": "gnomon", and commas'
    return {"tag_name": tag, "name": f"Release {tag}", "body": body, "assets": assets}


def install(bash, api, data, *args, script=SCRIPT, installed=None, indent=2, **env):
    with tempfile.TemporaryDirectory() as root:
        fix, home, path = (Path(root, name) for name in ("fix", "home", "bin"))
        for directory in (fix, home, path):
            directory.mkdir()
        if api is not None:
            (fix / "api.json").write_text(json.dumps(api, indent=indent))
        if data is not None:
            (fix / "archive").write_bytes(data)
        (path / "curl").write_text(FAKE_CURL)
        (path / "curl").chmod(0o755)
        target = home / INSTALLED
        if installed:
            target.parent.mkdir(parents=True)
            target.write_bytes(installed)
        env |= {"PATH": f"{path}:/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(home)}
        env |= {"FIX": str(fix), "SHELL": "/bin/zsh", "TMPDIR": root}
        run = subprocess.run(
            [bash, "-s", "--", *args], input=script, capture_output=True, text=True, env=env
        )
        urls = fix / "urls"
        return SimpleNamespace(
            code=run.returncode,
            stderr=run.stderr,
            files=sorted(str(f.relative_to(home)) for f in home.rglob("*") if f.is_file()),
            binary=target.read_bytes() if target.exists() else None,
            urls=urls.read_text().split() if urls.exists() else [],
            leftovers=sorted(set(os.listdir(root)) - {"fix", "home", "bin"}),
        )


def check(label, result, passed):
    if not passed:
        sys.exit(f"FAIL {label}: {vars(result)}")


def check_installs(bash):
    good = b'#!/bin/sh\n[ "$1" = --help ]\n'
    data, digest = archive(good)
    newest = release("main-abc", score="sha256:" + "0" * 64, gnomon=digest)
    older = release("main-old", gnomon="sha256:" + "1" * 64)
    models = release("models-v3", **{"model.json.zst": digest})

    for indent in (2, None):
        got = install(bash, [models, newest, older], data, indent=indent)
        wanted = f"{DOWNLOADS}/main-abc/{NAME}.tar.gz"
        done = got.code == 0 and got.binary == good and not got.leftovers
        check("newest release with a binary", got, done and got.urls[1] == wanted)
        check("PATH in the startup file", got, got.files == [INSTALLED, ".zshrc"])

    # Longer than a pipe holds, so a reader that stops early breaks the pipe.
    got = install(bash, [newest] + [older] * 2000, data)
    check("a long release list", got, got.code == 0 and got.binary == good)
    got = install(bash, [newest], data, "--no-modify-path", installed=OLD_BINARY)
    check("replaces the old one", got, got.binary == good and got.files == [INSTALLED])
    got = install(bash, newest, data, GNOMON_INSTALL_MAIN_SHA="abc")
    check("a pinned release", got, got.code == 0 and got.urls[0].endswith("/tags/main-abc"))


def check_refusals(bash):
    data, digest = archive(b"#!/bin/sh\n[ \"$1\" = --help ]\n")
    broken, broken_digest = archive(b"#!/bin/sh\necho 'illegal instruction' >&2; exit 1\n")
    newest = release("main-abc", gnomon=digest)
    models = release("models-v3", **{"model.json.zst": digest})

    for label, api, served, *args in [
        ("tampered archive", [newest], data + b"x"),
        ("truncated archive", [newest], data[:-9]),
        ("binary that does not run", [release("main-abc", gnomon=broken_digest)], broken),
        ("no digest", [release("main-abc", gnomon=None)], data),
        ("no binary in any release", [models], data),
        ("no binary in the pinned release", models, data, "--release", "models-v3"),
        ("API down", None, data),
        ("download down", [newest], None),
    ]:
        got = install(bash, api, served, *args, installed=OLD_BINARY)
        untouched = got.binary == OLD_BINARY and got.files == [INSTALLED] and not got.leftovers
        check(label, got, got.code == 1 and untouched and "install.sh: " in got.stderr)

    for args in (["--bogus"], ["--release"], ["--binary", "nope"], ["--release", "a/../b"]):
        got = install(bash, [newest], data, *args, installed=OLD_BINARY)
        check(f"usage {args}", got, got.code == 2 and got.binary == OLD_BINARY and not got.urls)

    cut = SCRIPT[: SCRIPT.rindex('main "$@"')]
    got = install(bash, [newest], data, script=cut)
    check("a truncated script", got, got.code == 0 and not got.files and not got.urls)


for shell in ("/bin/bash", "/opt/homebrew/bin/bash"):
    if os.path.exists(shell):
        check_installs(shell)
        check_refusals(shell)
        print(f"ok {shell}")
