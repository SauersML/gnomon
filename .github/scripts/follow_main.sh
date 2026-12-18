#!/usr/bin/env bash
# follow_main.sh once     checks that the commit that is checked out compiles
# follow_main.sh follow   goes on to the newest main each time it has moved, and tests it behind that
# A commit that is broken is a verdict about that commit, not a failure of this script.
set -uo pipefail

quiet=1200                   # seconds without a new commit after which the machine is given back
between=1200                 # seconds between the starts of two test runs, at least
last=19000                   # seconds after which nothing new is begun: a job may take six hours
tested=$RUNNER_TEMP/tested   # a second working copy, so that the tests keep the commit they began with
code=(Cargo.toml Cargo.lock rust-toolchain.toml .cargo .config cli terms tests benches data/testdata
  shared score calibrate map python/native ':!*.md')

mark() { # NAME COMMIT EXIT-CODE LOG: writes the verdict onto the commit
  local conclusion=failure
  [ "$3" -ne 0 ] || conclusion=success
  # What the compiler calls an error, each once, or the tests that failed and what they said.
  python3 - "$4" > "$4.errors" <<'PY'
import re, sys
text = re.sub(r"\x1b\[[0-9;]*m", "", open(sys.argv[1], errors="replace").read())
starts = r"(?:error|warning)(?:\[|:)|\s*(?:Checking|Compiling|Finished|PASS|FAIL|TIMEOUT|SIGABRT|Summary) "
blocks = re.split(rf"\n(?={starts})", text)
wanted = [b.strip() for b in blocks if re.match(r"error|\s*(?:FAIL|TIMEOUT|SIGABRT|Summary) ", b)]
print("\n".join(dict.fromkeys(wanted))[:60000])
PY
  jq -n --arg name "$1" --arg sha "$2" --arg conclusion "$conclusion" --rawfile text "$4.errors" \
    --arg url "$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID" \
    '{name: $name, head_sha: $sha, status: "completed", conclusion: $conclusion, details_url: $url,
      output: {title: "\($name): \($conclusion)", summary: $sha, text: $text}}' |
    gh api "repos/$GITHUB_REPOSITORY/check-runs" --input - --jq '"\(.name) \(.conclusion) \(.head_sha)"'
}

check() { # the commit that is checked out; its exit code is the compiler's
  local code
  # `--locked` refuses a Cargo.lock that the manifests have drifted from.
  cargo check --locked --workspace --all-targets --keep-going 2>&1 | tee "$RUNNER_TEMP/check.log"
  code=${PIPESTATUS[0]}
  mark compiles "$(git rev-parse HEAD)" "$code" "$RUNNER_TEMP/check.log"
  return "$code"
}

run_tests() { # COMMIT, in the second working copy and with the build directory of the first
  local log=$RUNNER_TEMP/tests.log
  (cd "$tested" && CARGO_TARGET_DIR=$GITHUB_WORKSPACE/target nice cargo nextest run --locked --profile ci --release) > "$log" 2>&1
  mark tests "$1" $? "$log"
}

if [ "${1:?once or follow}" = once ]; then
  check
  exit 0
fi

sha=$(git rev-parse HEAD)
git worktree add --quiet --detach "$tested" "$sha"
begun=-$between tests='' done_with='' moved=$SECONDS
# The step before has checked this commit; asking again takes a second and says whether it compiles.
cargo check --quiet --locked --workspace --all-targets > /dev/null 2>&1 && compiles=yes || compiles=no
while [ "$SECONDS" -lt "$last" ]; do
  if [ -n "$tests" ] && ! kill -0 "$tests" 2> /dev/null; then wait "$tests"; tests=''; fi
  newest=$(git ls-remote origin refs/heads/main | cut -f1)
  if [ -n "$newest" ] && [ "$newest" != "$sha" ] && git fetch --quiet --depth=1 origin "$newest" &&
    git checkout --quiet --force --detach "$newest"; then
    sha=$newest moved=$SECONDS
    check && compiles=yes || compiles=no
    continue
  fi
  if [ -z "$tests" ] && [ "$compiles" = yes ] && [ $((SECONDS - begun)) -ge "$between" ] &&
    { [ -z "$done_with" ] || ! git diff --quiet "$done_with" "$sha" -- "${code[@]}"; }; then
    git -C "$tested" checkout --quiet --force --detach "$sha"
    run_tests "$sha" &
    tests=$! begun=$SECONDS done_with=$sha
  fi
  [ -n "$tests" ] || [ $((SECONDS - moved)) -lt "$quiet" ] || break
  sleep 20
done
[ -z "$tests" ] || wait "$tests"
