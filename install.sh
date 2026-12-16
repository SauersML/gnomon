#!/usr/bin/env bash
# Installs a published gnomon binary.
#
#   curl -fsSL https://raw.githubusercontent.com/SauersML/gnomon/main/install.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/SauersML/gnomon/main/install.sh | bash -s -- --release main-<sha>
#
# Nothing on the system changes until the archive has matched the SHA-256 that
# GitHub publishes for it and the binary inside has run. The binary is then
# renamed over the installed one, so an interrupted or failed run leaves the
# previous installation working. Everything runs from main(), called on the last
# line, so a truncated download of this script does nothing.
set -euo pipefail

REPO="SauersML/gnomon"
API="https://api.github.com/repos/${REPO}/releases"

usage() {
    cat <<'EOF'
Usage: install.sh [--release TAG] [--dir DIR] [--binary NAME] [--no-modify-path]

  --release TAG       Install exactly this release, for example main-<40-digit commit>.
                      Default: the newest release that has a binary for this machine.
  --dir DIR           Install into DIR. Default: ~/.local/bin (~/bin on Windows).
  --binary NAME       Install under another published name: gnomon (default), gnomon-score,
                      gnomon-map, gnomon-terms or gnomon-calibrate.
  --no-modify-path    Never edit a shell startup file; print the line to add instead.
  -h, --help          Show this help.

Environment:
  GNOMON_INSTALL_MAIN_SHA    Same as --release main-<value>.
  GITHUB_TOKEN or GH_TOKEN   Used for the GitHub API request, which is rate limited without one.

Exit status: 0 installed; 1 nothing was installed or changed; 2 bad usage.
EOF
}

say() { printf '%s\n' "$*" >&2; }
die() { printf 'install.sh: %s\n' "$*" >&2; exit 1; }
bad_usage() { printf 'install.sh: %s\n\n' "$*" >&2; usage >&2; exit 2; }

need() { command -v "$1" >/dev/null 2>&1 || die "'$1' is required but was not found."; }

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum < "$1" | cut -d ' ' -f 1
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 < "$1" | cut -d ' ' -f 1
    elif command -v openssl >/dev/null 2>&1; then
        openssl dgst -sha256 -r < "$1" | cut -d ' ' -f 1
    else
        die "no SHA-256 tool found (sha256sum, shasum or openssl), so the download cannot be verified."
    fi
}

# The token goes through a pipe, not an argument that other users could list.
api_get() {
    local token="${GITHUB_TOKEN:-${GH_TOKEN:-}}"
    { [ -z "$token" ] || printf 'header = "Authorization: Bearer %s"\n' "$token"; } |
        curl --config - -fsSL --proto '=https' --retry 5 --retry-delay 2 \
            --connect-timeout 10 --max-time 60 -H 'Accept: application/vnd.github+json' "$1"
}

# Reads release JSON and prints "tag asset sha256 url" for the first release that
# has one of the wanted assets, preferring the assets in the order given. It reads to
# the end: leaving early would kill `tr` with SIGPIPE, which pipefail reports.
select_asset() {
    tr -d '\r' | tr ',' '\n' | awk -F '"' -v wanted="$*" '
        BEGIN { count = split(wanted, names, " "); best = count + 1 }
        done { next }
        $2 == "tag_name" { if (best <= count) { done = 1; next } tag = $4 }
        $2 == "name" { name = $4 }
        $2 == "digest" { digest = $4 }
        $2 == "browser_download_url" {
            for (i = 1; i < best; i++) if (name == names[i]) { best = i; found = tag " " name " " (digest == "" ? "none" : digest) " " $4 }
            digest = ""
        }
        END { if (best <= count) print found }'
}

# Release assets for this machine, best first.
platform_assets() {
    local name="$1" os arch flags flag
    os="$(uname -s | tr '[:upper:]' '[:lower:]')"
    arch="$(uname -m | tr '[:upper:]' '[:lower:]')"
    case "$os" in
        mingw*|msys*|cygwin*)
            # Git Bash often runs emulated on ARM and then reports x86_64.
            case "${PROCESSOR_ARCHITECTURE:-} ${PROCESSOR_ARCHITEW6432:-} $os" in
                *ARM64*|*arm64*) arch=arm64 ;;
            esac
            os=windows ;;
    esac
    case "$os/$arch" in
        linux/x86_64)
            flags=" $(grep -m 1 '^flags' /proc/cpuinfo 2>/dev/null || true) "
            flags="${flags/ abm / lzcnt }"
            for flag in avx avx2 fma bmi1 bmi2 movbe xsave lzcnt; do
                case "$flags" in *" $flag "*) ;; *) flags="" ;; esac
            done
            [ -z "$flags" ] || echo "${name}-linux-x64-v3.tar.gz"
            echo "${name}-linux-x64.tar.gz" ;;
        linux/aarch64|linux/arm64) echo "${name}-linux-arm64.tar.gz" ;;
        darwin/x86_64) echo "${name}-macos-intel.tar.gz" ;;
        darwin/arm64) echo "${name}-macos-arm64.tar.gz" ;;
        windows/x86_64) echo "${name}-windows-x64.zip" ;;
        windows/arm64|windows/aarch64) echo "${name}-windows-arm64.zip" ;;
        *) die "no binary is published for ${os}/${arch}. Build from source: https://github.com/${REPO}#build-from-source" ;;
    esac
}

# Adds the install directory to PATH in the login shell's startup file, or prints
# the line to add.
offer_path() {
    local dir="$1" modify="$2" rc="" line
    case ":$PATH:" in *":$dir:"*) return 0 ;; esac
    line="export PATH=\"$dir:\$PATH\""
    case "$(basename "${SHELL:-}")" in
        zsh) rc="${ZDOTDIR:-$HOME}/.zshrc" ;;
        bash) rc="$HOME/.bashrc" ;;
    esac
    if [ "$modify" = yes ] && [ -n "$rc" ]; then
        if ! grep -Fqs "$line" "$rc"; then
            printf '\n# gnomon\n%s\n' "$line" >> "$rc" || { say "Could not edit $rc. Add this line yourself: $line"; return 0; }
        fi
        say "$dir is on PATH through $rc. Open a new terminal, or run: source $rc"
    else
        say "$dir is not on PATH. Add this line to your shell startup file: $line"
    fi
}

main() {
    local release="" dir="" name=gnomon modify_path=yes
    [ -z "${GNOMON_INSTALL_MAIN_SHA:-}" ] || release="main-${GNOMON_INSTALL_MAIN_SHA}"
    while [ $# -gt 0 ]; do
        case "$1" in
            --release|--dir|--binary)
                [ $# -ge 2 ] && [ -n "$2" ] || bad_usage "$1 needs a value."
                case "$1" in --release) release="$2" ;; --dir) dir="$2" ;; --binary) name="gnomon-${2#gnomon-}" ;; esac
                shift 2 ;;
            --no-modify-path) modify_path=no; shift ;;
            -h|--help) usage; exit 0 ;;
            *) bad_usage "unknown argument '$1'." ;;
        esac
    done
    case "$name" in
        gnomon|gnomon-score|gnomon-map|gnomon-terms|gnomon-calibrate) ;;
        gnomon-gnomon) name=gnomon ;;
        *) bad_usage "no binary named '${name#gnomon-}' is published." ;;
    esac
    case "$release" in *[!A-Za-z0-9._-]*) bad_usage "'$release' is not a release tag." ;; esac

    need curl; need awk; need tr; need mktemp
    local assets wanted=()
    assets="$(platform_assets "$name")"
    while IFS= read -r asset; do wanted+=("$asset"); done <<< "$assets"
    case "$assets" in *.zip) need unzip ;; *) need tar ;; esac

    local url="${API}?per_page=20" json picked
    [ -z "$release" ] || url="${API}/tags/${release}"
    json="$(api_get "$url")" ||
        die "could not read ${url}. ${release:+Check that the release exists. }If this is GitHub's rate limit, set GITHUB_TOKEN and retry."
    picked="$(select_asset "${wanted[@]}" <<< "$json")"
    [ -n "$picked" ] ||
        die "found no ${wanted[*]} in ${release:-the 20 newest releases}. See https://github.com/${REPO}/releases"
    local tag asset digest download
    read -r tag asset digest download <<< "$picked"
    case "$digest" in
        sha256:????????????????????????????????????????????????????????????????) ;;
        *) die "GitHub publishes no SHA-256 for ${asset} in ${tag}, so it cannot be verified. Choose a newer --release." ;;
    esac
    case "$download" in
        "https://github.com/${REPO}/releases/download/${tag}/"*) ;;
        *) die "unexpected download location for ${asset}: ${download}" ;;
    esac

    WORK="$(mktemp -d)"
    STAGED=""
    trap 'rm -rf "$WORK"; [ -z "$STAGED" ] || rm -f "$STAGED"' EXIT
    say "Downloading ${asset} from release ${tag}"
    curl -fsSL --proto '=https' --retry 5 --retry-delay 3 --connect-timeout 10 --max-time 900 \
        -o "${WORK}/archive" "$download" || die "the download failed; nothing was installed."
    local actual
    actual="$(sha256_of "${WORK}/archive")"
    [ "$actual" = "${digest#sha256:}" ] ||
        die "SHA-256 mismatch for ${asset}: expected ${digest#sha256:}, got ${actual}. Nothing was installed; retry, and report it if it repeats."
    say "SHA-256 verified: ${actual}"

    # Only the one expected file is extracted.
    local member exe=""
    case "$asset" in
        *.zip) exe=.exe; member="${asset%.zip}.exe"
            unzip -q "${WORK}/archive" "$member" -d "$WORK" || die "${asset} does not contain ${member}." ;;
        *) member="${asset%.tar.gz}"
            tar -xzf "${WORK}/archive" -C "$WORK" "$member" || die "${asset} does not contain ${member}." ;;
    esac
    chmod +x "${WORK}/${member}"
    local complaint
    complaint="$("${WORK}/${member}" --help 2>&1 >/dev/null)" ||
        die "the ${tag} binary does not run on this machine; nothing was installed. ${complaint}"

    if [ -z "$dir" ]; then
        dir="$HOME/.local/bin"
        [ -z "$exe" ] || dir="$HOME/bin"
    fi
    mkdir -p "$dir" || die "could not create ${dir}; choose another with --dir."
    dir="$(cd "$dir" && pwd)"
    local target="${dir}/${name}${exe}"
    # Staged beside the target, so the final step is one rename.
    STAGED="${dir}/.${name}.install.$$"
    cp "${WORK}/${member}" "$STAGED" || die "could not write to ${dir}; choose another with --dir."
    chmod 755 "$STAGED"
    mv -f "$STAGED" "$target" || die "could not replace ${target}; is it running?"
    STAGED=""
    say "Installed ${target} (${tag})"

    offer_path "$dir" "$modify_path"
    local found
    found="$(command -v "$name" || true)"
    if [ -n "$found" ] && ! [ "$found" -ef "$target" ] && ! [ "${found}${exe}" -ef "$target" ]; then
        say "Warning: '${name}' currently runs ${found}, not the new ${target}. Remove it, or put ${dir} first in PATH."
    fi
}

main "$@"
