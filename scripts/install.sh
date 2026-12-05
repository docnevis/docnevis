#!/bin/sh
# Installs DocNevis as one program, on Linux and macOS, with nothing else to install:
#
#   curl -LsSf https://github.com/docnevis/docnevis/releases/latest/download/install.sh | sh
#
# DOCNEVIS_VERSION=0.1.0 picks a release (default: the latest); DOCNEVIS_INSTALL_DIR the folder
# (default: ~/.local/bin). Running it again updates DocNevis.
set -eu

repo="docnevis/docnevis"
version="${DOCNEVIS_VERSION:-latest}"
dir="${DOCNEVIS_INSTALL_DIR:-$HOME/.local/bin}"

fail() {
    echo "docnevis install: $1" >&2
    exit 1
}

case "$(uname -s)" in
    Linux) os="unknown-linux-gnu" ;;
    Darwin) os="apple-darwin" ;;
    *) fail "no ready-made program for $(uname -s). Install with pipx or uv instead: https://github.com/$repo/blob/main/docs/getting-started.md" ;;
esac
case "$(uname -m)" in
    x86_64 | amd64) arch="x86_64" ;;
    arm64 | aarch64) arch="aarch64" ;;
    *) fail "no ready-made program for $(uname -m) processors. Install with pipx or uv instead: https://github.com/$repo/blob/main/docs/getting-started.md" ;;
esac
if [ "$os" = "unknown-linux-gnu" ] && ldd --version 2>&1 | grep -qi musl; then
    fail "the ready-made program needs glibc (this looks like Alpine or another musl system). Install with pipx or uv instead."
fi
target="$arch-$os"
name="docnevis-$target"

if [ -n "${DOCNEVIS_DOWNLOAD_URL:-}" ]; then
    base="$DOCNEVIS_DOWNLOAD_URL" # a mirror, or a local folder (file://) for testing
elif [ "$version" = "latest" ]; then
    base="https://github.com/$repo/releases/latest/download"
else
    base="https://github.com/$repo/releases/download/v${version#v}"
fi

download() {
    if command -v curl > /dev/null 2>&1; then
        curl -fsSL "$1" -o "$2" || fail "could not download $1"
    elif command -v wget > /dev/null 2>&1; then
        wget -q "$1" -O "$2" || fail "could not download $1"
    else
        fail "needs curl or wget to download DocNevis."
    fi
}

sha256() {
    if command -v sha256sum > /dev/null 2>&1; then
        sha256sum "$1" | cut -d ' ' -f 1
    else
        shasum -a 256 "$1" | cut -d ' ' -f 1
    fi
}

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT INT TERM

echo "Downloading $name..."
download "$base/$name" "$tmp/docnevis"
download "$base/SHA256SUMS" "$tmp/SHA256SUMS"
expected="$(grep " $name\$" "$tmp/SHA256SUMS" | cut -d ' ' -f 1)"
[ -n "$expected" ] || fail "SHA256SUMS lists no $name."
actual="$(sha256 "$tmp/docnevis")"
[ "$actual" = "$expected" ] || fail "$name does not match its published checksum (got $actual, expected $expected)."

mkdir -p "$dir"
if [ -x "$dir/docnevis" ]; then
    # The earlier version unpacked itself on its first run; free that space.
    "$dir/docnevis" self remove > /dev/null 2>&1 || true
    "$dir/docnevis" self cache dist --remove > /dev/null 2>&1 || true
fi
chmod +x "$tmp/docnevis"
mv "$tmp/docnevis" "$dir/docnevis"

echo "Installed $("$dir/docnevis" --version) to $dir/docnevis"
case ":$PATH:" in
    *":$dir:"*) ;;
    *) echo "Add $dir to your PATH to run it as \`docnevis\` (for example in ~/.profile: export PATH=\"$dir:\$PATH\")." ;;
esac
