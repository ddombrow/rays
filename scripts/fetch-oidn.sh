#!/usr/bin/env bash
# Download Intel Open Image Denoise (official prebuilt release) into
# third_party/, verifying its SHA-256. Needed to build rays.
set -euo pipefail

VERSION=2.5.1
NAME="oidn-${VERSION}.x86_64.linux"
SHA256=743c3e2aff8c220d5d70fe6cb970fb3d36f2702d2693c61d1d148e404cf37cd6
URL="https://github.com/RenderKit/oidn/releases/download/v${VERSION}/${NAME}.tar.gz"

root="$(cd "$(dirname "$0")/.." && pwd)"
dest="$root/third_party"
if [[ -f "$dest/$NAME/lib/libOpenImageDenoise.so" ]]; then
    exit 0  # already installed
fi
if [[ "$(uname -sm)" != "Linux x86_64" ]]; then
    echo "fetch-oidn.sh only handles Linux x86_64; install OIDN ${VERSION} and set OIDN_DIR" >&2
    exit 1
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
echo "downloading $URL"
curl -fsSL -o "$tmp/oidn.tar.gz" "$URL"
echo "$SHA256  $tmp/oidn.tar.gz" | sha256sum -c --quiet || { echo "checksum mismatch, aborting" >&2; exit 1; }
mkdir -p "$tmp/x"
tar -xzf "$tmp/oidn.tar.gz" -C "$tmp/x"
[[ -d "$tmp/x/$NAME/lib" ]] || { echo "unexpected archive layout" >&2; exit 1; }
mkdir -p "$dest"
mv "$tmp/x/$NAME" "$dest/"
echo "installed OIDN ${VERSION} to third_party/$NAME"
