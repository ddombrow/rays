# rays — scene language + path tracer
# Scenes can be given as a path (examples/studio.ray) or a bare example
# name (studio). Extra arguments are passed through to `rays`.

set shell := ["bash", "-euo", "pipefail", "-c"]

rays := "cargo run --release --quiet --"

# list recipes
default:
    @just --list --unsorted

# fetch build dependencies (Open Image Denoise, ~67 MB, checksum-verified)
setup:
    @./scripts/fetch-oidn.sh

# build the release binary
build: setup
    cargo build --release

# run the test suite (the CLI and the studio)
test: setup
    cargo test --release --workspace

# render a scene to PNG (e.g. `just render studio -s 512`)
render scene *args: setup
    @f="$(just _resolve '{{scene}}')"; {{rays}} render "$f" {{args}}

# quick low-quality render: half size, 16 samples
preview scene *args: setup setup
    @f="$(just _resolve '{{scene}}')"; {{rays}} render "$f" --preview {{args}}

# interactive preview window; reloads when the file is saved (R: reset camera, C: print camera)
view scene: setup
    @f="$(just _resolve '{{scene}}')"; {{rays}} view "$f"

# render one frame of the preview window to a PNG
snapshot scene out="": setup
    @f="$(just _resolve '{{scene}}')"; o="{{out}}"; o="${o:-${f%.*}.view.png}"; {{rays}} view "$f" --screenshot "$o"

# render, then open the image
open scene *args:
    #!/usr/bin/env bash
    set -euo pipefail
    f="$(just _resolve '{{scene}}')"
    out="${f%.*}.png"
    {{rays}} render "$f" -o "$out" {{args}}
    xdg-open "$out" >/dev/null 2>&1 &

# Listens on 127.0.0.1:3000; set HOST and PORT to change that.
# browser editor in the style of the POV-Ray editor, for the scenes under `dir`
serve dir=".": _studio
    ./target/release/rays-studio {{dir}}

# The server itself still listens only on localhost; Ctrl+C stops both.
# `tailscale serve` allows HTTPS ports 443, 8443 and 10000 only.
# the studio on your tailnet over HTTPS, via `tailscale serve`
tailnet dir="." https="10000" port="3000": _studio
    #!/usr/bin/env bash
    set -euo pipefail
    command -v tailscale >/dev/null || { echo "tailscale isn't installed" >&2; exit 1; }
    PORT={{port}} ./target/release/rays-studio {{dir}} &
    studio=$!
    trap 'kill $studio 2>/dev/null' EXIT
    sleep 0.5
    kill -0 $studio 2>/dev/null || { echo "the studio didn't start (is port {{port}} taken? try port=3001)" >&2; exit 1; }
    # Ctrl+C is the normal way out; don't report it as a failure
    stopped=0
    trap 'stopped=1' INT
    tailscale serve --https={{https}} http://127.0.0.1:{{port}} || [ $stopped = 1 ]

# build the studio and bundle its assets
[private]
_studio: setup
    @command -v topcoat >/dev/null || { echo "needs the Topcoat CLI: cargo install topcoat-cli" >&2; exit 1; }
    cargo build --release -p rays-studio
    cd studio && topcoat asset bundle --release

# validate a scene without rendering
check scene: setup
    @f="$(just _resolve '{{scene}}')"; {{rays}} check "$f"

# print a scene's JSON IR
compile scene: setup
    @f="$(just _resolve '{{scene}}')"; {{rays}} compile "$f"

# export to USD for Blender, usdview, Hydra (`-o x.usdc` for binary; default scene.usda), or `-o x.xml` for Cycles XML
export scene *args: setup
    @f="$(just _resolve '{{scene}}')"; {{rays}} export "$f" {{args}}

# check every example
check-all: setup
    @for f in examples/*.ray; do printf '%s: ' "$f"; {{rays}} check "$f"; done

# render every example (pass --preview for a quick pass)
examples *args: setup
    @for f in examples/*.ray; do {{rays}} render "$f" -q {{args}}; done

# time every example at fixed samples (adaptive sampling off), for perf work
bench: setup
    @cargo build --release --quiet
    @out="$(mktemp --suffix=.png)"; for f in examples/*.ray; do printf '%-24s ' "$f"; ./target/release/rays render "$f" -q -n 0 -o "$out" | sed 's/.*(//; s/)$//'; done; rm -f "$out"

# delete rendered PNGs in examples/
clean-renders:
    @rm -fv examples/*.png

# resolve a bare example name to its path
[private]
_resolve scene:
    #!/usr/bin/env bash
    s="{{scene}}"
    inv="{{invocation_directory()}}"
    if [[ -f "$inv/$s" ]]; then realpath --relative-to=. "$inv/$s"
    elif [[ -f "$s" ]]; then echo "$s"
    elif [[ -f "examples/$s.ray" ]]; then echo "examples/$s.ray"
    elif [[ -f "examples/$s" ]]; then echo "examples/$s"
    else echo "no scene '$s' (looked for $s, examples/$s.ray)" >&2; exit 1
    fi
