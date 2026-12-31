#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -eq 0 ]; then
    cat >&2 <<'EOF'
usage: tools/corpus-gate/scripts/prof-shader.sh <inspect args...>

Builds vesuvite-corpus-gate unstripped with frame pointers, runs
`corpus-gate inspect <args>` under `perf record --call-graph fp`, and prints
the flat `perf report`. Every `inspect` option works, for example:

  tools/corpus-gate/scripts/prof-shader.sh 6daa342503914b24 --width 64
  tools/corpus-gate/scripts/prof-shader.sh --blob cell.dxbc

Overrides: PROF_TARGET (build dir, default /opt/vesuvite-lab/prof-target),
FORGE (forge binary), FORGE_HOME, CARGO_BUILD_JOBS (default 6).
EOF
    exit 2
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
target="${PROF_TARGET:-/opt/vesuvite-lab/prof-target}"
forge="${FORGE:-/opt/vesuvite-lab/forge-bench/forge-home-v020/bin/forge}"
manifest="$root/tools/corpus-gate/Cargo.toml"
bin="$target/release/vesuvite-corpus-gate"
data="$target/perf.data"

if ! command -v perf >/dev/null 2>&1; then
    echo "prof-shader: perf is not installed" >&2
    exit 1
fi

export CARGO_TARGET_DIR="$target"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}"
export RUSTFLAGS="-C debuginfo=2 -C force-frame-pointers=yes"
build_args=(build --release --manifest-path "$manifest" --config profile.release.strip=false --config profile.release.lto=false)

if [ -x "$forge" ]; then
    FORGE_HOME="${FORGE_HOME:-$(dirname "$(dirname "$forge")")}" "$forge" "${build_args[@]}" --llvm
else
    cargo "${build_args[@]}"
fi

perf record -F 999 --call-graph fp -o "$data" -- "$bin" inspect "$@" >/dev/null
perf report -i "$data" --stdio --no-children --percent-limit 1.0
