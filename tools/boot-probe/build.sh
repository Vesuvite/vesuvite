#!/bin/sh
# Builds both programs for testers, with no path of this PC in them. Set CARGO_TARGET_DIR first.
set -eu
cd "$(dirname "$0")"
: "${CARGO_TARGET_DIR:?set it to a folder outside the repository}"
free=$(awk '/MemAvailable/ { print int($2 / 1048576) }' /proc/meminfo)
[ "$free" -ge 14 ] || { echo "only $free GiB of memory available, 14 are wanted" >&2; exit 1; }
# cargo-xwin would find the system's rustc, which has no Windows library (E0463).
tools=$(rustup run 1.99.1 rustc --print sysroot)/bin
export PATH="$tools:$PATH" RUSTC="$tools/rustc" CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}"
path="\"--remap-path-prefix=$HOME=/build\""
# std asks for two symbols of glibc 2.39 if they are there, but the linker writes 2.39 down as needed, and older systems refuse the program. Here they are not there, and hidden.map keeps that from drivers.
cargo build --release --locked --target x86_64-unknown-linux-gnu --config "target.x86_64-unknown-linux-gnu.rustflags=[$path, \"-C\", \"link-arg=-Wl,--defsym=pidfd_spawnp=0,--defsym=pidfd_getpid=0,--version-script=$PWD/hidden.map\"]"
cargo-xwin build --release --locked --target x86_64-pc-windows-msvc --config "target.x86_64-pc-windows-msvc.rustflags=[$path]"
linux=$CARGO_TARGET_DIR/x86_64-unknown-linux-gnu/release/vesuvite-boot-probe
newer=$(objdump -p "$linux" | awk '$2 == "0x00" && $4 ~ /^GLIBC_2\.[0-9]+/ { split($4, v, "."); if (v[2] > 34) print $4 }')
[ -z "$newer" ] || { echo "$linux needs $newer; testers may have 2.34" >&2; exit 1; }
exported=$(nm -D --defined-only "$linux" | awk '{ print $3 }' | grep -E '^(amdgpu|pidfd)' || true)
[ "$exported" = amdgpu_va_range_alloc ] || { echo "$linux exports \"$exported\", not our amdgpu_va_range_alloc alone" >&2; exit 1; }
for program in x86_64-unknown-linux-gnu/release/vesuvite-boot-probe x86_64-pc-windows-msvc/release/vesuvite-boot-probe.exe; do
    if grep -aqF "$HOME" "$CARGO_TARGET_DIR/$program"; then
        echo "$program names $HOME" >&2
        exit 1
    fi
    echo "$CARGO_TARGET_DIR/$program"
done
