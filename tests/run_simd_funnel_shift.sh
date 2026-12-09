#!/bin/sh
# SIMD funnel shifts against LLVM, and the AVX-512 rotates built on them
# against a scalar model (on any CPU with Forge, which emulates them).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# The plugin links against the pinned nightly's rustc (rust-toolchain.toml), not whatever `nightly` is today.
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/simd-funnel-shift}
RUSTC=${RUSTC:-$(command -v rustc || printf '%s/.cargo/bin/rustc' "$HOME")}
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3}; do
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        "$RUSTC" +$TOOLCHAIN --edition=2021 -Copt-level="$opt" "$@" \
            "$ROOT/tests/rust/simd_funnel_shift.rs" -o "$OUT/$backend-$opt"
        set --
        [ "$backend" = llvm ] || set -- --emulated
        "$OUT/$backend-$opt" "$@" > "$OUT/$backend-$opt.txt"
    done
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "SIMD funnel shifts O$opt: LLVM and Forge match"
done
