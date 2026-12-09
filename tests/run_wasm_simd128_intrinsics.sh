#!/bin/sh
# core::arch::wasm32 SIMD128 intrinsics (the `llvm.wasm.*` ones) built with
# `-Ctarget-feature=+simd128` for wasm32-wasip1 by LLVM and by Forge and run
# in Node: both must print the same.
#
# Needs `node` and the nightly's wasm32-wasip1 std.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/wasm-simd128-intrinsics}
TOOLCHAIN=$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")
RUSTC_BIN=${RUSTC_BIN:-$([ -x "$HOME/.cargo/bin/rustc" ] && echo "$HOME/.cargo/bin/rustc" || command -v rustc)}
SRC=$ROOT/tests/rust/wasm_simd128_intrinsics.rs
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3 s z}; do
    for backend in llvm forge; do
        set --
        [ "$backend" = llvm ] || set -- "-Zcodegen-backend=$PLUGIN"
        "$RUSTC_BIN" +"${TOOLCHAIN:-nightly}" --edition=2021 -Cpanic=abort -Awarnings --target wasm32-wasip1 \
            -Ctarget-feature=+simd128 -Copt-level="$opt" "$@" "$SRC" -o "$OUT/$backend-$opt.wasm"
        node --no-warnings "$ROOT/tests/wasm/run_wasi.mjs" "$OUT/$backend-$opt.wasm" > "$OUT/$backend-$opt.txt"
    done
    cmp "$OUT/llvm-$opt.txt" "$OUT/forge-$opt.txt"
    echo "wasm32 SIMD128 intrinsics O$opt: LLVM and Forge match"
done
