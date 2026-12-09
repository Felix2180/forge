#!/bin/sh
# AVX-512 variable shifts against a scalar model. Forge emulates them, so its
# build runs them on any CPU (--emulated); LLVM's runs them when the CPU has
# AVX-512F (and VL, BW for the narrower forms).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-avx512-variable-shifts}
TARGET=${TARGET:-x86_64-apple-darwin}
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3}; do
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "$ROOT/tests/rust/x86_avx512_variable_shifts.rs" -o "$OUT/llvm-$opt"
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_avx512_variable_shifts.rs" -o "$OUT/forge-$opt"
    echo "AVX-512 variable shifts $TARGET O$opt: LLVM $("$OUT/llvm-$opt"), Forge $("$OUT/forge-$opt" --emulated)"
done
