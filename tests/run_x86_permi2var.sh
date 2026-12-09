#!/bin/sh
# AVX-512 two-table permutes against a scalar model. Forge emulates them, so
# its build runs them on any CPU (--emulated); LLVM's runs them when the CPU
# has AVX-512F/VL (and BW, VBMI for the narrower lanes).
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
TOOLCHAIN=${FORGE_TOOLCHAIN:-$(sed -n 's/^channel *= *"\([^"]*\)".*/\1/p' "$ROOT/rust-toolchain.toml")}
PLUGIN=${PLUGIN:-$ROOT/target-plugin/release/librustc_codegen_forge.dylib}
OUT=${OUT:-$ROOT/target-tests/x86-permi2var}
TARGET=${TARGET:-x86_64-apple-darwin}
mkdir -p "$OUT"
for opt in ${OPTS:-0 1 2 3}; do
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "$ROOT/tests/rust/x86_permi2var.rs" -o "$OUT/llvm-$opt"
    "$HOME/.cargo/bin/rustc" "+$TOOLCHAIN" --edition=2021 --target "$TARGET" -Copt-level="$opt" \
        "-Zcodegen-backend=$PLUGIN" "$ROOT/tests/rust/x86_permi2var.rs" -o "$OUT/forge-$opt"
    echo "permutex2var $TARGET O$opt: LLVM $("$OUT/llvm-$opt"), Forge $("$OUT/forge-$opt" --emulated)"
done
