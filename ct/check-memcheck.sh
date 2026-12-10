#!/usr/bin/env bash
# Run the Memcheck harness (ct/memcheck) under Valgrind and fail on any
# report. A report means a branch, conditional move or memory address in
# Ring::mul depends on an operand.
#
# Usage: ct/check-memcheck.sh [target] [portable|clmul]
# target defaults to the host; i686-unknown-linux-gnu needs gcc-multilib and
# a 32-bit Valgrind. RUSTFLAGS is passed on, so RUSTFLAGS="-C target-cpu=native"
# or RUSTFLAGS="-C target-feature=+pclmulqdq" builds the carry-less multiply
# base case on x86-64. The second argument (default portable) is the base
# case the build must contain; the run fails if the binary has the other,
# for example when CARGO_ENCODED_RUSTFLAGS overrides RUSTFLAGS. The check
# counts PCLMULQDQ instructions in qc-ring's kernel, qc_ring::clmul::mul,
# only: it is for x86-64 and i686, where the carry-less multiply is
# PCLMULQDQ (x86-64 only), and other code linked into the harness is not
# counted.
set -euo pipefail

cd "$(dirname "$0")/memcheck"
target=${1:-$(rustc --version --verbose | sed -n 's/^host: //p')}
expected=${2:-portable}
case "$expected" in
    portable) expected_base=portable ;;
    clmul) expected_base="carry-less multiply" ;;
    *) echo "unknown base case: $expected (portable or clmul)" >&2; exit 2 ;;
esac
case "$target" in
    i686-*) cflags=(-m32) ;;
    *) cflags=() ;;
esac
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cc "${cflags[@]}" -O2 -Wall -Wextra -Werror -c client.c -o "$work/client.o"
cargo rustc --quiet --release --target "$target" --target-dir "$work/target" \
    -- -D warnings -C "link-arg=$work/client.o"
bin=$work/target/$target/release/qc-ring-memcheck
# Check the base case before the run, so a wrong build fails fast.
case "$target" in
    x86_64-* | i686-*) ;;
    *) echo "unsupported target: $target (x86-64 or i686)" >&2; exit 2 ;;
esac
objdump -d -C "$bin" >"$work/disassembly"
clmuls=$(awk '/^[0-9a-f]+ <.*>:$/ { kernel = ($0 ~ /<qc_ring::clmul::mul>:$/) }
    kernel && /[[:space:]]v?pclmul/ { n++ } END { print n + 0 }' "$work/disassembly")
if [ "$clmuls" -gt 0 ]; then
    base="carry-less multiply"
else
    base="portable"
fi
if [ "$base" != "$expected_base" ]; then
    echo "$target: built the $base base case, expected $expected_base" >&2
    exit 1
fi
valgrind --tool=memcheck --error-exitcode=1 --track-origins=yes --quiet "$bin"
echo "$target ($base base case): no operand-dependent branch or address reported"
