#!/usr/bin/env bash
# Run the Memcheck harness (ct/memcheck) under Valgrind and fail on any
# report. A report means a branch, conditional move or memory address in
# Ring::mul depends on an operand.
#
# Usage: ct/check-memcheck.sh [target] [portable|clmul|dispatch]
# target defaults to the host; i686-unknown-linux-gnu needs gcc-multilib and
# a 32-bit Valgrind. RUSTFLAGS is passed on. The second argument (default
# portable) is the base case the build must contain, and the run fails if
# the binary has another, for example when CARGO_ENCODED_RUSTFLAGS overrides
# RUSTFLAGS:
#
# - portable: no carry-less multiply kernel. On x86-64 this needs
#   RUSTFLAGS='--cfg qc_ring_backend="portable"'; i686 is always portable.
# - clmul: the kernel selected at compile time, with no run-time detection
#   (RUSTFLAGS="-C target-feature=+pclmulqdq" or a -C target-cpu that has
#   it).
# - dispatch: the kernel selected at run time, the default x86-64 build.
#   After Memcheck, the harness also runs under Callgrind, and the run fails
#   unless the kernel executed: Valgrind's CPU must report PCLMULQDQ, so
#   that Memcheck checked the kernel and not only the fallback.
#
# The kernel is qc_ring::clmul::mul; its PCLMULQDQ instructions are counted,
# and other code linked into the harness is not. Run-time detection is
# recognized by a CPUID instruction in qc-ring's code.
set -euo pipefail

cd "$(dirname "$0")/memcheck"
target=${1:-$(rustc --version --verbose | sed -n 's/^host: //p')}
expected=${2:-portable}
case "$expected" in
    portable | clmul | dispatch) ;;
    *) echo "unknown base case: $expected (portable, clmul or dispatch)" >&2; exit 2 ;;
esac
case "$target" in
    x86_64-*) cflags=() ;;
    i686-*) cflags=(-m32) ;;
    *) echo "unsupported target: $target (x86-64 or i686)" >&2; exit 2 ;;
esac
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cc "${cflags[@]}" -O2 -Wall -Wextra -Werror -c client.c -o "$work/client.o"
cargo rustc --quiet --release --target "$target" --target-dir "$work/target" \
    -- -D warnings -C "link-arg=$work/client.o"
bin=$work/target/$target/release/qc-ring-memcheck

# Check the base case before the run, so a wrong build fails fast.
objdump -d -C "$bin" >"$work/disassembly"
clmuls=$(awk '/^[0-9a-f]+ <.*>:$/ { kernel = ($0 ~ /<qc_ring::clmul::mul>:$/) }
    kernel && /[[:space:]]v?pclmul/ { n++ } END { print n + 0 }' "$work/disassembly")
cpuids=$(awk '/^[0-9a-f]+ <.*>:$/ { ours = ($0 ~ /<qc_ring::/) }
    ours && /[[:space:]]cpuid/ { n++ } END { print n + 0 }' "$work/disassembly")
if [ "$clmuls" -eq 0 ]; then
    base=portable
elif [ "$cpuids" -eq 0 ]; then
    base=clmul
else
    base=dispatch
fi
if [ "$base" != "$expected" ]; then
    echo "$target: built the $base base case ($clmuls carry-less multiplies in the kernel," \
        "$cpuids CPUID in qc-ring), expected $expected" >&2
    exit 1
fi
valgrind --tool=memcheck --error-exitcode=1 --track-origins=yes --quiet "$bin"

if [ "$base" = dispatch ]; then
    # Callgrind writes a function entry only for code that ran. Uncompressed
    # names, so the kernel is found by name.
    valgrind --tool=callgrind --quiet --compress-strings=no --compress-pos=no \
        --callgrind-out-file="$work/callgrind.out" "$bin" >/dev/null
    if ! grep -q -x 'fn=qc_ring::clmul::mul' "$work/callgrind.out"; then
        echo "$target: the carry-less multiply kernel did not run under Valgrind;" \
            "Memcheck checked only the portable fallback" >&2
        exit 1
    fi
    echo "$target (dispatch): the carry-less multiply kernel ran under Valgrind"
fi
echo "$target ($base base case): no operand-dependent branch or address reported"
