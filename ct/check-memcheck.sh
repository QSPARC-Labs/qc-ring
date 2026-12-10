#!/usr/bin/env bash
# Run the Memcheck harness (ct/memcheck) under Valgrind and fail on any
# report. A report means a branch, conditional move or memory address in
# Ring::mul depends on an operand.
#
# Usage: ct/check-memcheck.sh [target]   (default: the host; i686-unknown-linux-gnu
# needs gcc-multilib and a 32-bit Valgrind)
set -euo pipefail

cd "$(dirname "$0")/memcheck"
target=${1:-$(rustc --version --verbose | sed -n 's/^host: //p')}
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
valgrind --tool=memcheck --error-exitcode=1 --track-origins=yes --quiet "$bin"
echo "$target: no operand-dependent branch or address reported"
