#!/usr/bin/env bash
# Run the Memcheck harness (ct/memcheck) under Valgrind and fail on any
# report. A report means a branch, conditional move or memory address in
# Ring::mul depends on an operand, or in Ring::mul_vartime on the operand
# that may be secret.
#
# Then run the harness's control, which passes a secret right operand to
# Ring::mul_vartime. A portable build indexes a table by it. The run fails
# unless the control finishes and every report is a memory address that
# depends on the secret, at the row loads of
# qc_ring::table::PublicTable::mul_n. Where the carry-less multiply runs
# (clmul, and dispatch on a CPU Valgrind reports with PCLMULQDQ),
# Ring::mul_vartime is Ring::mul, and the run fails if the control is
# reported at all.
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
#
# After Memcheck, the harness also runs under Callgrind, which records the
# functions each product ran. In a portable build every call of
# Ring::mul_vartime and Ring::mul_acc_vartime must run the table base case
# (PublicTable::mul_n), and nothing else may, including the code after the
# last marked call; elsewhere nothing may run it, since with the kernel
# selected Ring::mul_vartime is Ring::mul. In
# a dispatch build the kernel must also have run: Valgrind's CPU must report
# PCLMULQDQ, so that Memcheck checked the kernel and not only the fallback.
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

echo "$target ($base base case): no operand-dependent branch or address reported"

# The same run under Callgrind. The harness ends an interval after each
# product (qc_ring_mark in client.c), named after it, and Callgrind writes
# each interval to a file of its own, with an entry only for the functions
# that ran in it. Uncompressed names, so that functions are found by name.
valgrind --tool=callgrind --quiet --compress-strings=no --compress-pos=no \
    --callgrind-out-file="$work/callgrind.out" "$bin" >/dev/null
table_fn='^fn=<qc_ring::table::PublicTable>::mul_n'
errors=() vartime=0 masked=0
for f in "$work"/callgrind.out.*; do
    label=$(sed -n 's/^desc: Trigger: Client Request: //p' "$f")
    [ -n "$label" ] || continue
    ran=no
    grep -q "$table_fn" "$f" && ran=yes
    # The table base case must run in every public-operand product of a
    # portable build, and nowhere else.
    want=no
    case "$label" in
        mul_vartime\ * | mul_acc_vartime\ *)
            vartime=$((vartime + 1))
            [ "$base" = portable ] && want=yes ;;
        *) masked=$((masked + 1)) ;;
    esac
    [ "$ran" != "$want" ] && errors+=("$label: table base case ran: $ran, expected $want")
done
# The last interval, from the last mark to the exit, goes to the file
# without a suffix. No product is marked there, so the table must not run.
tail_dump=$work/callgrind.out
if ! grep -q -x 'desc: Trigger: Program termination' "$tail_dump" 2>/dev/null; then
    errors+=("no Callgrind dump at program termination ($tail_dump)")
elif grep -q "$table_fn" "$tail_dump"; then
    errors+=("the table base case ran after the last marked call")
fi
# The intervals the harness marks: 24 of mul and of mul_vartime, 3 of
# mul_acc, of mul_acc_vartime and of the other operations.
[ "$vartime" -ne 27 ] && errors+=("$vartime public-operand products marked, expected 27")
[ "$masked" -ne 30 ] && errors+=("$masked other intervals marked, expected 30")
if [ "$base" = dispatch ] && ! grep -q -x 'fn=qc_ring::clmul::mul' "$work"/callgrind.out*; then
    errors+=("the carry-less multiply kernel did not run under Valgrind; Memcheck checked only the portable fallback")
fi
if [ ${#errors[@]} -gt 0 ]; then
    for e in "${errors[@]}"; do echo "$target: $e"; done >&2
    exit 1
fi
if [ "$base" = portable ]; then
    echo "$target (Callgrind): the table base case ran in each of the $vartime public-operand products and in none of the $masked other intervals or the tail"
else
    echo "$target (Callgrind): the table base case ran in none of the $vartime public-operand products, $masked other intervals and the tail"
fi
[ "$base" = dispatch ] && echo "$target (Callgrind): the carry-less multiply kernel ran"

control=0
valgrind --tool=memcheck --error-exitcode=1 --quiet "$bin" control \
    >"$work/control.log" 2>&1 || control=$?
if [ "$base" = portable ]; then
    # The rows the base case adds: from the line that picks a row by bits of
    # the right operand to the end of the loop over its windows.
    table=../../src/table.rs
    first=$(grep -n 'let pick = |j: usize|' "$table" | cut -d: -f1)
    last=$(awk -v f="$first" 'NR > f && /^        }$/ { print NR; exit }' "$table")
    # Every report must be a memory address that depends on the secret (an
    # uninitialised value used as an address), in PublicTable::mul_n, on one
    # of those lines; a branch, any other error or another location fails.
    verdict=$(awk -v first="$first" -v last="$last" '
        /^==[0-9]+== [A-Z]/ {
            sub(/^==[0-9]+== /, "")
            kind = $0; want_frame = 1; reports++; next
        }
        want_frame && /^==[0-9]+== +at / {
            want_frame = 0
            line = -1
            if (match($0, /\(table\.rs:[0-9]+\)$/)) line = substr($0, RSTART + 10, RLENGTH - 11) + 0
            if (kind ~ /^Use of uninitialised value of size [48]$/ &&
                $0 ~ /<qc_ring::table::PublicTable>::mul_n::</ &&
                line >= first && line <= last) good++
            else print "unexpected: " kind " " $0
        }
        END { print "reports " reports + 0 " good " good + 0 }' "$work/control.log")
    reports=$(sed -n 's/^reports \([0-9]*\) good \([0-9]*\)$/\1/p' <<<"$verdict")
    good=$(sed -n 's/^reports \([0-9]*\) good \([0-9]*\)$/\2/p' <<<"$verdict")
    if [ "$control" -ne 1 ] || ! grep -q '^control: done$' "$work/control.log" \
        || [ "$reports" -eq 0 ] || [ "$good" -ne "$reports" ]; then
        cat "$work/control.log" >&2
        grep '^unexpected' <<<"$verdict" >&2 || true
        echo "$target: control with a secret right operand not reported as expected: every report" \
            "must be an address in qc_ring::table::PublicTable::mul_n (table.rs:$first-$last)," \
            "and the run must finish" >&2
        exit 1
    fi
    echo "$target: control reported ($reports reports, all addresses at the row loads of PublicTable::mul_n)"
else
    if [ "$control" -ne 0 ] || ! grep -q '^control: done$' "$work/control.log"; then
        cat "$work/control.log" >&2
        echo "$target: control reported or did not finish, but mul_vartime should be mul in this build" >&2
        exit 1
    fi
    echo "$target: control not reported, as expected with the carry-less multiply"
fi
