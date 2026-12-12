#!/usr/bin/env bash
# Stands in for binsec when ct/check-checkct.sh runs cargo-checkct, which
# finds binsec on the PATH. For the x86-64 driver it changes the BINSEC
# script before running the real binsec:
#
# - cargo-checkct replaces CPUID with a stub that returns zero in every
#   register, so a build that selects the base case at run time would only
#   ever take the portable one. With QC_RING_CPUID=clmul the stub reports
#   SSE, SSE2 and PCLMULQDQ instead (leaf 1: ECX bit 1, EDX bits 25 and 26;
#   the same values for every leaf, with 1 as the highest leaf). The values
#   are concrete, so they are public. With QC_RING_CPUID=zero the stub is
#   left as it is.
# - A `reach` goal on every PCLMULQDQ of qc_ring::clmul::mul, so that
#   BINSEC reports each one a path gets to. Goals do not change what is
#   explored.
#
# Every run is logged to QC_RING_BINSEC_LOG/<entry point>.log, with a first
# line naming the CPUID stub and the number of goals. Other targets run
# unchanged. For every target the arguments are recorded in <script>.args.
#
# Environment: QC_RING_BINSEC (the real binsec), QC_RING_CPUID (clmul or
# zero), QC_RING_BINSEC_LOG (a directory).
set -euo pipefail

real=${QC_RING_BINSEC:?}
cpuid=${QC_RING_CPUID:?}
logs=${QC_RING_BINSEC_LOG:?}
script=""
args=("$@")
for ((i = 0; i + 1 < ${#args[@]}; i++)); do
    [ "${args[i]}" = -sse-script ] && script=${args[i + 1]}
done
binary=${args[${#args[@]} - 1]}

# The arguments, NUL-separated, so that ct/check-checkct.sh can rerun the
# same analysis without parsing cargo-checkct's output.
[ -n "$script" ] && printf '%s\0' "$@" >"$script.args"

# The stub as cargo-checkct writes it for x86-64.
zero_stub=$'replace opcode 0f a2 by\n    rax := 0\n    rbx := 0\n    rcx := 0\n    rdx := 0\nend'
if [ -z "$script" ] || ! grep -q '^replace opcode 0f a2 by$' "$script"; then
    exec "$real" "$@"
fi
if [[ "$(cat "$script")" != *"$zero_stub"* ]]; then
    echo "binsec-wrapper: the CPUID stub in $script is not the one expected" >&2
    exit 3
fi
case "$cpuid" in
    zero) note="CPUID stub: zero" ;;
    clmul)
        stub=$'replace opcode 0f a2 by\n    rax := 1\n    rbx := 0\n    rcx := 2\n    rdx := 0x6000000\nend'
        contents=$(cat "$script")
        printf '%s\n' "${contents/"$zero_stub"/"$stub"}" >"$script"
        note="CPUID stub: PCLMULQDQ" ;;
    *) echo "binsec-wrapper: QC_RING_CPUID must be clmul or zero" >&2; exit 3 ;;
esac
# Every PCLMULQDQ of the kernel; which ones run depends on the operand
# length.
clmuls=$(objdump -d -C "$binary" | awk '/^[0-9a-f]+ <.*>:$/ { k = ($0 ~ /<qc_ring::clmul::mul>:$/) }
    k && /[[:space:]]v?pclmul/ { sub(":", "", $1); print "0x" $1 }')
for address in $clmuls; do
    echo "reach $address" >>"$script"
done
entry=$(sed -n 's/^starting from <\(.*\)>$/\1/p' "$script")
log=$logs/$entry.log
echo "$note; $(grep -c . <<<"$clmuls") PCLMULQDQ goals" >"$log"
status=0
"$real" "$@" 2>&1 | tee -a "$log" || status=${PIPESTATUS[0]}
exit "$status"
