#!/usr/bin/env bash
# Run BINSEC, through cargo-checkct, on the entry points of ct/checkct for
# thumbv7m-none-eabi and riscv32i-unknown-none-elf, and fail on any report.
# A report means a branch, memory address, or multiply or divide operand in
# the compiled code depends on a secret input. The multiply and divide
# checks are marked experimental in BINSEC. The entry point
# control_secret_exponent gives square_n a secret exponent and must be
# reported on every target, or the run fails.
#
# Usage: ct/check-checkct.sh
# Needs cargo-checkct and binsec 0.11 on the PATH (see the checkct job in
# .github/workflows/ci.yml for the pinned versions), and both targets of the
# pinned toolchain.
set -euo pipefail

for tool in cargo-checkct binsec; do
    command -v "$tool" >/dev/null || { echo "$tool not found on the PATH" >&2; exit 1; }
done

cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR=$PWD/target/checkct
cargo fetch --quiet --locked --manifest-path ct/checkct/Cargo.toml
log=$(mktemp)
trap 'rm -f -- "$log"' EXIT
# Exits nonzero because of the control; the summary is checked below.
cargo checkct run --dir ct --checks control-flow,memory-access,multiplication,dividend,divisor | tee "$log" || true

# Summary rows: driver, target, entry point, status.
rows=$(sed -n '/^Summary:/,$p' "$log" | awk '$2 ~ /-none-/ && NF == 4 { print $2, $3, $4 }')
status=0
for target in thumbv7m-none-eabi riscv32i-unknown-none-elf; do
    target_rows=$(awk -v t="$target" '$1 == t' <<<"$rows")
    checked=$(awk 'NF && $2 !~ /control_secret_exponent$/ { n++ } END { print n + 0 }' <<<"$target_rows")
    failed=$(awk 'NF && $2 !~ /control_secret_exponent$/ && $3 != "secure"' <<<"$target_rows")
    control=$(awk '$2 ~ /control_secret_exponent$/ { print $3 }' <<<"$target_rows")
    if [ "$checked" -eq 0 ] || [ -n "$failed" ] || [ "$control" != insecure ]; then
        echo "$target: FAIL"
        [ "$checked" -eq 0 ] && echo "  no entry point checked"
        [ -n "$failed" ] && sed 's/^/  /' <<<"$failed"
        [ "$control" != insecure ] && echo "  control not reported (status: ${control:-missing})"
        status=1
    else
        echo "$target: ok ($checked entry points secure, control reported)"
    fi
done
exit $status
