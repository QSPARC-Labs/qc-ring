#!/usr/bin/env bash
# Run BINSEC, through cargo-checkct, on the entry points of ct/checkct for
# thumbv7m-none-eabi, riscv32i-unknown-none-elf and x86_64-unknown-linux-gnu
# with PCLMULQDQ (the carry-less multiply base case), and fail on any report.
# A report means a branch, memory address, or multiply or divide operand in
# the compiled code depends on a secret input. The multiply and divide
# checks are marked experimental in BINSEC. The entry point
# control_secret_exponent gives square_n a secret exponent and must be
# reported on every target, or the run fails. A target that does not report
# exactly the expected driver and entry points also fails, and so does an
# x86-64 driver whose qc_ring::clmul::mul has no PCLMULQDQ, that is, a
# portable build where the carry-less multiply was meant to be checked.
#
# Usage: ct/check-checkct.sh
# Needs cargo-checkct and binsec 0.11 on the PATH (see the checkct job in
# .github/workflows/ci.yml for the pinned versions), the targets of the
# pinned toolchain, and a C compiler. The x86-64 driver is linked without a C
# library, against the byte-loop memcpy and memset of ct/checkct/mem.c.
set -euo pipefail

for tool in cargo-checkct binsec; do
    command -v "$tool" >/dev/null || { echo "$tool not found on the PATH" >&2; exit 1; }
done

cd "$(dirname "$0")/.."
export CARGO_TARGET_DIR=$PWD/target/checkct
cargo fetch --quiet --locked --manifest-path ct/checkct/Cargo.toml
mkdir -p "$CARGO_TARGET_DIR"
cc -O1 -fno-builtin -fno-tree-loop-distribute-patterns -fno-stack-protector \
    -c ct/checkct/mem.c -o "$CARGO_TARGET_DIR/mem.o"
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-D warnings -C target-feature=+pclmulqdq \
-C relocation-model=static -C link-arg=-nostartfiles -C link-arg=-nostdlib -C link-arg=-static \
-C link-arg=$CARGO_TARGET_DIR/mem.o"
log=$(mktemp)
trap 'rm -f -- "$log" "$log.dis"' EXIT
# Exits nonzero because of the control; the summary is checked below.
cargo checkct run --dir ct --checks control-flow,memory-access,multiplication,dividend,divisor | tee "$log" || true

# Summary rows: driver, target, entry point, status.
rows=$(sed -n '/^Summary:/,$p' "$log" | awk '$2 ~ /-(none|linux)-/ && NF == 4 { print $1, $2, $3, $4 }')
# Every target must report exactly these entry points of the driver
# (ct/checkct/driver), each once: all secure, except the control, which must
# be insecure.
entry_points="control_secret_exponent invert mul mul_acc mul_hqc square square_n"
status=0
for target in thumbv7m-none-eabi riscv32i-unknown-none-elf x86_64-unknown-linux-gnu; do
    errors=()
    expected=$(for e in $entry_points; do echo "driver $target driver::driver::$e"; done | sort)
    found=$(awk -v t="$target" '$2 == t { print $1, $2, $3 }' <<<"$rows" | sort)
    if [ "$found" != "$expected" ]; then
        errors+=("entry points differ from the expected set:")
        # diff exits 1 when the sets differ, which is the case here.
        errors+=("$(diff <(echo "$expected") <(echo "$found") | sed -n 's/^</  missing:/p; s/^>/  unexpected:/p' || true)")
    fi
    failed=$(awk -v t="$target" '$2 == t && $3 !~ /::control_secret_exponent$/ && $4 != "secure"' <<<"$rows")
    [ -n "$failed" ] && errors+=("$failed")
    control=$(awk -v t="$target" '$2 == t && $3 ~ /::control_secret_exponent$/ { print $4 }' <<<"$rows")
    [ "$control" != insecure ] && errors+=("control not reported (status: ${control:-missing})")
    if [ "$target" = x86_64-unknown-linux-gnu ]; then
        # The binary BINSEC analyzed, the last argument of each of its
        # command lines for this target, must contain the carry-less
        # multiply kernel. objdump errors stop the script.
        bins=$(awk -v t="/$target/" '$1 == "Running:" && index($NF, t) { print $NF }' "$log" | sort -u)
        bin=${bins:-$CARGO_TARGET_DIR/$target/release/driver}
        [ "$(wc -l <<<"$bin")" -eq 1 ] || { echo "$target: more than one binary analyzed" >&2; exit 1; }
        objdump -d -C "$bin" >"$log.dis"
        clmuls=$(awk '/^[0-9a-f]+ <.*>:$/ { kernel = ($0 ~ /<qc_ring::clmul::mul>:$/) }
            kernel && /[[:space:]]v?pclmul/ { n++ } END { print n + 0 }' "$log.dis")
        [ "$clmuls" -eq 0 ] && errors+=("no PCLMULQDQ in qc_ring::clmul::mul of $bin: not the carry-less multiply build")
    fi
    if [ ${#errors[@]} -gt 0 ]; then
        echo "$target: FAIL"
        printf '  %s\n' "${errors[@]}"
        status=1
    else
        extra=""
        [ "$target" = x86_64-unknown-linux-gnu ] && extra=", $clmuls carry-less multiplies"
        echo "$target: ok (6 entry points secure, control reported$extra)"
    fi
done
exit $status
