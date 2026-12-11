#!/usr/bin/env bash
# Run BINSEC, through cargo-checkct, on the entry points of ct/checkct for
# thumbv7m-none-eabi, riscv32i-unknown-none-elf and x86_64-unknown-linux-gnu,
# and fail on any report. A report means a branch, memory address, or
# multiply or divide operand in the compiled code depends on a secret input.
# The multiply and divide checks are marked experimental in BINSEC. The entry
# point control_secret_exponent gives square_n a secret exponent and must be
# reported on every target, or the run fails. A target that does not report
# exactly the expected driver and entry points also fails.
#
# cargo-checkct runs three times, for three builds of the x86-64 driver:
#
# - dispatch: the default build, which selects the base case at run time.
#   cargo-checkct's CPUID stub returns zero, so ct/checkct/binsec-wrapper.sh
#   makes it report PCLMULQDQ, and BINSEC analyzes the carry-less multiply
#   kernel reached through the run-time check.
# - fallback: the same build with the zero stub, so BINSEC analyzes the
#   portable base case that CPUs without PCLMULQDQ take.
# - static: -C target-feature=+pclmulqdq, the kernel selected at compile
#   time, with no run-time check.
#
# Each x86-64 run must analyze the build it names: the driver must contain
# the kernel (qc_ring::clmul::mul with PCLMULQDQ), and CPUID in qc-ring's
# code exactly when the base case is selected at run time. For mul, mul_acc,
# mul_hqc and invert, BINSEC must report a path that reaches a PCLMULQDQ of
# the kernel in the dispatch and static runs, and none in the fallback run.
# The 32-bit targets are analyzed in every run, the same way.
#
# Usage: ct/check-checkct.sh
# Needs cargo-checkct and binsec 0.11 on the PATH (see the checkct job in
# .github/workflows/ci.yml for the pinned versions), the targets of the
# pinned toolchain, objdump, and a C compiler. The x86-64 driver is linked
# without a C library, against the byte-loop memcpy and memset of
# ct/checkct/mem.c.
set -euo pipefail

for tool in cargo-checkct binsec objdump; do
    command -v "$tool" >/dev/null || { echo "$tool not found on the PATH" >&2; exit 1; }
done

cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
# cargo-checkct calls `binsec`; the wrapper calls the real one.
mkdir "$work/bin"
ln -s "$PWD/ct/checkct/binsec-wrapper.sh" "$work/bin/binsec"
export QC_RING_BINSEC=$(command -v binsec)
export PATH=$work/bin:$PATH
cargo fetch --quiet --locked --manifest-path ct/checkct/Cargo.toml
cc -O1 -fno-builtin -fno-tree-loop-distribute-patterns -fno-stack-protector \
    -c ct/checkct/mem.c -o "$work/mem.o"
x86_flags="-D warnings -C relocation-model=static -C link-arg=-nostartfiles -C link-arg=-nostdlib \
-C link-arg=-static -C link-arg=$work/mem.o"

# Every target must report exactly these entry points of the driver
# (ct/checkct/driver), each once: all secure, except the control, which must
# be insecure.
entry_points="control_secret_exponent invert mul mul_acc mul_hqc square square_n"
multiplying="invert mul mul_acc mul_hqc"
status=0

# check_run <run> <cargo-checkct log> <x86-64 driver> <BINSEC log directory>
check_run() {
    local run=$1 log=$2 driver=$3 logs=$4
    # Summary rows: driver, target, entry point, status.
    local rows
    rows=$(sed -n '/^Summary:/,$p' "$log" | awk '$2 ~ /-(none|linux)-/ && NF == 4 { print $1, $2, $3, $4 }')
    for target in thumbv7m-none-eabi riscv32i-unknown-none-elf x86_64-unknown-linux-gnu; do
        local errors=() expected found failed control extra=""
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
            local dis clmuls cpuids
            dis=$(objdump -d -C "$driver")
            clmuls=$(awk '/^[0-9a-f]+ <.*>:$/ { k = ($0 ~ /<qc_ring::clmul::mul>:$/) }
                k && /[[:space:]]v?pclmul/ { n++ } END { print n + 0 }' <<<"$dis")
            cpuids=$(awk '/^[0-9a-f]+ <.*>:$/ { ours = ($0 ~ /<qc_ring::/) }
                ours && /[[:space:]]cpuid/ { n++ } END { print n + 0 }' <<<"$dis")
            [ "$clmuls" -eq 0 ] && errors+=("no PCLMULQDQ in qc_ring::clmul::mul of $driver")
            if [ "$run" = static ]; then
                [ "$cpuids" -ne 0 ] && errors+=("CPUID in qc-ring's code: not the compile-time build")
            else
                [ "$cpuids" -eq 0 ] && errors+=("no CPUID in qc-ring's code: not the run-time build")
            fi
            local want_stub="CPUID stub: zero" want_reach=yes e entry_log
            [ "$run" = dispatch ] && want_stub="CPUID stub: PCLMULQDQ"
            [ "$run" = fallback ] && want_reach=no
            for e in $entry_points; do
                # The log of the entry point is named by its mangled symbol,
                # which ends in the length and name of the function.
                entry_log=$(find "$logs" -name '*.log' | grep -E "[^0-9]${#e}${e}\.log$" || true)
                if [ "$(grep -c . <<<"$entry_log")" -ne 1 ]; then
                    errors+=("$e: expected one BINSEC log, found: ${entry_log:-none}")
                    continue
                fi
                head -n 1 "$entry_log" | grep -q "^$want_stub;" \
                    || errors+=("$e: BINSEC ran with '$(head -n 1 "$entry_log")', expected '$want_stub'")
                grep -q '^\[sse:result\] Path [0-9]* reached address' "$entry_log" && reached=yes || reached=no
                case " $multiplying " in
                    *" $e "*)
                        [ "$reached" != "$want_reach" ] \
                            && errors+=("$e: kernel reached: $reached, expected $want_reach") ;;
                esac
            done
            extra=", $clmuls carry-less multiplies in the kernel, $cpuids CPUID"
            [ "$want_reach" = yes ] && extra+=", kernel reached by $multiplying"
            [ "$want_reach" = no ] && extra+=", kernel not reached"
        fi
        if [ ${#errors[@]} -gt 0 ]; then
            echo "$run, $target: FAIL"
            printf '  %s\n' "${errors[@]}"
            status=1
        else
            echo "$run, $target: ok (6 entry points secure, control reported$extra)"
        fi
    done
}

summary=()
for run in dispatch fallback static; do
    target_dir=$PWD/target/checkct-$run
    logs=$work/binsec-$run
    mkdir -p "$target_dir" "$logs"
    flags=$x86_flags
    QC_RING_CPUID=zero
    case "$run" in
        dispatch) QC_RING_CPUID=clmul ;;
        static) flags="$flags -C target-feature=+pclmulqdq" ;;
    esac
    log=$work/checkct-$run.log
    echo "== $run"
    # Exits nonzero because of the control; the summary is checked below.
    CARGO_TARGET_DIR=$target_dir CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS=$flags \
        QC_RING_CPUID=$QC_RING_CPUID QC_RING_BINSEC_LOG=$logs \
        cargo checkct run --dir ct --checks control-flow,memory-access,multiplication,dividend,divisor \
        | tee "$log" || true
    summary+=("$(check_run "$run" "$log" "$target_dir/x86_64-unknown-linux-gnu/release/driver" "$logs")")
done
echo
printf '%s\n' "${summary[@]}"
printf '%s\n' "${summary[@]}" | grep -q FAIL && status=1
exit $status
