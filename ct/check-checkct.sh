#!/usr/bin/env bash
# Run BINSEC, through cargo-checkct, on the entry points of ct/checkct for
# thumbv7m-none-eabi, riscv32i-unknown-none-elf and x86_64-unknown-linux-gnu,
# and fail on any report. A report means a branch, memory address, or
# multiply or divide operand in the compiled code depends on a secret input.
# The multiply and divide checks are marked experimental in BINSEC. A target
# that does not report exactly the expected driver and entry points fails.
#
# Two entry points are controls. control_secret_exponent gives square_n a
# secret exponent and must be reported on every target, only as control
# flow leaks in Ring::square_n or the power module it calls.
# control_secret_b gives mul_vartime a secret right operand. It must be
# reported, only as memory access leaks in PublicTable::mul_n, wherever the
# table base case runs: on the 32-bit targets and in the x86-64 fallback
# run. It must be secure in the x86-64 dispatch and static runs, where
# mul_vartime is mul. The function of each leak is found from its address
# with llvm-nm.
#
# BINSEC stops a path at the panic handler and counts the entry point as
# secure, so an entry point whose operation fails on a buffer length would
# pass without checking anything. Every entry point that must be secure is
# therefore run a second time, with BINSEC asked to reach the panic handler
# and the driver's __qc_ring_entry_returned, which each entry point calls as
# its last step: the run fails unless BINSEC exits with success, reports the
# entry point secure, and reaches the second and not the first. The second
# run replays the arguments cargo-checkct passed to BINSEC, which
# ct/checkct/binsec-wrapper.sh records next to the script.
#
# The second run also has a reach goal on every PublicTable::mul_n of the
# binary, the functions that load the table rows. Where the table base case
# runs, mul_vartime, mul_vartime_hqc and mul_acc_vartime must reach one, so
# that a build that sends them to the masked base case fails, and every
# other secure entry point must reach none. In the x86-64 dispatch and
# static runs no secure entry point may reach one. control_secret_exponent
# is also run with these goals and must reach none; that run halts at its
# first leak, as the first one does, so it covers the code before the leak.
# control_secret_b, the table's positive witness, is not.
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
# code exactly when the base case is selected at run time. For every entry
# point that multiplies (the products, mul_vartime with either operand
# secret, and invert), BINSEC must report a path that reaches a PCLMULQDQ
# of the kernel in the dispatch and static runs, and none in the fallback
# run.
# The 32-bit targets are analyzed in every run, the same way.
#
# Usage: ct/check-checkct.sh
# Needs cargo-checkct and binsec 0.11 on the PATH (see the checkct job in
# .github/workflows/ci.yml for the pinned versions), the targets of the
# pinned toolchain with its llvm-tools component, objdump, and a C
# compiler. The x86-64 driver is linked without a C library, against the
# byte-loop memcpy and memset of ct/checkct/mem.c. The temporary directory
# (TMPDIR) must not contain whitespace; the checkout path may.
set -euo pipefail

for tool in cargo-checkct binsec objdump; do
    command -v "$tool" >/dev/null || { echo "$tool not found on the PATH" >&2; exit 1; }
done

cd "$(dirname "$0")/.."
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
# Cargo splits the x86-64 rustflags below at spaces, so the path of mem.o
# must have none.
case "$work" in
    *[[:space:]]*)
        echo "the temporary directory $work contains whitespace, which the x86-64 rustflags" \
            "cannot carry: set TMPDIR to a path without spaces" >&2
        exit 2 ;;
esac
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
# (ct/checkct/driver), each once: all secure, except the controls (see
# above).
entry_points="control_secret_b control_secret_exponent invert mul mul_acc mul_acc_vartime
mul_hqc mul_vartime mul_vartime_hqc square square_n"
multiplying="control_secret_b invert mul mul_acc mul_acc_vartime mul_hqc mul_vartime mul_vartime_hqc"
# The secure entry points that run the table base case where it runs.
vartime="mul_acc_vartime mul_vartime mul_vartime_hqc"
nm="$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | sed -n 's/^host: //p')/bin/llvm-nm"
[ -x "$nm" ] || { echo "llvm-nm not found: rustup component add llvm-tools" >&2; exit 2; }
status=0

# control_ok <cargo-checkct log> <binary> <target> <entry point> <leak kind> <function>...:
# the entry point is reported with leaks of that kind only, each inside one
# of the functions (demangled names, matched as fixed strings at the start)
# of the binary. Prints the functions the leaks are in, one per line.
control_ok() {
    local log=$1 bin=$2 target=$3 entry=$4 kind=$5 leaks addr rest name f found names=""
    shift 5
    leaks=$(sed -n '/^Summary:/,$p' "$log" | awk -v t="$target" -v e="driver::driver::$entry" '
        $1 == "driver" { inside = ($2 == t && $3 == e); next }
        inside && /^ +0x[0-9a-f]+ has / { print }')
    [ -n "$leaks" ] || return 1
    while read -r addr rest; do
        [[ $rest == "has $kind leak "* ]] || return 1
        # Decimal addresses and sizes, so that any awk can compare them.
        name=$("$nm" -C --print-size --radix=d "$bin" | awk -v a=$((addr)) '
            NF >= 4 && $3 ~ /^[tTwW]$/ && a >= $1 + 0 && a < $1 + $2 {
                $1 = $2 = $3 = ""; sub(/^ +/, ""); print; exit
            }')
        found=no
        for f in "$@"; do
            [[ $name == "$f"* ]] && found=yes
        done
        [ "$found" = yes ] || return 1
        names+="$name"$'\n'
    done <<<"$leaks"
    printf '%s' "$names" | sort -u
}

# table_symbols <binary>: the mangled names of the functions of the binary
# that load the table rows, PublicTable::mul_n, one per line.
table_symbols() {
    # Unsorted, so that the mangled and demangled lists line up.
    paste <("$nm" --no-sort --defined-only -j "$1") <("$nm" --no-sort --defined-only -j -C "$1") \
        | awk -F '\t' 'index($2, "<qc_ring::table::PublicTable>::mul_n::<") == 1 { print $1 }'
}

# replay <target directory> <target> <entry point> <table symbols> [control]: rerun
# the real BINSEC on the entry point, with the arguments cargo-checkct
# passed to it and its script (as the wrapper left it) plus reach goals on
# the panic handler, __qc_ring_entry_returned and the table symbols. Sets
# replay_error to the first failure (empty if BINSEC exited with success,
# reported the entry point secure and only the normal return was reached),
# and replay_table to whether a table symbol was reached. For a control,
# which must leak, only BINSEC's exit status is checked besides the table.
replay() {
    local dir=$1 target=$2 entry=$3 symbols=$4 mode=${5:-secure} script reach suffix goals out rc=0 i
    local replaced=0
    local args=()
    replay_error="" replay_table=no
    script=$dir/$target/release/driver.driver__driver__$entry.binsec
    if [ ! -f "$script.args" ]; then
        replay_error="no recorded BINSEC arguments ($script.args)"
        return
    fi
    mapfile -d '' args <"$script.args"
    reach=$work/$(basename "$dir")-$target-$entry.reach
    for i in "${!args[@]}"; do
        [ "${args[i]}" = "$script" ] && args[i]=$reach && replaced=$((replaced + 1))
    done
    if [ "$replaced" -ne 1 ]; then
        replay_error="the recorded BINSEC arguments name the script $replaced times"
        return
    fi
    # The suffix of the panic handler's address, such as the Thumb bit.
    suffix=$(sed -n 's/^halt at <__checkct_panic>\(.*\)$/\1/p' "$script")
    goals=$(for g in __checkct_panic __qc_ring_entry_returned $symbols; do
        printf 'reach <%s>%s\n' "$g" "$suffix"
    done)
    awk -v g="$goals" '$0 == "explore all" { print g } { print }' "$script" >"$reach"
    # The real binsec, not the wrapper, which would change the script again.
    out=$("$QC_RING_BINSEC" "${args[@]}" 2>&1) || rc=$?
    printf '%s\n' "$out" >"$reach.log"
    if [ "$rc" -ne 0 ]; then
        replay_error="BINSEC exited with status $rc"
    elif [ "$mode" = control ]; then
        :
    elif ! grep -q 'Program status is : secure' <<<"$out"; then
        replay_error="not secure in the second run"
    elif ! grep -q 'reached address .*<__qc_ring_entry_returned>' <<<"$out"; then
        replay_error="did not return normally (no path reached __qc_ring_entry_returned)"
    elif grep -q 'reached address .*<__checkct_panic>' <<<"$out"; then
        replay_error="did not return normally (a path reached the panic handler)"
    fi
    if [ -n "$symbols" ] && grep 'reached address' <<<"$out" | grep -qF -f <(sed 's/.*/<&>/' <<<"$symbols"); then
        replay_table=yes
    fi
}

# check_run <run> <cargo-checkct log> <target directory> <BINSEC log directory>
check_run() {
    local run=$1 log=$2 dir=$3 logs=$4 driver=$3/x86_64-unknown-linux-gnu/release/driver
    # Summary rows: driver, target, entry point, status.
    local rows
    rows=$(sed -n '/^Summary:/,$p' "$log" | awk '$2 ~ /-(none|linux)-/ && NF == 4 { print $1, $2, $3, $4 }')
    for target in thumbv7m-none-eabi riscv32i-unknown-none-elf x86_64-unknown-linux-gnu; do
        local errors=() expected found failed control control_b table e must_return symbols want where
        local exponent_at extra=""
        expected=$(for e in $entry_points; do echo "driver $target driver::driver::$e"; done | sort)
        found=$(awk -v t="$target" '$2 == t { print $1, $2, $3 }' <<<"$rows" | sort)
        if [ "$found" != "$expected" ]; then
            errors+=("entry points differ from the expected set:")
            # diff exits 1 when the sets differ, which is the case here.
            errors+=("$(diff <(echo "$expected") <(echo "$found") | sed -n 's/^</  missing:/p; s/^>/  unexpected:/p' || true)")
        fi
        failed=$(awk -v t="$target" '$2 == t && $3 !~ /::control_secret_/ && $4 != "secure"' <<<"$rows")
        [ -n "$failed" ] && errors+=("$failed")
        control=$(awk -v t="$target" '$2 == t && $3 ~ /::control_secret_exponent$/ { print $4 }' <<<"$rows")
        if [ "$control" != insecure ]; then
            errors+=("control_secret_exponent not reported (status: ${control:-missing})")
        elif ! where=$(control_ok "$log" "$dir/$target/release/driver" "$target" control_secret_exponent \
            "control flow" "<qc_ring::Ring>::square_n" "qc_ring::power::"); then
            errors+=("control_secret_exponent reported, but not only as control flow leaks in Ring::square_n or qc_ring::power")
        else
            exponent_at=$(paste -sd ',' <<<"$where" | sed 's/,/, /g')
        fi
        symbols=$(table_symbols "$dir/$target/release/driver")
        # No entry point but the public-operand ones may reach the table,
        # the exponent control included. Its run halts at its first leak,
        # so this covers the code it runs before that leak.
        replay "$dir" "$target" control_secret_exponent "$symbols" control
        [ -n "$replay_error" ] && errors+=("control_secret_exponent: $replay_error")
        [ "$replay_table" = yes ] && errors+=("control_secret_exponent: table base case reached")
        # The table base case runs on the 32-bit targets, and on x86-64
        # only in the fallback run.
        table=yes
        [ "$target" = x86_64-unknown-linux-gnu ] && [ "$run" != fallback ] && table=no
        control_b=$(awk -v t="$target" '$2 == t && $3 ~ /::control_secret_b$/ { print $4 }' <<<"$rows")
        if [ "$table" = no ]; then
            [ "$control_b" != secure ] \
                && errors+=("control_secret_b not secure, but mul_vartime is mul here (status: ${control_b:-missing})")
        elif [ "$control_b" != insecure ]; then
            errors+=("control_secret_b not reported (status: ${control_b:-missing})")
        elif ! control_ok "$log" "$dir/$target/release/driver" "$target" control_secret_b \
            "memory access" "<qc_ring::table::PublicTable>::mul_n::<" >/dev/null; then
            errors+=("control_secret_b reported, but not only as memory access leaks in PublicTable::mul_n")
        fi
        # Every entry point that must be secure, and control_secret_b where
        # it must be, has to return normally.
        must_return=$(for e in $entry_points; do
            case $e in
                control_secret_exponent) ;;
                control_secret_b) [ "$table" = no ] && echo "$e" ;;
                *) echo "$e" ;;
            esac
        done)
        [ "$table" = yes ] && [ -z "$symbols" ] && errors+=("no PublicTable::mul_n in the driver")
        for e in $must_return; do
            replay "$dir" "$target" "$e" "$symbols"
            [ -n "$replay_error" ] && errors+=("$e: $replay_error")
            want=no
            [ "$table" = yes ] && [[ " $vartime " == *" $e "* ]] && want=yes
            [ "$replay_table" != "$want" ] \
                && errors+=("$e: table base case reached: $replay_table, expected $want")
        done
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
            local controls="control_secret_exponent reported in $exponent_at"
            if [ "$table" = yes ]; then
                controls+=", control_secret_b reported in PublicTable::mul_n (it reaches the table by design)"
                controls+=", table reached by $vartime and by no other secure entry point"
                controls+=" (control_secret_exponent: none before its first leak)"
            else
                controls+=", control_secret_b secure as expected, table reached by no secure entry point"
                controls+=" (control_secret_exponent: none before its first leak)"
            fi
            echo "$run, $target: ok ($(grep -c . <<<"$must_return") entry points secure and returning normally, $controls$extra)"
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
    summary+=("$(check_run "$run" "$log" "$target_dir" "$logs")")
done
echo
printf '%s\n' "${summary[@]}"
printf '%s\n' "${summary[@]}" | grep -q FAIL && status=1
exit $status
