#!/usr/bin/env bash
# Check that every instruction in the release library for x86-64, built with
# the carry-less multiply base case, is on Intel's data operand independent
# timing (DOIT) list (ct/doit-x86.txt), apart from control flow. Jumps,
# calls and returns are not on the list; their conditions and targets must
# not depend on secrets, which ct/check-memcheck.sh checks.
#
# Usage: ct/check-doit.sh [target feature ... | default]
# Default: +pclmulqdq (legacy SSE encoding), the base case selected at
# compile time. Pass +avx2,+pclmulqdq to check the VEX encoding the compiler
# uses when AVX is enabled, and `default` for the default build, which
# selects the base case at run time and so also holds the portable one.
# That build is checked without the functions named in `set_aside` below:
# those that run only on CPUs without PCLMULQDQ (the portable and table
# base cases, Toom-3 and Karatsuba over them) and the feature
# detection (qc_ring::clmul::detected::init_get::init_inner), which runs
# once, on public data. Every name must be a function of the library, or
# the check fails; any other function is checked. CPUID, which is not on the
# list, must appear in the detection and nowhere else.
# Needs the llvm-tools component of the pinned toolchain.
set -euo pipefail

cd "$(dirname "$0")/.."
features=("$@")
if [ ${#features[@]} -eq 0 ]; then
    features=(+pclmulqdq)
fi
target=x86_64-unknown-linux-gnu
host=$(rustc --version --verbose | sed -n 's/^host: //p')
objdump=$(rustc --print sysroot)/lib/rustlib/$host/bin/llvm-objdump
[ -x "$objdump" ] || { echo "llvm-objdump not found: rustup component add llvm-tools" >&2; exit 2; }
allowed=$(grep -v '^#' ct/doit-x86.txt)
set_aside=$(cat <<'EOF'
<[[core::cell::Cell<u64>; 9]]>::as_flattened_mut
<qc_ring::table::PublicTable>::mul_n::<1>
<qc_ring::table::PublicTable>::mul_n::<2>
<qc_ring::table::PublicTable>::mul_n::<3>
<qc_ring::table::PublicTable>::mul_n::<4>
<qc_ring::table::PublicTable>::mul_n::<5>
<qc_ring::table::PublicTable>::mul_n::<6>
<qc_ring::table::PublicTable>::mul_n::<7>
<qc_ring::table::PublicTable>::mul_n::<8>
<qc_ring::table::PublicTable>::new
qc_ring::clmul::detected::init_get::init_inner
qc_ring::karatsuba::mul::<&qc_ring::table::PublicTable>
qc_ring::karatsuba::mul::<qc_ring::karatsuba::Portable>
qc_ring::karatsuba::schoolbook
qc_ring::toom::add_shifted::<1>
qc_ring::toom::add_shifted::<2>
qc_ring::toom::add_shifted::<3>
qc_ring::toom::add_shifted::<4>
qc_ring::toom::divide_by_x2_plus_x
qc_ring::toom::evaluate_at_one
qc_ring::toom::evaluate_at_x
qc_ring::toom::mul::<&qc_ring::table::PublicTable>
qc_ring::toom::mul::<qc_ring::karatsuba::Portable>
qc_ring::toom::mul_pieces_vartime::<<qc_ring::Ring>::product<qc_ring::PublicB>::{closure#0}>
qc_ring::toom::xor_into
qc_ring::toom::xor_masked
EOF
)

status=0
for feature in "${features[@]}"; do
    dir=target/doit/${feature//[^a-z0-9]/_}
    flags=""
    [ "$feature" != default ] && flags="-C target-feature=$feature"
    RUSTFLAGS=$flags CARGO_TARGET_DIR=$dir \
        cargo build --quiet --locked --release --lib --target "$target"
    lib=$dir/$target/release/libqc_ring.rlib
    dis=$("$objdump" --disassemble --demangle --reloc --no-show-raw-insn --x86-asm-syntax=intel "$lib" 2>/dev/null)
    # Functions with CPUID: none, or only the feature detection in the
    # default build.
    detection=qc_ring::clmul::detected::init_get::init_inner
    cpuid_in=$(awk '/^[0-9a-f]+ <.*>:$/ { f = substr($0, index($0, "<") + 1); sub(/>:$/, "", f) }
        /^ +[0-9a-f]+:[[:space:]]+cpuid/ { print f }' <<<"$dis" | sort -u)
    # Instructions as "function<TAB>mnemonic". In the default build, the
    # functions in `set_aside` are left out.
    insns=$(awk '/^[0-9a-f]+ <.*>:$/ { f = substr($0, index($0, "<") + 1); sub(/>:$/, "", f) }
        /^ +[0-9a-f]+:/ { m = $2; if (m == "rep") m = m "_" $3; print f "\t" m }' <<<"$dis")
    missing=""
    if [ "$feature" = default ]; then
        missing=$(LC_ALL=C comm -23 <(LC_ALL=C sort -u <<<"$set_aside") <(cut -f 1 <<<"$insns" | LC_ALL=C sort -u))
        insns=$(awk -F '\t' 'NR == FNR { skip[$0] = 1; next } !($1 in skip)' <(echo "$set_aside") <(echo "$insns"))
    fi
    # Upper-case mnemonics, with prefixes joined (REP STOSB is REP_STOSB)
    # and LLVM's spellings mapped to Intel's: MOVABS is MOV with a 64-bit
    # immediate, PCLMULLQLQDQ and the like are PCLMULQDQ with a fixed
    # immediate, and AE, E and NE conditions are NB, Z and NZ.
    mnemonics=$(cut -f 2 <<<"$insns" | awk '{ print toupper($0) }' \
        | sed -E -e 's/^MOVABS$/MOV/' -e 's/^(V?P)CLMUL[LH]Q[LH]QDQ$/\1CLMULQDQ/' \
            -e 's/^(CMOV|SET)AE$/\1NB/' -e 's/^(CMOV|SET)NE$/\1NZ/' -e 's/^(CMOV|SET)E$/\1Z/' \
            -e 's/^(CMOV|SET)A$/\1NBE/' -e 's/^(CMOV|SET)C$/\1B/' -e 's/^(CMOV|SET)NC$/\1NB/' \
            -e 's/^(CMOV|SET)G$/\1NLE/' -e 's/^(CMOV|SET)GE$/\1NL/' \
        | sort | uniq -c)
    control=$(awk '$2 ~ /^(J[A-Z]+|CALL|RET|NOP|INT3|UD2|ENDBR64)$/' <<<"$mnemonics")
    other=$(awk '$2 !~ /^(J[A-Z]+|CALL|RET|NOP|INT3|UD2|ENDBR64|CPUID)$/' <<<"$mnemonics")
    cpuid_bad=""
    if [ "$feature" = default ]; then
        [ "$cpuid_in" != "$detection" ] && cpuid_bad="CPUID in: ${cpuid_in:-no function}, expected $detection only"
    else
        [ -n "$cpuid_in" ] && cpuid_bad="CPUID in a build that selects the base case at compile time: $cpuid_in"
    fi
    bad=$(awk 'NR == FNR { ok[$1] = 1; next } !($2 in ok)' <(echo "$allowed") <(echo "$other"))
    clmul=$(awk '$2 ~ /^V?PCLMULQDQ$/ { n += $1 } END { print n + 0 }' <<<"$mnemonics")
    calls=$(grep -E 'R_X86_64_(PLT32|PC32|GOTPCREL|GOTPCRELX|REX_GOTPCRELX)' <<<"$dis" | awk '{ print $NF }' \
        | sed 's/[+-]0x[0-9a-f]*$//' | { grep -v -E 'qc_ring|^\.' || true; } | sort -u | tr '\n' ' ')
    if [ "$clmul" -eq 0 ] || [ -n "$bad" ] || [ -n "$cpuid_bad" ] || [ -n "$missing" ]; then
        echo "$feature: FAIL"
        [ -n "$missing" ] && echo "  set aside, but not a function of the library:" && sed 's/^/    /' <<<"$missing"
        [ "$clmul" -eq 0 ] && echo "  no carry-less multiply: the hardware base case was not built"
        [ -n "$bad" ] && echo "  not on the DOIT list (count, mnemonic):" && sed 's/^ */    /' <<<"$bad"
        [ -n "$cpuid_bad" ] && echo "  $cpuid_bad"
        status=1
    else
        detected=""
        [ -n "$cpuid_in" ] && detected=", CPUID only in $detection"
        echo "$feature: ok ($(grep -c . <<<"$other") mnemonics on the DOIT list, $clmul carry-less multiplies$detected)"
    fi
    if [ "$feature" = default ]; then
        echo "  set aside (run only without PCLMULQDQ, or to detect it):"
        sed 's/^/    /' <<<"$set_aside"
    fi
    echo "  control flow, not on the list: $(awk '{ printf "%s ", $2 }' <<<"$control")"
    echo "  external symbols referenced (not checked here): ${calls:-none}"
done
exit $status
