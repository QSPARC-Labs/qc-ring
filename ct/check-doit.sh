#!/usr/bin/env bash
# Check that every instruction in the release library for x86-64, built with
# the carry-less multiply base case, is on Intel's data operand independent
# timing (DOIT) list (ct/doit-x86.txt), apart from control flow. Jumps,
# calls and returns are not on the list; their conditions and targets must
# not depend on secrets, which ct/check-memcheck.sh checks.
#
# Usage: ct/check-doit.sh [target feature ...]
# Default: +pclmulqdq (legacy SSE encoding). Pass +avx2,+pclmulqdq to check
# the VEX encoding the compiler uses when AVX is enabled.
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

status=0
for feature in "${features[@]}"; do
    dir=target/doit/${feature//[^a-z0-9]/_}
    RUSTFLAGS="-C target-feature=$feature" CARGO_TARGET_DIR=$dir \
        cargo build --quiet --locked --release --lib --target "$target"
    lib=$dir/$target/release/libqc_ring.rlib
    dis=$("$objdump" --disassemble --reloc --no-show-raw-insn --x86-asm-syntax=intel "$lib" 2>/dev/null)
    # Upper-case mnemonics, with prefixes joined (REP STOSB is REP_STOSB)
    # and LLVM's spellings mapped to Intel's: MOVABS is MOV with a 64-bit
    # immediate, PCLMULLQLQDQ and the like are PCLMULQDQ with a fixed
    # immediate, and AE, E and NE conditions are NB, Z and NZ.
    mnemonics=$(awk '/^ +[0-9a-f]+:/ { m = $2; if (m == "rep") m = m "_" $3; print toupper(m) }' <<<"$dis" \
        | sed -E -e 's/^MOVABS$/MOV/' -e 's/^(V?P)CLMUL[LH]Q[LH]QDQ$/\1CLMULQDQ/' \
            -e 's/^(CMOV|SET)AE$/\1NB/' -e 's/^(CMOV|SET)NE$/\1NZ/' -e 's/^(CMOV|SET)E$/\1Z/' \
            -e 's/^(CMOV|SET)A$/\1NBE/' -e 's/^(CMOV|SET)C$/\1B/' -e 's/^(CMOV|SET)NC$/\1NB/' \
            -e 's/^(CMOV|SET)G$/\1NLE/' -e 's/^(CMOV|SET)GE$/\1NL/' \
        | sort | uniq -c)
    control=$(awk '$2 ~ /^(J[A-Z]+|CALL|RET|NOP|INT3|UD2|ENDBR64)$/' <<<"$mnemonics")
    other=$(awk '$2 !~ /^(J[A-Z]+|CALL|RET|NOP|INT3|UD2|ENDBR64)$/' <<<"$mnemonics")
    bad=$(awk 'NR == FNR { ok[$1] = 1; next } !($2 in ok)' <(echo "$allowed") <(echo "$other"))
    clmul=$(awk '$2 ~ /^V?PCLMULQDQ$/ { n += $1 } END { print n + 0 }' <<<"$mnemonics")
    calls=$(grep -E 'R_X86_64_(PLT32|PC32|GOTPCREL|GOTPCRELX|REX_GOTPCRELX)' <<<"$dis" | awk '{ print $NF }' \
        | sed 's/[+-]0x[0-9a-f]*$//' | { grep -v -E 'qc_ring|^\.' || true; } | sort -u | tr '\n' ' ')
    if [ "$clmul" -eq 0 ] || [ -n "$bad" ]; then
        echo "$feature: FAIL"
        [ "$clmul" -eq 0 ] && echo "  no carry-less multiply: the hardware base case was not built"
        [ -n "$bad" ] && echo "  not on the DOIT list (count, mnemonic):" && sed 's/^ */    /' <<<"$bad"
        status=1
    else
        echo "$feature: ok ($(grep -c . <<<"$other") mnemonics on the DOIT list, $clmul carry-less multiplies)"
    fi
    echo "  control flow, not on the list: $(awk '{ printf "%s ", $2 }' <<<"$control")"
    echo "  external symbols referenced (not checked here): ${calls:-none}"
done
exit $status
