#!/usr/bin/env bash
# Check that the release library for each target contains no multiply or
# divide instruction and calls no multiply, divide or shift helper. On cores
# such as Cortex-M3 (early-terminating UMULL) and RV32I (software multiply),
# those take time that depends on their operands.
#
# Usage: ct/check-instructions.sh [target ...]
# Default targets: thumbv7m-none-eabi riscv32i-unknown-none-elf
#                  riscv32imc-unknown-none-elf thumbv7em-none-eabi
# Needs the targets and the llvm-tools component of the pinned toolchain.
set -euo pipefail

cd "$(dirname "$0")/.."
targets=("$@")
if [ ${#targets[@]} -eq 0 ]; then
    targets=(thumbv7m-none-eabi riscv32i-unknown-none-elf riscv32imc-unknown-none-elf thumbv7em-none-eabi)
fi
host=$(rustc --version --verbose | sed -n 's/^host: //p')
objdump=$(rustc --print sysroot)/lib/rustlib/$host/bin/llvm-objdump
[ -x "$objdump" ] || { echo "llvm-objdump not found: rustup component add llvm-tools" >&2; exit 2; }

status=0
for target in "${targets[@]}"; do
    cargo build --quiet --locked --release --lib --target "$target"
    lib=target/$target/release/libqc_ring.rlib
    dis=$("$objdump" --disassemble --reloc --no-show-raw-insn "$lib" 2>/dev/null)
    # Mnemonics, with any condition or width suffix such as .w removed.
    bad_insns=$(awk '/^ +[0-9a-f]+:/ { print $2 }' <<<"$dis" | sed 's/\..*//' \
        | grep -E -x '(u|s)?(mul|mla|mls|mull|mlal|div|divu|rem|remu|mulh|mulhu|mulhsu|smul[a-z]*|smla[a-z]*|umaal)s?' \
        | sort | uniq -c || true)
    # Call targets of every relocated call or jump.
    calls=$(grep -E 'R_(ARM|RISCV)_[A-Z_0-9]*(CALL|JUMP)' <<<"$dis" | awk '{ print $NF }' | sed 's/[+-]0x[0-9a-f]*$//' | sort -u)
    bad_calls=$(grep -E -i '(mul|div|mod|lsl|lsr|asr|ashl|ashr|lshr|shl|shr)[a-z0-9]*$' <<<"$calls" \
        | grep -v -E 'qc_ring' || true)
    if [ -n "$bad_insns" ] || [ -n "$bad_calls" ]; then
        echo "$target: FAIL"
        [ -n "$bad_insns" ] && echo "  multiply or divide instructions:" && sed 's/^/    /' <<<"$bad_insns"
        [ -n "$bad_calls" ] && echo "  multiply, divide or shift helpers:" && sed 's/^/    /' <<<"$bad_calls"
        status=1
    else
        echo "$target: ok ($(grep -c . <<<"$calls") call targets, none a multiply, divide or shift helper)"
    fi
done
exit $status
