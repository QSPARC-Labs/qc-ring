#!/usr/bin/env bash
# Run Ring::mul and Ring::mul_vartime bare metal under QEMU (ct/qemu):
# check the products on the target, then print instructions and stack per
# call and the code size of the library. The harness fails unless, at every
# length, the measured Ring::mul_vartime takes at most 2/3 of the
# instructions of the measured Ring::mul. This compares the cost of the two
# calls; it failed when Ring::mul_vartime was sent to the masked base case.
#
# Usage: ct/check-qemu.sh <riscv32i-unknown-none-elf | thumbv7m-none-eabi>
# Needs qemu-system-riscv32 or qemu-system-arm, and the llvm-tools component
# of the pinned toolchain for the code size.
set -euo pipefail

target=${1:?target required}
case "$target" in
    riscv32i-unknown-none-elf)
        script=riscv32.ld
        qemu=(qemu-system-riscv32 -M virt -bios none) ;;
    thumbv7m-none-eabi)
        script=thumbv7m.ld
        qemu=(qemu-system-arm -M mps2-an385) ;;
    *) echo "unsupported target: $target" >&2; exit 2 ;;
esac

cd "$(dirname "$0")/qemu"
nm="$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | sed -n 's/^host: //p')/bin/llvm-nm"
[ -x "$nm" ] || { echo "llvm-nm not found: rustup component add llvm-tools" >&2; exit 2; }
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cargo rustc --quiet --locked --release --target "$target" --target-dir "$work/target" \
    -- -D warnings -C "link-arg=-T$PWD/$script"
elf=$work/target/$target/release/qc-ring-qemu

"${qemu[@]}" -nographic -icount shift=0 \
    -semihosting-config enable=on,target=native -kernel "$elf"

bytes=$("$nm" --print-size --size-sort --radix=d "$elf" \
    | awk '$4 ~ /qc_ring/ && $4 !~ /qc_ring_qemu/ { sum += $2 } END { print sum + 0 }')
[[ $bytes -gt 0 ]] || { echo "no qc-ring symbols found in $elf" >&2; exit 1; }
echo "$target: qc-ring code size $bytes bytes"
