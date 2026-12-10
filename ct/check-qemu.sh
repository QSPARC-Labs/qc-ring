#!/usr/bin/env bash
# Run Ring::mul bare metal under QEMU (ct/qemu): check the product on the
# target, then print instructions and stack per call and the code size of
# the library.
#
# Usage: ct/check-qemu.sh <riscv32i-unknown-none-elf | thumbv7m-none-eabi>
# Needs qemu-system-riscv32 or qemu-system-arm, and the llvm-tools rustup
# component for the code size.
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
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cargo rustc --quiet --locked --release --target "$target" --target-dir "$work/target" \
    -- -D warnings -C "link-arg=-T$PWD/$script"
elf=$work/target/$target/release/qc-ring-qemu

"${qemu[@]}" -nographic -icount shift=0 \
    -semihosting-config enable=on,target=native -kernel "$elf"

nm="$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | sed -n 's/^host: //p')/bin/llvm-nm"
if [[ -x $nm ]]; then
    bytes=$("$nm" --print-size --size-sort --radix=d "$elf" \
        | awk '$4 ~ /qc_ring/ && $4 !~ /qc_ring_qemu/ { sum += $2 } END { print sum + 0 }')
    echo "$target: qc-ring code size $bytes bytes"
fi
