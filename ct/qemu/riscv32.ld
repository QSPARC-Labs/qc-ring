/* QEMU `virt` machine: RAM at 0x80000000, entered in machine mode. */
MEMORY { RAM : ORIGIN = 0x80000000, LENGTH = 16M }
ENTRY(_start)
SECTIONS {
    .text : { KEEP(*(.text.start)) *(.text .text.*) } > RAM
    .rodata : { *(.rodata .rodata.* .srodata .srodata.*) } > RAM
    .data : { *(.data .data.* .sdata .sdata.*) } > RAM
    .bss (NOLOAD) : { *(.bss .bss.* .sbss .sbss.* COMMON) } > RAM
    . = ALIGN(16);
    _stack_bottom = .;
    . += 256K;
    _stack_top = .;
}
