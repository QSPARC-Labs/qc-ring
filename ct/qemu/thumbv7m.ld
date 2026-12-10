/* QEMU `mps2-an385` (Cortex-M3): code at 0, RAM at 0x20000000. */
MEMORY {
    CODE : ORIGIN = 0x00000000, LENGTH = 4M
    RAM : ORIGIN = 0x20000000, LENGTH = 4M
}
ENTRY(reset)
SECTIONS {
    .vectors : { LONG(_stack_top); KEEP(*(.vectors.rest)) } > CODE
    .text : { *(.text .text.*) } > CODE
    .rodata : { *(.rodata .rodata.*) } > CODE
    .data : { *(.data .data.*) } > RAM
    .bss (NOLOAD) : { *(.bss .bss.* COMMON) } > RAM
    . = ALIGN(8);
    _stack_bottom = .;
    . += 256K;
    _stack_top = .;
}
