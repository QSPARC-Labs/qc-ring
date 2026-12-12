//! Bare-metal harness for `Ring::mul` and `Ring::mul_vartime` under QEMU.
//!
//! Runs on `riscv32i-unknown-none-elf` (QEMU `virt`) and `thumbv7m-none-eabi`
//! (QEMU `mps2-an385`, a Cortex-M3), and prints, for the HQC and BIKE ring
//! lengths:
//!
//! - **instructions** retired by one `Ring::mul`, and by one
//!   `Ring::mul_vartime` on the same operands. QEMU runs with
//!   `-icount shift=0`, so its virtual clock advances by one nanosecond per
//!   instruction. On RISC-V the harness reads `minstret`, which then counts
//!   exactly. On the Cortex-M3 it reads SysTick, clocked at 25 MHz, so the
//!   count has a resolution of 40 instructions. These are instruction
//!   counts, not cycles: QEMU does not model pipelines or memory.
//! - **stack** used by each call, in bytes, measured by filling the free
//!   stack with a pattern before the call and finding the lowest word that
//!   changed.
//!
//! Before timing, it checks the product on the target against two
//! identities: multiplying by `x` is a one-bit rotation, and
//! `a (b + c) = a b + a c`. It also checks that `Ring::mul_vartime` gives
//! the same product as `Ring::mul`. Output goes through semihosting; the
//! exit status is 0 only if every check passed. Run it with
//! `ct/check-qemu.sh`.
//!
//! At every length the measured `Ring::mul_vartime` must take at most 2/3
//! of the instructions of the measured `Ring::mul`: its table base case
//! takes about half as many, so a call that runs the masked base case
//! instead fails.

#![no_std]
#![no_main]

use core::fmt::Write;
use core::ptr::{addr_of, addr_of_mut};
use qc_ring::Ring;

/// HQC-128/192/256 and BIKE-L1/L3/L5 ring lengths, smallest first.
const LENGTHS: [usize; 6] = [12323, 17669, 24659, 35851, 40973, 57637];
const MAX_R: usize = 57637;
const MAX_WORDS: usize = MAX_R.div_ceil(64);
const MAX_SCRATCH: usize = max_scratch();

const fn max_scratch() -> usize {
    let mut max = 0;
    let mut i = 0;
    while i < LENGTHS.len() {
        let Ok(ring) = Ring::new(LENGTHS[i]) else {
            panic!("invalid ring length")
        };
        if ring.invert_scratch_words() > max {
            max = ring.invert_scratch_words();
        }
        i += 1;
    }
    max
}

struct Buffers {
    a: [u64; MAX_WORDS],
    b: [u64; MAX_WORDS],
    c: [u64; MAX_WORDS],
    t: [u64; MAX_WORDS],
    u: [u64; MAX_WORDS],
    scratch: [u64; MAX_SCRATCH],
}

static mut BUFFERS: Buffers = Buffers {
    a: [0; MAX_WORDS],
    b: [0; MAX_WORDS],
    c: [0; MAX_WORDS],
    t: [0; MAX_WORDS],
    u: [0; MAX_WORDS],
    scratch: [0; MAX_SCRATCH],
};

unsafe extern "C" {
    static _stack_bottom: u32;
    static _stack_top: u32;
}

const PAINT: u32 = 0x5a5a_5a5a;

/// xorshift64, deterministic test data only.
fn fill(words: &mut [u64], state: &mut u64) {
    for w in words {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *w = *state;
    }
}

/// `out = x * a` in the ring: a rotation by one bit.
fn rotate_one(out: &mut [u64], a: &[u64], r: usize) {
    out.fill(0);
    for i in 0..r {
        let j = (i + 1) % r;
        let bit = (a[i / 64] >> (i % 64)) & 1;
        out[j / 64] |= bit << (j % 64);
    }
}

/// `out = a^(2^n)` in the ring, by moving bit `i` to bit `i 2^n mod r`.
fn square_n_scatter(out: &mut [u64], a: &[u64], r: usize, n: usize) {
    let mut step = 1 % r;
    for _ in 0..n {
        step = 2 * step % r;
    }
    out.fill(0);
    let mut j = 0;
    for i in 0..r {
        let bit = (a[i / 64] >> (i % 64)) & 1;
        out[j / 64] ^= bit << (j % 64);
        j = (j + step) % r;
    }
}

/// Clears the padding bits above `x^(r-1)`.
fn trim(words: &mut [u64], r: usize) {
    if !r.is_multiple_of(64) {
        let last = words.len() - 1;
        words[last] &= (1u64 << (r % 64)) - 1;
    }
}

/// Returns the address of the current stack pointer.
#[inline(always)]
fn stack_pointer() -> usize {
    let sp: usize;
    // SAFETY: reads a register; no memory is touched.
    unsafe {
        #[cfg(target_arch = "riscv32")]
        core::arch::asm!("mv {}, sp", out(reg) sp, options(nomem, nostack));
        #[cfg(target_arch = "arm")]
        core::arch::asm!("mov {}, sp", out(reg) sp, options(nomem, nostack));
    }
    sp
}

/// Fills the free stack below the caller's frame with [`PAINT`].
#[inline(never)]
fn paint_stack() {
    let bottom = addr_of!(_stack_bottom) as usize;
    // Leave a margin for this function's own frame.
    let limit = stack_pointer() - 256;
    let mut p = bottom;
    while p < limit {
        // SAFETY: [bottom, limit) is unused stack below the current frame.
        unsafe { core::ptr::write_volatile(p as *mut u32, PAINT) };
        p += 4;
    }
}

/// The lowest stack address written since [`paint_stack`].
fn lowest_touched() -> usize {
    let bottom = addr_of!(_stack_bottom) as usize;
    let mut p = bottom;
    // SAFETY: reads the stack region reserved by the linker script.
    while unsafe { core::ptr::read_volatile(p as *const u32) } == PAINT {
        p += 4;
    }
    p
}

fn mul(ring: &Ring, out: &mut [u64], a: &[u64], b: &[u64], scratch: &mut [u64]) {
    if ring.mul(out, a, b, scratch).is_err() {
        fail("Ring::mul returned an error");
    }
}

fn run() -> bool {
    // SAFETY: single-threaded, and BUFFERS is only used here.
    let bufs = unsafe { &mut *addr_of_mut!(BUFFERS) };
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut ok = true;
    print_line(format_args!(
        "r,words,instructions,stack_bytes,vartime_instructions,vartime_stack_bytes"
    ));
    for &r in &LENGTHS {
        let ring = Ring::new(r).unwrap_or_else(|_| fail("invalid r"));
        let w = ring.words();
        let scratch = &mut bufs.scratch[..ring.scratch_words()];
        let (a, b, c) = (&mut bufs.a[..w], &mut bufs.b[..w], &mut bufs.c[..w]);
        let (t, u) = (&mut bufs.t[..w], &mut bufs.u[..w]);
        fill(a, &mut state);
        fill(b, &mut state);
        fill(c, &mut state);
        trim(a, r);
        trim(b, r);
        trim(c, r);

        // x * a is a rotation by one bit.
        let mut x = [0u64; MAX_WORDS];
        x[0] = if r > 1 { 2 } else { 1 };
        mul(&ring, t, &x[..w], a, scratch);
        rotate_one(u, a, r);
        if t != u {
            print_line(format_args!("r = {r}: x * a is not a rotation"));
            ok = false;
        }

        // a (b + c) = a b + a c.
        mul(&ring, t, a, b, scratch);
        mul(&ring, u, a, c, scratch);
        for (ti, ui) in t.iter_mut().zip(u.iter()) {
            *ti ^= ui;
        }
        for (bi, ci) in b.iter_mut().zip(c.iter()) {
            *bi ^= ci;
        }
        mul(&ring, u, a, b, scratch);
        if t != u {
            print_line(format_args!("r = {r}: a (b + c) != a b + a c"));
            ok = false;
        }

        // One measured call on dense operands.
        paint_stack();
        let sp = stack_pointer();
        let start = counter::read();
        mul(&ring, t, a, b, scratch);
        let instructions = counter::read() - start;
        let stack = sp.saturating_sub(lowest_touched());

        // The same product by mul_vartime, b public.
        paint_stack();
        let sp = stack_pointer();
        let start = counter::read();
        if ring.mul_vartime(u, a, b, scratch).is_err() {
            fail("Ring::mul_vartime returned an error");
        }
        let vartime = counter::read() - start;
        let vartime_stack = sp.saturating_sub(lowest_touched());
        if t != u {
            print_line(format_args!("r = {r}: mul_vartime != mul"));
            ok = false;
        }
        if 3 * vartime > 2 * instructions {
            print_line(format_args!(
                "r = {r}: mul_vartime took {vartime} instructions, more than 2/3 of \
                 the {instructions} of mul"
            ));
            ok = false;
        }
        print_line(format_args!(
            "{r},{w},{instructions},{stack},{vartime},{vartime_stack}"
        ));
    }
    ok &= other_operations(bufs, &mut state);
    ok
}

/// Instructions for `square`, `square_n` (with `n = r / 2`) and `invert` at
/// the BIKE lengths, after checking on the target that `a a^-1 = 1`,
/// `a^2 = a a`, that `square_n` with `n = 1` is `square`, and that the
/// measured `square_n` agrees with moving each bit to its position.
fn other_operations(bufs: &mut Buffers, state: &mut u64) -> bool {
    let mut ok = true;
    print_line(format_args!(
        "r,square_instructions,square_n_instructions,invert_instructions"
    ));
    for r in [12323, 24659, 40973] {
        let ring = Ring::new(r).unwrap_or_else(|_| fail("invalid r"));
        let w = ring.words();
        let scratch = &mut bufs.scratch[..ring.invert_scratch_words()];
        let (a, b) = (&mut bufs.a[..w], &mut bufs.b[..w]);
        let (t, u) = (&mut bufs.t[..w], &mut bufs.u[..w]);
        fill(a, state);
        trim(a, r);
        // Odd weight, so a is invertible unless a multiple of Phi_r.
        if a.iter().map(|x| x.count_ones()).sum::<u32>() % 2 == 0 {
            a[0] ^= 1;
        }

        let start = counter::read();
        if ring.square(t, a).is_err() {
            fail("square returned an error");
        }
        let square = counter::read() - start;
        mul(&ring, u, a, a, scratch);
        if t != u {
            print_line(format_args!("r = {r}: a^2 != a a"));
            ok = false;
        }

        u.fill(u64::MAX);
        if ring.square_n(u, a, 1).is_err() || t != u {
            print_line(format_args!("r = {r}: square_n(a, 1) != a^2"));
            ok = false;
        }
        let start = counter::read();
        if ring.square_n(u, a, r / 2).is_err() {
            fail("square_n returned an error");
        }
        let square_n = counter::read() - start;
        square_n_scatter(b, a, r, r / 2);
        if u != b {
            print_line(format_args!("r = {r}: square_n(a, r / 2) is wrong"));
            ok = false;
        }

        let start = counter::read();
        let invertible = ring.invert(t, a, scratch);
        let invert = counter::read() - start;
        mul(&ring, u, a, t, scratch);
        if invertible != Ok(true) || u[0] != 1 || u[1..].iter().any(|&x| x != 0) {
            print_line(format_args!("r = {r}: a a^-1 != 1"));
            ok = false;
        }
        print_line(format_args!("{r},{square},{square_n},{invert}"));
    }
    ok
}

/// Formats one line into a fixed buffer and prints it.
fn print_line(args: core::fmt::Arguments<'_>) {
    struct Line {
        buf: [u8; 160],
        len: usize,
    }
    impl Write for Line {
        fn write_str(&mut self, s: &str) -> core::fmt::Result {
            for &byte in s.as_bytes() {
                if self.len < self.buf.len() - 2 {
                    self.buf[self.len] = byte;
                    self.len += 1;
                }
            }
            Ok(())
        }
    }
    let mut line = Line {
        buf: [0; 160],
        len: 0,
    };
    let _ = line.write_fmt(args);
    line.buf[line.len] = b'\n';
    line.buf[line.len + 1] = 0;
    semihosting::write0(&line.buf);
}

fn fail(message: &str) -> ! {
    print_line(format_args!("error: {message}"));
    semihosting::exit(false)
}

#[panic_handler]
fn panic(info: &core::panic::PanicInfo<'_>) -> ! {
    print_line(format_args!("panic: {info}"));
    semihosting::exit(false)
}

/// Common entry point after the target's startup code.
extern "C" fn entry() -> ! {
    counter::init();
    let ok = run();
    semihosting::exit(ok)
}

/// Semihosting calls, which QEMU answers when started with
/// `-semihosting-config enable=on`.
mod semihosting {
    const SYS_WRITE0: usize = 0x04;
    const SYS_EXIT: usize = 0x18;
    const ADP_STOPPED_APPLICATION_EXIT: usize = 0x20026;
    const ADP_STOPPED_RUN_TIME_ERROR: usize = 0x20023;

    /// Prints a NUL-terminated string.
    pub(crate) fn write0(s: &[u8]) {
        call(SYS_WRITE0, s.as_ptr() as usize);
    }

    /// Ends the emulation with status 0 if `ok`, otherwise 1.
    pub(crate) fn exit(ok: bool) -> ! {
        let reason = if ok {
            ADP_STOPPED_APPLICATION_EXIT
        } else {
            ADP_STOPPED_RUN_TIME_ERROR
        };
        call(SYS_EXIT, reason);
        // Not reached: QEMU ends the emulation on SYS_EXIT.
        loop {
            core::hint::spin_loop();
        }
    }

    #[cfg(target_arch = "riscv32")]
    fn call(op: usize, arg: usize) -> usize {
        let mut ret = op;
        // SAFETY: the semihosting trap sequence; QEMU handles the call.
        unsafe {
            core::arch::asm!(
                ".option push",
                ".option norvc",
                ".balign 16",
                "slli zero, zero, 0x1f",
                "ebreak",
                "srai zero, zero, 7",
                ".option pop",
                inout("a0") ret,
                in("a1") arg,
                options(nostack),
            );
        }
        ret
    }

    #[cfg(target_arch = "arm")]
    fn call(op: usize, arg: usize) -> usize {
        let mut ret = op;
        // SAFETY: the semihosting breakpoint; QEMU handles the call.
        unsafe {
            core::arch::asm!(
                "bkpt #0xab",
                inout("r0") ret,
                in("r1") arg,
                options(nostack),
            );
        }
        ret
    }
}

#[cfg(target_arch = "riscv32")]
mod counter {
    pub(crate) fn init() {}

    /// Instructions retired, from `minstret`.
    pub(crate) fn read() -> u64 {
        loop {
            let (hi, lo, hi2): (u32, u32, u32);
            // SAFETY: reads machine-mode counters.
            unsafe {
                core::arch::asm!(
                    "csrr {0}, minstreth",
                    "csrr {1}, minstret",
                    "csrr {2}, minstreth",
                    out(reg) hi,
                    out(reg) lo,
                    out(reg) hi2,
                    options(nomem, nostack),
                );
            }
            if hi == hi2 {
                return (u64::from(hi) << 32) | u64::from(lo);
            }
        }
    }
}

#[cfg(target_arch = "riscv32")]
core::arch::global_asm!(
    ".section .text.start, \"ax\"",
    ".global _start",
    "_start:",
    "    la sp, _stack_top",
    "    la t0, {trap}",
    "    csrw mtvec, t0",
    "    call {entry}",
    "1:  j 1b",
    entry = sym entry,
    trap = sym trap,
);

/// Any trap is a failure.
#[cfg(target_arch = "riscv32")]
extern "C" fn trap() -> ! {
    fail("unexpected trap")
}

#[cfg(target_arch = "arm")]
mod counter {
    use core::ptr::{read_volatile, write_volatile};
    use core::sync::atomic::{AtomicU32, Ordering};

    const SYST_CSR: *mut u32 = 0xe000_e010 as *mut u32;
    const SYST_RVR: *mut u32 = 0xe000_e014 as *mut u32;
    const SYST_CVR: *mut u32 = 0xe000_e018 as *mut u32;
    const RELOAD: u32 = 0x00ff_ffff;
    /// Nanoseconds per SysTick tick at 25 MHz, which with `-icount shift=0`
    /// is instructions per tick.
    const INSTRUCTIONS_PER_TICK: u64 = 40;

    pub(crate) static WRAPS: AtomicU32 = AtomicU32::new(0);

    /// Starts SysTick from the processor clock, with its interrupt on.
    pub(crate) fn init() {
        // SAFETY: SysTick registers of the Cortex-M3 system control space.
        unsafe {
            write_volatile(SYST_RVR, RELOAD);
            write_volatile(SYST_CVR, 0);
            write_volatile(SYST_CSR, 0b111);
        }
    }

    /// Instructions since [`init`], to within [`INSTRUCTIONS_PER_TICK`].
    pub(crate) fn read() -> u64 {
        loop {
            let wraps = WRAPS.load(Ordering::SeqCst);
            // SAFETY: as in `init`.
            let current = unsafe { read_volatile(SYST_CVR) };
            if WRAPS.load(Ordering::SeqCst) == wraps {
                let ticks = u64::from(wraps) * u64::from(RELOAD + 1) + u64::from(RELOAD - current);
                return ticks * INSTRUCTIONS_PER_TICK;
            }
        }
    }
}

#[cfg(target_arch = "arm")]
#[unsafe(no_mangle)]
extern "C" fn reset() {
    entry()
}

#[cfg(target_arch = "arm")]
extern "C" fn systick() {
    counter::WRAPS.fetch_add(1, core::sync::atomic::Ordering::SeqCst);
}

#[cfg(target_arch = "arm")]
extern "C" fn fault() {
    fail("processor fault")
}

/// Exception vectors 1 to 15; the linker script puts the initial stack
/// pointer before them.
#[cfg(target_arch = "arm")]
#[unsafe(link_section = ".vectors.rest")]
#[used]
static VECTORS: [Option<extern "C" fn()>; 15] = [
    Some(reset),
    Some(fault),
    Some(fault),
    Some(fault),
    Some(fault),
    Some(fault),
    None,
    None,
    None,
    None,
    Some(fault),
    None,
    None,
    Some(fault),
    Some(systick),
];
