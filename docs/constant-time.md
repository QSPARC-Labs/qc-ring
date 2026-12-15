# Constant time

The full record of what has and has not been checked. The
[crate documentation](https://docs.rs/qc-ring/latest/qc_ring/#constant-time)
summarizes it.

The sequence of operations is designed to depend only on `r` and, for
`Ring::square_n`, the public exponent `n`, never on operand values: no
branches, early exits, or memory indices derived from operands, and no
integer multiply or divide instructions, whose timing depends on their
operands on some cores (such as Cortex-M3 and RV32I). The one exception
is the right operand `public_b` of `Ring::mul_vartime` and
`Ring::mul_acc_vartime`, which selects the table rows that their table
base case reads: it must be public, and the checks below mark it so.
Their left operand, and `out` for `Ring::mul_acc_vartime`, are held to
the same standard as the operands of `Ring::mul`.
The bit masks of the portable base cases and the result mask of
`Ring::invert` pass through `core::hint::black_box`, which keeps the
optimizer from seeing their values. That is best effort, so the compiled
code is checked as listed below.

No instruction is guaranteed to take data-independent time unless the
CPU vendor says so. Intel lists the instructions whose timing it
guarantees not to depend on their data operands (data operand
independent timing, DOIT); PCLMULQDQ is on the list. On CPUs
that enumerate the DOITM control (Intel Core from Ice Lake and Atom from
Gracemont on, in some cases after a microcode update), the guarantee
holds only while that mode is active: while DOITM (bit 0 of MSR
`IA32_UARCH_MISC_CTL`) is set, normally by the operating system, or
inside an SGX enclave, where it is always active.
Earlier cores behave as if it were set. Arm
makes the same guarantee for PMULL, EOR and its other listed
instructions only while `PSTATE.DIT` is set. This crate sets neither:
that is up to the operating system or the caller. What has been checked
(Rust 1.100.1, release):

- **Instructions** (`ct/check-instructions.sh`): the library for
  `thumbv7m-none-eabi`, `thumbv7em-none-eabi`, `riscv32i-unknown-none-elf`
  and `riscv32imc-unknown-none-elf` contains no multiply or divide
  instruction and calls no multiply, divide or shift helper. Passed on
  2026-12-11 on version 0.1.2. A planted multiply and divide were caught
  on Cortex-M3 and RV32I on 2026-12-09, on the code of commit `fd2b223`
  (before the 32-bit comb, the PCLMULQDQ and PMULL base case and
  `mul_vartime`),
  and not planted again since.
- **Valgrind Memcheck** (`ct/check-memcheck.sh`), on
  `x86_64-unknown-linux-gnu` and `i686-unknown-linux-gnu` (which runs the
  32-bit base case): with both operands marked secret, no branch,
  conditional move or memory address depends on them, for `r` = 1, 63, 64,
  65, 127, 1000, 4096 and 17669 with dense, all-zero and sparse operands. A
  planted early exit on a zero word was reported on both targets. The other
  operations, the byte conversions `Ring::load_bytes` and
  `Ring::store_bytes` included, with every element input secret, were
  checked at `r` = 83, 4096 and 12323 (`invert` at 83 and 12323); a planted
  branch in `square_n` was reported. The same holds on x86-64 with the
  PCLMULQDQ base case, in its SSE and VEX encodings (`+pclmulqdq` and
  `+avx2,+pclmulqdq`); a planted branch on an operand word in that base
  case was reported. It holds as well for the default x86-64 build,
  which selects the base case at run time:
  Valgrind's CPU reports PCLMULQDQ, and a Callgrind run confirms that the
  kernel executed; a planted branch in the kernel was reported. The portable
  base case on x86-64 is checked with `--cfg qc_ring_backend="portable"`. In
  all these builds, `Ring::mul_vartime` is checked at the same eight `r`,
  with `a` secret and dense, all-zero or sparse (at most 66 bits set), and
  `public_b` public and dense random; and `Ring::mul_acc_vartime` at `r` =
  83, 4096 and 12323, with `a` and `out` secret and dense random, and
  `public_b` public and dense random. A control passes a secret `public_b`
  to `Ring::mul_vartime` at `r = 1000`. Where the table base case runs
  (the portable builds), the run must finish and every report must be a
  memory address that depends on it, at the row loads of the table base
  case. Where the carry-less multiply runs, `Ring::mul_vartime` is
  `Ring::mul`: the control must not be reported. The harness then runs
  under Callgrind, which records the functions each product ran: in the
  portable builds every call of `Ring::mul_vartime` and
  `Ring::mul_acc_vartime` must run the table base case and no other
  operation may, and elsewhere nothing may run it. `ct/check-memcheck.sh`
  checks all of this. On 2026-12-11, on version 0.1.2, it passed on x86-64 in
  the forced portable build, the default build and the `+pclmulqdq` and
  `+avx2,+pclmulqdq` builds, and on `i686` (with 32-bit C libraries taken
  from an Ubuntu 24.04 image); the control gave 63 reports on both portable
  targets, all of that kind. It failed, as it must, with the products of
  `mul_vartime` and `mul_acc_vartime` on 28 words or more sent to the masked
  base case. A planted load at an address that depends on `a` in the table
  base case was reported (x86-64, earlier the same day). The results above
  for the operations other than `mul_vartime` and `mul_acc_vartime`, and the
  planted faults in them, date from before `mul_vartime` was added; the runs
  of 2026-12-11 repeat the clean checks, not the planted faults.
- **BINSEC** (`ct/check-checkct.sh`, through cargo-checkct), on the compiled
  code for `thumbv7m-none-eabi`, `riscv32i-unknown-none-elf` and
  `x86_64-unknown-linux-gnu`: with every element input secret, no branch,
  memory address, or multiply or divide operand depends on them, for `mul`,
  `mul_acc`, `square`, `square_n` and `invert` at `r = 83` and `mul` at `r =
  17669`. On x86-64 three builds are checked: the default build with CPUID
  reporting PCLMULQDQ, where the analysis of each product must reach a
  carry-less multiply of the kernel, the same build with CPUID reporting
  nothing (the portable fallback), and `+pclmulqdq`. Planted branches in
  `square` and in the Karatsuba recursion, and a planted multiply, were
  reported on both 32-bit targets, and a planted branch in the PCLMULQDQ
  base case on x86-64, in the default and `+pclmulqdq` builds. The script
  also checks `mul_vartime` (at `r = 83` and 17669) and `mul_acc_vartime`
  (at 83) with `public_b` public and unknown to the analysis, so that the
  result holds for every value of it. A control that passes a secret
  `public_b` must be reported only as memory accesses in the table base case
  on both 32-bit targets and in the x86-64 fallback run, and not at all in
  the x86-64 runs where the carry-less multiply runs; the control with a
  secret exponent must be reported only as branches in `square_n` or the
  power module. Each entry point that must be secure is also run with BINSEC
  asked to reach the panic handler and a marker called as the entry point's
  last step: the check fails unless only the marker is reached, so that no
  entry point passes by failing early on a buffer length, and BINSEC must
  exit with success. That run also has goals on the table base case: where
  it runs, `mul_vartime`, `mul_vartime_hqc` and `mul_acc_vartime` must reach
  it and no other secure entry point may, and in the x86-64 runs with the
  carry-less multiply none may. The exponent control is run with the same
  goals and must not reach the table either, but its run stops at its first
  leak, so this covers only what it executes before that leak. The portable
  `control_secret_b` reaches the table by design: it is the control that
  must be reported there. On 2026-12-11, on version 0.1.2, with BINSEC 0.11.3
  and cargo-checkct at the revision CI pins, all of this passed in the three
  runs on all three targets; the exponent control was reported in
  `power::frobenius_odd` on the 32-bit targets and in `square_n` on x86-64.
  It failed, as it must, with `mul_vartime` at `r = 17669` sent to the
  masked base case. The planted faults listed above were run on an earlier
  version of this code, before run-time selection, and not repeated.
- **Intel's DOIT list** (`ct/check-doit.sh`): every instruction of the
  x86-64 library built with `+pclmulqdq` is on the list, apart from
  jumps, calls and returns, which the checks above cover. The same holds
  for the default build, leaving out the feature detection (CPUID, on no
  data) and the code that runs only on CPUs without PCLMULQDQ (the
  portable and table base cases and the recursion over them); the
  portable base case uses ANDPD, ORPD and XORPD, not on the list. Built
  with AVX (`+avx2` or `-C target-cpu=native`), the compiler also moves
  and zeroes data with VMOVUPS, VMOVAPS and VXORPS, which are not on the
  list, though their SSE forms are. The default and `+pclmulqdq` checks
  passed on 2026-12-11 on version 0.1.2.
- **Bare metal under QEMU** (`ct/check-qemu.sh`), on
  `riscv32i-unknown-none-elf` and `thumbv7m-none-eabi`: the products of
  `mul` and `mul_vartime` are checked on the target, and instructions
  per call are reported. At every length the measured `mul_vartime`
  must take at most 2/3 of the instructions of the measured `mul`. This
  compares the cost of the two calls, not which functions ran (BINSEC
  shows the table is reached on these targets, and Callgrind on x86-64
  and i686). Passed on 2026-12-11 on version 0.1.2 with QEMU 8.2.2, and
  failed with each of two tested changes that send `mul_vartime` to the
  masked base case: at r = 57637 only, and at every length.
- **Assembly, by hand,** on `thumbv7m-none-eabi`: masks are built
  without branches, and the conditional branches seen test lengths, loop
  counters or bounds. This was a pattern review, on 2026-12-10, of the
  compiler output for the code of commit `036729c`, before the
  PCLMULQDQ and PMULL base case and `mul_vartime` were added, not a
  proof. Adding `mul_vartime` changed the inlining, and so the compiled
  code, of `mul`, which has not been reviewed again; another compiler
  version may differ too. To repeat it, run
  `cargo rustc --release --lib --target <target> -- --emit asm`. The
  table base case of `mul_vartime` has not been reviewed this way.
- **Timing, dudect-style** (`examples/ct_timing.rs`), 2026-12-10, on the
  code before `mul_vartime` was added, on an
  Intel Core Ultra 5 238V (x86-64), one core pinned, Rust 1.100.1, for
  the portable and `+pclmulqdq` builds, each with and without a 4 MB
  cache eviction before every call. Inputs are staged in batches, the
  same way for both classes. `Ring::mul`, `Ring::mul_acc`,
  `Ring::square` and `Ring::square_n` were timed at `r = 17669` with
  60,000 samples, and `Ring::invert` at `r = 12323` with 4,000. The
  harness has two controls: `leak` (an operation that skips an all-zero
  input, which must be flagged) and `null` (the same input in both
  classes, which must not be).
  - Every `leak` control was flagged (|t| 1,494 to 10,933 over 8 runs),
    and the `null` controls stayed below |t| 2.22.
  - All-zero, dense and sparse inputs for `mul`, dense for `mul_acc`,
    `square` and `square_n`, and sparse of weight 71 for `invert`: no
    leak detected in 32 runs, largest |t| 2.34. A cold-cache flag that
    the earlier harness gave for the `+pclmulqdq` build does not appear
    with the current one. Whether DOITM was set was not checked (reading
    the MSR needs root).
  - After `square_n` changed to gathering its output, `square_n` (zero,
    dense and sparse) and `invert` (zero and sparse) were timed again in
    the same setup: no leak detected in 14 runs, largest |t| 2.46. Their
    `leak` controls were flagged (|t| 4,429 to 70,043 over 8 runs) and
    their `null` controls stayed at or below |t| 2.27.
  - On version 0.1.2, 2026-12-11, for the portable and default builds,
    with and without the eviction: `mul` (all-zero, dense and sparse),
    `mul_acc` (dense), `Ring::mul_vartime` (all-zero, dense and
    sparse), `Ring::mul_acc_vartime` (dense), `square` and `square_n`
    (dense) and `invert` (all-zero and sparse), with `null` and `leak`
    controls for `mul`, `mul_vartime` and `invert`. The right operand of
    `mul_vartime` and `mul_acc_vartime` was the same public value in both
    classes, so these runs say nothing about it; its timing is not
    claimed to be constant. Every `leak` control was flagged (|t| 1,942
    to 10,141 over 12 runs), `invert` with an all-zero input was flagged
    in the portable build (next item), and the 58 other runs, `null`
    controls included, gave no leak (largest |t| 2.69).
  - That case was flagged in all 8 portable runs at the normal clock on
    2026-12-11 and 2026-12-12 (|t| 5.08 to 7.72), with DOITM set or not,
    while one `mul` on an all-zero input was not. With turbo off and the
    P-state limits set to hold the clock at its base frequency, it gave
    no leak in 4 runs (largest |t| 1.49), and its `leak` control was
    still flagged (|t| 21,362) and its `null` control was not
    (|t| 0.34). The likely cause is the CPU's frequency scaling, which
    Memcheck and BINSEC do not model: the clock follows the power draw,
    which depends on the data (the Hertzbleed effect). These runs did
    not measure the clock or the power draw, and the statistic does not
    say which class was faster. Constant-time code does not prevent such
    an effect. The default build, whose `invert` takes 0.17 ms instead of
    2.7 ms, was not flagged (|t| 0.86 and 0.70). Why the 2026-12-10 runs
    above did not flag this case is not known.
  - AArch64: the evidence is the `timing-aarch64` CI job, which runs `mul`,
    `mul_acc`, `square`, `square_n` and `invert` in every mode on a GitHub
    macOS runner (the PMULL base case, where `mul_vartime` is `mul`) with
    DIT off and on, if the CPU has DIT. Version 0.1.0 timed an all-zero `b`
    differently from a random `b` (|t| 7.35 and 8.05) on one Apple CPU with
    DIT off, with the harness before inputs were staged. With the staged
    harness, the 12 runs of the job on 2026-12-11, on 12 revisions before
    `mul_vartime` was added (11 on an Apple M1 and one on an M2 Pro, both
    virtual, all with DIT), passed, and the all-zero cases gave |t| 2.68 at
    most with DIT off. Results from a shared virtual machine are weak
    evidence either way, and the cause of the 0.1.0 result is not known.

The secrets of HQC and BIKE are sparse, so most of their words are zero.
On AArch64, set DIT before multiplying secret operands where the CPU
supports it, and do not rely on this crate alone until it has been
measured on the deployed CPU. On a CPU that changes its clock with its
power draw, the time of a long computation can depend on its data
whatever the code does; where that matters, hold the clock at a fixed
frequency.
