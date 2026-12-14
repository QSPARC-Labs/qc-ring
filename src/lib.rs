//! Arithmetic in the ring GF(2)\[x\]/(x^r - 1).
//!
//! Multiplying by an element of this ring is multiplying by an `r x r` binary
//! circulant matrix, the core operation of quasi-cyclic code-based schemes
//! such as HQC and BIKE.
//!
//! # Operations
//!
//! All on caller-provided buffers, with no allocation:
//!
//! - Products, chosen by what they do with `out` and whether `b` is public:
//!
//!   | Result | Both operands may be secret | `b` must be public |
//!   |---|---|---|
//!   | `out = a b` | [`Ring::mul`] | [`Ring::mul_vartime`] |
//!   | `out = out + a b` | [`Ring::mul_acc`] | [`Ring::mul_acc_vartime`] |
//!
//!   The `vartime` methods are faster where the portable base case would
//!   run, and there their memory addresses depend on `b`.
//! - [`Ring::square`] and [`Ring::square_n`]: `a^2` and `a^(2^n)`, which
//!   only move coefficients and need no scratch.
//! - [`Ring::invert`]: `a^-1`, for prime `r` with 2 primitive mod `r`, as
//!   in BIKE.
//! - [`Ring::load_bytes`] and [`Ring::store_bytes`]: the little-endian byte
//!   encoding of HQC and BIKE.
//!
//! # Representation
//!
//! A ring element is a slice of `ceil(r / 64)` words. The coefficient of
//! `x^i` is bit `i % 64` of word `i / 64`, counting bit 0 as the least
//! significant. Loading bytes into words little-endian and words into a
//! slice in order gives the usual packed bit-vector layout.
//!
//! The last word has `64 * words - r` padding bits above `x^(r-1)`.
//! Every operation **ignores** padding bits of its inputs and **clears**
//! them in its output.
//!
//! # Example
//!
//! [`Ring::new`] is a `const fn`, so buffer sizes can be fixed at compile
//! time and no allocation is needed.
//!
//! ```
//! use qc_ring::Ring;
//!
//! const RING: Ring = match Ring::new(65) {
//!     Ok(ring) => ring,
//!     Err(_) => panic!("r = 65 is valid"),
//! };
//! let mut out = [0u64; RING.words()]; // two words per element
//! let mut scratch = [0u64; RING.scratch_words()];
//! // x^64 * x = x^65 = 1 in this ring.
//! RING.mul(&mut out, &[0, 1], &[2, 0], &mut scratch)?;
//! assert_eq!(out, [1, 0]);
//! # Ok::<(), qc_ring::Error>(())
//! ```
//!
//! # HQC
//!
//! HQC-1 works in the ring with `r = 17669`. A public key holds a seed,
//! from which `h` is expanded, and `s = x + h y`. Encryption computes
//! `u = r1 + h r2` and `v`, the encoded message plus `s r2 + e`, truncated.
//! [`Ring::mul_acc`] adds a product into a buffer that already holds the
//! other terms, so each product is one call, and since `h` and `s` are
//! public, [`Ring::mul_acc_vartime`] can take them as its public operand.
//! Expanding `h`, sampling the sparse vectors, encoding the message and
//! truncating `v` are up to the scheme.
//!
//! ```
//! use qc_ring::Ring;
//!
//! const HQC1: Ring = match Ring::new(17669) {
//!     Ok(ring) => ring,
//!     Err(_) => panic!("r = 17669 is valid"),
//! };
//! const W: usize = HQC1.words();
//! let mut scratch = [0u64; HQC1.scratch_words()];
//!
//! // The scheme expands `h` from the public seed; here `h` is x^2 + 1.
//! let mut h_bytes = [0u8; HQC1.bytes()];
//! h_bytes[0] = 0b101;
//! let mut h = [0u64; W];
//! HQC1.load_bytes(&mut h, &h_bytes)?;
//!
//! // Sparse secrets from the scheme's sampler; here r1 = x and r2 = 1.
//! let (mut r1, mut r2) = ([0u64; W], [0u64; W]);
//! r1[0] = 0b10;
//! r2[0] = 1;
//!
//! // u = r1 + h r2: start from r1, then add the product. h is public,
//! // r2 secret.
//! let mut u = r1;
//! HQC1.mul_acc_vartime(&mut u, &r2, &h, &mut scratch)?;
//! assert_eq!(u[0], 0b111);
//!
//! let mut u_bytes = [0u8; HQC1.bytes()];
//! HQC1.store_bytes(&mut u_bytes, &u)?;
//! # Ok::<(), qc_ring::Error>(())
//! ```
//!
//! # BIKE
//!
//! BIKE-L1 works in the ring with `r = 12323`, and key generation sets
//! `h = h1 h0^-1`. [`Ring::invert`] supports every BIKE length; the test
//! suite checks this against the official known-answer keys.
//!
//! ```
//! use qc_ring::Ring;
//!
//! const BIKE1: Ring = match Ring::new(12323) {
//!     Ok(ring) => ring,
//!     Err(_) => panic!("r = 12323 is valid"),
//! };
//! const W: usize = BIKE1.words();
//!
//! // h0 and h1 come from the scheme's sampler, with odd weight. Here
//! // h0 = 1 + x + x^2 and h1 = x.
//! let (mut h0, mut h1) = ([0u64; W], [0u64; W]);
//! h0[0] = 0b111;
//! h1[0] = 0b10;
//!
//! let mut h0_inv = [0u64; W];
//! let mut scratch = [0u64; BIKE1.invert_scratch_words()];
//! let invertible = BIKE1.invert(&mut h0_inv, &h0, &mut scratch)?;
//! // h0 has odd weight and is not all ones, so it is invertible.
//! assert!(invertible);
//!
//! let mut h = [0u64; W];
//! BIKE1.mul(&mut h, &h1, &h0_inv, &mut scratch)?;
//!
//! // Check: h h0 = h1.
//! let mut check = [0u64; W];
//! BIKE1.mul(&mut check, &h, &h0, &mut scratch)?;
//! assert_eq!(check, h1);
//! # Ok::<(), qc_ring::Error>(())
//! ```
//!
//! # Algorithm
//!
//! The product comes from Toom-3 on 64-bit words from 28 words up
//! (Bodrato's points 0, 1, x, x + 1 and infinity, so that it needs only XOR
//! and shifts) and recursive Karatsuba below that. The top Toom-3 level
//! reduces each of its five partial products modulo `x^r - 1` into `out` as
//! soon as it is known, so the full product is never stored, and the
//! padding bits of the operands are masked as they are read rather than in
//! copies. The levels below keep part of their work in their own output
//! (for Karatsuba, Thomé's layout). The base case depends on the target's
//! word size:
//!
//! - 64-bit targets: masked shift-and-add on up to 8 words, written so the
//!   compiler can vectorize it.
//! - 32-bit targets: the comb method on 32-bit words, up to 3 64-bit words,
//!   so that no 64-bit shift has to be emulated. On Arm, 3-word operands
//!   take one Karatsuba step over three 3-word combs, which fit in its
//!   registers.
//!
//! Instructions and stack per `mul` under QEMU 8.2.2 (`ct/check-qemu.sh`,
//! Rust 1.100.1, release, this version, 2026-12-11), and the scratch it
//! needs on these 32-bit targets ([`Ring::scratch_words`]):
//!
//! | `r` | RV32I | Cortex-M3 | Stack, RV32I | Stack, Cortex-M3 | Scratch |
//! |---|---|---|---|---|---|
//! | 12323 | 3.53 M | 3.93 M | 1040 B | 1060 B | 5648 B |
//! | 17669 | 5.92 M | 6.57 M | 1072 B | 1052 B | 8304 B |
//! | 24659 | 9.41 M | 11.1 M | 1092 B | 1088 B | 11456 B |
//! | 35851 | 17.3 M | 19.3 M | 1184 B | 1196 B | 16528 B |
//! | 40973 | 20.4 M | 23.0 M | 1204 B | 1232 B | 18912 B |
//! | 57637 | 33.6 M | 37.6 M | 1236 B | 1224 B | 26720 B |
//!
//! In the same runs, `invert` took 63.0 M (RV32I) and 70.7 M (Cortex-M3)
//! instructions at r = 12323, and 420 M and 476 M at r = 40973.
//! [`Ring::mul_vartime`], whose table is on the stack, used 1696 to 1964
//! bytes of stack on RV32I and 1604 to 1824 on Cortex-M3 across the six
//! lengths.
//!
//! These are instruction counts, not cycles: QEMU does not model the
//! pipeline or memory of a real core.
//!
//! ## Carry-less multiply
//!
//! Where the CPU has a carry-less multiply instruction, the base case uses
//! it instead, on up to 20 words, and the product is Karatsuba alone:
//! Toom-3 over this base case was slower at every length measured. The top
//! Karatsuba level then reduces its three partial products into `out` as
//! they are known, as the top Toom-3 level does, and operand padding is
//! masked as it is read, down to the base case. The instruction is
//! PCLMULQDQ on x86-64 and PMULL on AArch64.
//!
//! The choice is made at compile time when the build enables the target
//! feature: `-C target-feature=+pclmulqdq` or a `-C target-cpu` that has it
//! (such as `native` on most x86-64 CPUs since 2010), or the `aes` feature on
//! AArch64, which Rust's `aarch64-apple-darwin` target enables by default.
//! The build then runs only on CPUs with the instruction, and makes no check.
//!
//! Otherwise the choice is made at run time, through the `cpufeatures`
//! crate, on x86-64 with an operating system (CPUID; not SGX or UEFI) and on
//! 64-bit AArch64 Linux and Android (`getauxval`, which links the C library
//! through `libc`; not ILP32). The answer is cached in an atomic: the CPU is
//! queried on the first product, or by each of several threads that make
//! their first products at the same time, and later products read the
//! cached answer and choose the base case from it. The choice depends only
//! on the CPU, never on the operands. Other targets, and CPUs without the
//! instruction, use the portable base case, and with run-time selection
//! [`Ring::scratch_words`] covers both.
//!
//! Build with `--cfg qc_ring_backend="portable"` (for example
//! `RUSTFLAGS='--cfg qc_ring_backend="portable"'`) to use the portable base
//! case on every CPU, without the run-time check and without any `unsafe`
//! code in the crate.
//!
//! The base case splits the operands into lanes of two words and multiplies
//! each pair of lanes with three carry-less multiplies (one Karatsuba step).
//! Its `unsafe` blocks call `core::arch` intrinsics on values, and the
//! kernel compiled for the instruction.
//!
//! Median time per call on x86-64 (Intel Core Ultra 5 238V, Rust 1.100.1,
//! one core pinned, 2026-12-11, this version), the middle of three runs
//! of `examples/bench.rs`:
//!
//! ```text
//! taskset -c 2 cargo run --release --example bench -- [vartime | invert | square_n] r...
//! ```
//!
//! The first column is the build with `--cfg qc_ring_backend="portable"`,
//! the second the build with `-C target-feature=+pclmulqdq`; in each
//! column, the medians of the three runs differed by up to 9%:
//!
//! | `r` | `mul`, portable | `mul`, PCLMULQDQ |
//! |---|---|---|
//! | 12323 | 153 us | 4.0 us |
//! | 17669 | 257 us | 7.0 us |
//! | 24659 | 472 us | 12.7 us |
//! | 35851 | 739 us | 23.1 us |
//! | 40973 | 928 us | 28.1 us |
//! | 57637 | 1.50 ms | 48.5 us |
//!
//! The medians of the default build, which selects the base case at run
//! time, were within 2% of those of the PCLMULQDQ build at each of these
//! lengths.
//!
//! In the same runs, `invert` took 0.17, 0.46 and 0.93 ms at r = 12323,
//! 24659 and 40973 with PCLMULQDQ, in the default build as well, against
//! 2.72, 9.21 and 19.1 ms in the portable build.
//!
//! ## Public operand
//!
//! [`Ring::mul_vartime`] and [`Ring::mul_acc_vartime`] run the same
//! recursion as [`Ring::mul`] over another base case wherever the portable
//! base case would run: in builds without the carry-less multiply, and in
//! builds that select it at run time on CPUs without it. Where the
//! carry-less multiply runs, they are [`Ring::mul`] and [`Ring::mul_acc`].
//! For pieces `a` and `b` of up to 8 words (3 on 32-bit targets), the table
//! base case fills a table with the 16 products of `a` by the polynomials
//! of degree below 4, then, for each 4-bit window of `b` from the top,
//! shifts the sum by 4 bits and adds the rows the windows select (the comb
//! method with a window of 4 bits). The rows hold secret data; only their
//! addresses depend on `b`. Every level of the recursion, Toom-3 and
//! Karatsuba, splits, evaluates and sums the two operands separately, so
//! the pieces of `b` are sums of shifted words of `public_b`, and public,
//! and `a` only moves through XOR and shifts by public amounts. The table
//! is built from the operand that may be secret, not indexed by it:
//! building it from `public_b` and indexing it by `a` would cost the same
//! but put the secret in the addresses. Words are 32 bits on 32-bit
//! targets, as in the portable base case.
//!
//! Median time per call on x86-64 with the portable base case forced (the
//! same runs as above):
//!
//! | `r` | `mul`, portable | `mul_vartime`, portable |
//! |---|---|---|
//! | 12323 | 153 us | 27.2 us |
//! | 17669 | 257 us | 50.7 us |
//! | 24659 | 472 us | 80.2 us |
//! | 35851 | 739 us | 139 us |
//! | 40973 | 928 us | 162 us |
//! | 57637 | 1.50 ms | 287 us |
//!
//! That is 4.9 to 5.9 times faster, run by run. With PCLMULQDQ, `mul_vartime`
//! is `mul`, and its medians were within 5% of those of `mul` in the default
//! build. In the QEMU runs of the instruction table under Algorithm, `mul` took
//! 1.89 to 2.17 times as many instructions as `mul_vartime` on RV32I and 2.13
//! to 2.36 times as many on Cortex-M3, at each of its six lengths. With both in
//! one program the library code is 13.3 KB larger on RV32I (30,236 bytes
//! against 16,892 for the code before `mul_vartime`, both built the same day)
//! and 11.5 KB larger on Cortex-M3 (27,898 against 16,378).
//!
//! ## Powers of two
//!
//! [`Ring::square_n`] permutes coefficients: for odd `r`, coefficient `j`
//! of `a^(2^n)` is coefficient `j 2^-n mod r` of `a`, so each output word
//! is gathered from its source bits and written once (Drucker, Gueron and
//! Kostic, "Fast polynomial inversion for post quantum QC-MDPC
//! cryptography", CSCML 2020). The source positions are computed by
//! additions mod `r`, not stored. [`Ring::invert`] squares repeatedly
//! instead for exponents below 8, where that is cheaper. Median time of
//! `square_n` with `n = r / 2` (`examples/bench.rs square_n`, the PCLMULQDQ
//! build in the same runs as the x86-64 table above), and instructions
//! under QEMU (this version, 2026-12-11, as above):
//!
//! | `r` | x86-64 | RV32I | Cortex-M3 |
//! |---|---|---|---|
//! | 12323 | 6.9 us | 260 k | 341 k |
//! | 24659 | 14.9 us | 521 k | 680 k |
//! | 40973 | 25.2 us | 868 k | 1.13 M |
//!
//! The medians of the portable and default builds were within 5% of these
//! times.
//!
//! # Constant time
//!
//! The sequence of operations is designed to depend only on `r` and, for
//! [`Ring::square_n`], the public exponent `n`, never on operand values: no
//! branches, early exits, or memory indices derived from operands, and no
//! integer multiply or divide instructions, whose timing depends on their
//! operands on some cores (such as Cortex-M3 and RV32I). The one exception
//! is the right operand `public_b` of [`Ring::mul_vartime`] and
//! [`Ring::mul_acc_vartime`], which selects the table rows that their table
//! base case reads: it must be public, and the checks below mark it so.
//! Their left operand, and `out` for [`Ring::mul_acc_vartime`], are held to
//! the same standard as the operands of [`Ring::mul`].
//! The bit masks of the portable base cases and the result mask of
//! [`Ring::invert`] pass through [`core::hint::black_box`], which keeps the
//! optimizer from seeing their values. That is best effort, so the compiled
//! code is checked as listed below.
//!
//! No instruction is guaranteed to take data-independent time unless the
//! CPU vendor says so. Intel lists the instructions whose timing it
//! guarantees not to depend on their data operands (data operand
//! independent timing, DOIT); PCLMULQDQ is on the list. On CPUs
//! that enumerate the DOITM control (Ice Lake and later cores), the
//! guarantee holds only while the operating system has set DOITM (bit 0 of
//! MSR `IA32_UARCH_MISC_CTL`); earlier cores behave as if it were set. Arm
//! makes the same guarantee for PMULL, EOR and its other listed
//! instructions only while `PSTATE.DIT` is set. This crate sets neither:
//! that is up to the operating system or the caller. What has been checked
//! (Rust 1.100.1, release):
//!
//! - **Instructions** (`ct/check-instructions.sh`): the library for
//!   `thumbv7m-none-eabi`, `thumbv7em-none-eabi`, `riscv32i-unknown-none-elf`
//!   and `riscv32imc-unknown-none-elf` contains no multiply or divide
//!   instruction and calls no multiply, divide or shift helper. Passed on
//!   2026-12-11 on this version. A planted multiply and divide were caught
//!   on Cortex-M3 and RV32I on 2026-12-09, on the code of commit `fd2b223`
//!   (before the 32-bit comb, the PCLMULQDQ and PMULL base case and
//!   `mul_vartime`),
//!   and not planted again since.
//! - **Valgrind Memcheck** (`ct/check-memcheck.sh`), on
//!   `x86_64-unknown-linux-gnu` and `i686-unknown-linux-gnu` (which runs the
//!   32-bit base case): with both operands marked secret, no branch,
//!   conditional move or memory address depends on them, for `r` = 1, 63, 64,
//!   65, 127, 1000, 4096 and 17669 with dense, all-zero and sparse operands. A
//!   planted early exit on a zero word was reported on both targets. The other
//!   operations, with every element input secret, were checked at `r` = 83,
//!   4096 and 12323 (`invert` at 83 and 12323); a planted branch in `square_n`
//!   was reported. The same holds on x86-64 with the PCLMULQDQ base case, in
//!   its SSE and VEX encodings (`+pclmulqdq` and `+avx2,+pclmulqdq`); a planted
//!   branch on an operand word in that base case was reported. It holds as well
//!   for the default x86-64 build, which selects the base case at run time:
//!   Valgrind's CPU reports PCLMULQDQ, and a Callgrind run confirms that the
//!   kernel executed; a planted branch in the kernel was reported. The portable
//!   base case on x86-64 is checked with `--cfg qc_ring_backend="portable"`. In
//!   all these builds, [`Ring::mul_vartime`] is checked at the same eight `r`,
//!   with `a` secret and dense, all-zero or sparse (at most 66 bits set), and
//!   `public_b` public and dense random; and [`Ring::mul_acc_vartime`] at `r` =
//!   83, 4096 and 12323, with `a` and `out` secret and dense random, and
//!   `public_b` public and dense random. A control passes a secret `public_b`
//!   to [`Ring::mul_vartime`] at `r = 1000`. Where the table base case runs
//!   (the portable builds), the run must finish and every report must be a
//!   memory address that depends on it, at the row loads of the table base
//!   case. Where the carry-less multiply runs, [`Ring::mul_vartime`] is
//!   [`Ring::mul`]: the control must not be reported. The harness then runs
//!   under Callgrind, which records the functions each product ran: in the
//!   portable builds every call of [`Ring::mul_vartime`] and
//!   [`Ring::mul_acc_vartime`] must run the table base case and no other
//!   operation may, and elsewhere nothing may run it. `ct/check-memcheck.sh`
//!   checks all of this. On 2026-12-11, on this version, it passed on x86-64 in
//!   the forced portable build, the default build and the `+pclmulqdq` and
//!   `+avx2,+pclmulqdq` builds, and on `i686` (with 32-bit C libraries taken
//!   from an Ubuntu 24.04 image); the control gave 63 reports on both portable
//!   targets, all of that kind. It failed, as it must, with the products of
//!   `mul_vartime` and `mul_acc_vartime` on 28 words or more sent to the masked
//!   base case. A planted load at an address that depends on `a` in the table
//!   base case was reported (x86-64, earlier the same day). The results above
//!   for the operations other than `mul_vartime` and `mul_acc_vartime`, and the
//!   planted faults in them, date from before `mul_vartime` was added; the runs
//!   of 2026-12-11 repeat the clean checks, not the planted faults.
//! - **BINSEC** (`ct/check-checkct.sh`, through cargo-checkct), on the compiled
//!   code for `thumbv7m-none-eabi`, `riscv32i-unknown-none-elf` and
//!   `x86_64-unknown-linux-gnu`: with every element input secret, no branch,
//!   memory address, or multiply or divide operand depends on them, for `mul`,
//!   `mul_acc`, `square`, `square_n` and `invert` at `r = 83` and `mul` at `r =
//!   17669`. On x86-64 three builds are checked: the default build with CPUID
//!   reporting PCLMULQDQ, where the analysis of each product must reach a
//!   carry-less multiply of the kernel, the same build with CPUID reporting
//!   nothing (the portable fallback), and `+pclmulqdq`. Planted branches in
//!   `square` and in the Karatsuba recursion, and a planted multiply, were
//!   reported on both 32-bit targets, and a planted branch in the PCLMULQDQ
//!   base case on x86-64, in the default and `+pclmulqdq` builds. The script
//!   also checks `mul_vartime` (at `r = 83` and 17669) and `mul_acc_vartime`
//!   (at 83) with `public_b` public and unknown to the analysis, so that the
//!   result holds for every value of it. A control that passes a secret
//!   `public_b` must be reported only as memory accesses in the table base case
//!   on both 32-bit targets and in the x86-64 fallback run, and not at all in
//!   the x86-64 runs where the carry-less multiply runs; the control with a
//!   secret exponent must be reported only as branches in `square_n` or the
//!   power module. Each entry point that must be secure is also run with BINSEC
//!   asked to reach the panic handler and a marker called as the entry point's
//!   last step: the check fails unless only the marker is reached, so that no
//!   entry point passes by failing early on a buffer length, and BINSEC must
//!   exit with success. That run also has goals on the table base case: where
//!   it runs, `mul_vartime`, `mul_vartime_hqc` and `mul_acc_vartime` must reach
//!   it and no other secure entry point may, and in the x86-64 runs with the
//!   carry-less multiply none may. The exponent control is run with the same
//!   goals and must not reach the table either, but its run stops at its first
//!   leak, so this covers only what it executes before that leak. The portable
//!   `control_secret_b` reaches the table by design: it is the control that
//!   must be reported there. On 2026-12-11, on this version, with BINSEC 0.11.3
//!   and cargo-checkct at the revision CI pins, all of this passed in the three
//!   runs on all three targets; the exponent control was reported in
//!   `power::frobenius_odd` on the 32-bit targets and in `square_n` on x86-64.
//!   It failed, as it must, with `mul_vartime` at `r = 17669` sent to the
//!   masked base case. The planted faults listed above were run on an earlier
//!   version of this code, before run-time selection, and not repeated.
//! - **Intel's DOIT list** (`ct/check-doit.sh`): every instruction of the
//!   x86-64 library built with `+pclmulqdq` is on the list, apart from
//!   jumps, calls and returns, which the checks above cover. The same holds
//!   for the default build, leaving out the feature detection (CPUID, on no
//!   data) and the code that runs only on CPUs without PCLMULQDQ (the
//!   portable and table base cases and the recursion over them); the
//!   portable base case uses ANDPD, ORPD and XORPD, not on the list. Built
//!   with AVX (`+avx2` or `-C target-cpu=native`), the compiler also moves
//!   and zeroes data with VMOVUPS, VMOVAPS and VXORPS, which are not on the
//!   list, though their SSE forms are. The default and `+pclmulqdq` checks
//!   passed on 2026-12-11 on this version.
//! - **Bare metal under QEMU** (`ct/check-qemu.sh`), on
//!   `riscv32i-unknown-none-elf` and `thumbv7m-none-eabi`: the products of
//!   `mul` and `mul_vartime` are checked on the target, and instructions
//!   per call are reported. At every length the measured `mul_vartime`
//!   must take at most 2/3 of the instructions of the measured `mul`. This
//!   compares the cost of the two calls, not which functions ran (BINSEC
//!   shows the table is reached on these targets, and Callgrind on x86-64
//!   and i686). Passed on 2026-12-11 on this version with QEMU 8.2.2, and
//!   failed with each of two tested changes that send `mul_vartime` to the
//!   masked base case: at r = 57637 only, and at every length.
//! - **Assembly, by hand,** on `thumbv7m-none-eabi`: masks are built
//!   without branches, and the conditional branches seen test lengths, loop
//!   counters or bounds. This was a pattern review, on 2026-12-10, of the
//!   compiler output for the code of commit `036729c`, before the
//!   PCLMULQDQ and PMULL base case and `mul_vartime` were added, not a
//!   proof. Adding `mul_vartime` changed the inlining, and so the compiled
//!   code, of `mul`, which has not been reviewed again; another compiler
//!   version may differ too. To repeat it, run
//!   `cargo rustc --release --lib --target <target> -- --emit asm`. The
//!   table base case of `mul_vartime` has not been reviewed this way.
//! - **Timing, dudect-style** (`examples/ct_timing.rs`), 2026-12-10, on the
//!   code before `mul_vartime` was added, on an
//!   Intel Core Ultra 5 238V (x86-64), one core pinned, Rust 1.100.1, for
//!   the portable and `+pclmulqdq` builds, each with and without a 4 MB
//!   cache eviction before every call. Inputs are staged in batches, the
//!   same way for both classes. [`Ring::mul`], [`Ring::mul_acc`],
//!   [`Ring::square`] and [`Ring::square_n`] were timed at `r = 17669` with
//!   60,000 samples, and [`Ring::invert`] at `r = 12323` with 4,000. The
//!   harness has two controls: `leak` (an operation that skips an all-zero
//!   input, which must be flagged) and `null` (the same input in both
//!   classes, which must not be).
//!   - Every `leak` control was flagged (|t| 1,494 to 10,933 over 8 runs),
//!     and the `null` controls stayed below |t| 2.22.
//!   - All-zero, dense and sparse inputs for `mul`, dense for `mul_acc`,
//!     `square` and `square_n`, and sparse of weight 71 for `invert`: no
//!     leak detected in 32 runs, largest |t| 2.34. A cold-cache flag that
//!     the earlier harness gave for the `+pclmulqdq` build does not appear
//!     with the current one. Whether DOITM was set was not checked (reading
//!     the MSR needs root).
//!   - After `square_n` changed to gathering its output, `square_n` (zero,
//!     dense and sparse) and `invert` (zero and sparse) were timed again in
//!     the same setup: no leak detected in 14 runs, largest |t| 2.46. Their
//!     `leak` controls were flagged (|t| 4,429 to 70,043 over 8 runs) and
//!     their `null` controls stayed at or below |t| 2.27.
//!   - On this version, 2026-12-11, for the portable and default builds,
//!     with and without the eviction: `mul` (all-zero, dense and sparse),
//!     `mul_acc` (dense), [`Ring::mul_vartime`] (all-zero, dense and
//!     sparse), [`Ring::mul_acc_vartime`] (dense), `square` and `square_n`
//!     (dense) and `invert` (all-zero and sparse), with `null` and `leak`
//!     controls for `mul`, `mul_vartime` and `invert`. The right operand of
//!     `mul_vartime` and `mul_acc_vartime` was the same public value in both
//!     classes, so these runs say nothing about it; its timing is not
//!     claimed to be constant. Every `leak` control was flagged (|t| 1,942
//!     to 10,141 over 12 runs), `invert` with an all-zero input was flagged
//!     in the portable build (next item), and the 58 other runs, `null`
//!     controls included, gave no leak (largest |t| 2.69).
//!   - That case was flagged in all 8 portable runs at the normal clock on
//!     2026-12-11 and 2026-12-12 (|t| 5.08 to 7.72), with DOITM set or not,
//!     while one `mul` on an all-zero input was not. With turbo off and the
//!     P-state limits set to hold the clock at its base frequency, it gave
//!     no leak in 4 runs (largest |t| 1.49), and its `leak` control was
//!     still flagged (|t| 21,362) and its `null` control was not
//!     (|t| 0.34). The likely cause is the CPU's frequency scaling, which
//!     Memcheck and BINSEC do not model: the clock follows the power draw,
//!     which depends on the data (the Hertzbleed effect). These runs did
//!     not measure the clock or the power draw, and the statistic does not
//!     say which class was faster. Constant-time code does not prevent such
//!     an effect. The default build, whose `invert` takes 0.17 ms instead of
//!     2.7 ms, was not flagged (|t| 0.86 and 0.70). Why the 2026-12-10 runs
//!     above did not flag this case is not known.
//!   - AArch64: the evidence is the `timing-aarch64` CI job, which runs `mul`,
//!     `mul_acc`, `square`, `square_n` and `invert` in every mode on a GitHub
//!     macOS runner (the PMULL base case, where `mul_vartime` is `mul`) with
//!     DIT off and on, if the CPU has DIT. Version 0.1.0 timed an all-zero `b`
//!     differently from a random `b` (|t| 7.35 and 8.05) on one Apple CPU with
//!     DIT off, with the harness before inputs were staged. With the staged
//!     harness, the 12 runs of the job on 2026-12-11, on 12 revisions before
//!     `mul_vartime` was added (11 on an Apple M1 and one on an M2 Pro, both
//!     virtual, all with DIT), passed, and the all-zero cases gave |t| 2.68 at
//!     most with DIT off. Results from a shared virtual machine are weak
//!     evidence either way, and the cause of the 0.1.0 result is not known.
//!
//! The secrets of HQC and BIKE are sparse, so most of their words are zero.
//! On AArch64, set DIT before multiplying secret operands where the CPU
//! supports it, and do not rely on this crate alone until it has been
//! measured on the deployed CPU. On a CPU that changes its clock with its
//! power draw, the time of a long computation can depend on its data
//! whatever the code does; where that matters, hold the clock at a fixed
//! frequency.
//!
//! # Status
//!
//! Prototype. No independent review. Not for production use.

#![no_std]
// Unsafe code is forbidden in every build without the `clmul` module (the
// condition below is that of `mod clmul`). Where it is compiled, unsafe
// code is denied, and that module alone allows it: `forbid` could not be
// relaxed there.
#![cfg_attr(
    not(all(
        not(qc_ring_backend = "portable"),
        any(
            all(
                target_arch = "x86_64",
                any(
                    target_feature = "pclmulqdq",
                    not(any(target_os = "none", target_os = "uefi", target_env = "sgx"))
                )
            ),
            all(
                target_arch = "aarch64",
                any(
                    target_feature = "aes",
                    all(
                        target_pointer_width = "64",
                        any(target_os = "linux", target_os = "android")
                    )
                )
            )
        )
    )),
    forbid(unsafe_code)
)]
#![cfg_attr(
    all(
        not(qc_ring_backend = "portable"),
        any(
            all(
                target_arch = "x86_64",
                any(
                    target_feature = "pclmulqdq",
                    not(any(target_os = "none", target_os = "uefi", target_env = "sgx"))
                )
            ),
            all(
                target_arch = "aarch64",
                any(
                    target_feature = "aes",
                    all(
                        target_pointer_width = "64",
                        any(target_os = "linux", target_os = "android")
                    )
                )
            )
        )
    ),
    deny(unsafe_code)
)]

// The carry-less multiply base case, compiled where the build enables the
// instruction and where `cpufeatures` can detect it at run time: x86-64
// with an operating system, and 64-bit AArch64 Linux and Android (not
// ILP32, which `cpufeatures` does not support). Rust's Apple AArch64
// targets enable the instruction. `--cfg qc_ring_backend="portable"` leaves
// it out. Cargo.toml repeats the run-time part of this condition for the
// `cpufeatures` dependency.
#[cfg(all(
    not(qc_ring_backend = "portable"),
    any(
        all(
            target_arch = "x86_64",
            any(
                target_feature = "pclmulqdq",
                not(any(target_os = "none", target_os = "uefi", target_env = "sgx"))
            )
        ),
        all(
            target_arch = "aarch64",
            any(
                target_feature = "aes",
                all(
                    target_pointer_width = "64",
                    any(target_os = "linux", target_os = "android")
                )
            )
        )
    )
))]
mod clmul;
mod karatsuba;
mod power;
// Not used by the product where the carry-less multiply is selected at
// compile time.
#[cfg(any(
    test,
    qc_ring_backend = "portable",
    not(any(
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        all(target_arch = "aarch64", target_feature = "aes")
    ))
))]
mod toom;
// The base case of `mul_vartime` where the portable base case would run;
// compiled where `toom` is.
#[cfg(any(
    test,
    qc_ring_backend = "portable",
    not(any(
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        all(target_arch = "aarch64", target_feature = "aes")
    ))
))]
mod table;

// The top level of the product, `product`: `clmul` where it is compiled, which falls
// back to `toom` where it selects the base case at run time.
#[cfg(all(
    not(qc_ring_backend = "portable"),
    any(
        all(
            target_arch = "x86_64",
            any(
                target_feature = "pclmulqdq",
                not(any(target_os = "none", target_os = "uefi", target_env = "sgx"))
            )
        ),
        all(
            target_arch = "aarch64",
            any(
                target_feature = "aes",
                all(
                    target_pointer_width = "64",
                    any(target_os = "linux", target_os = "android")
                )
            )
        )
    )
))]
use clmul as product;
#[cfg(not(all(
    not(qc_ring_backend = "portable"),
    any(
        all(
            target_arch = "x86_64",
            any(
                target_feature = "pclmulqdq",
                not(any(target_os = "none", target_os = "uefi", target_env = "sgx"))
            )
        ),
        all(
            target_arch = "aarch64",
            any(
                target_feature = "aes",
                all(
                    target_pointer_width = "64",
                    any(target_os = "linux", target_os = "android")
                )
            )
        )
    )
)))]
use toom as product;

use core::fmt;
use core::hint;
use zeroize::Zeroize;

/// Bits per word of a packed ring element.
pub const WORD_BITS: usize = 64;

/// The most `u64` words a slice can hold: its size in bytes may not exceed
/// `isize::MAX`.
#[allow(
    clippy::integer_division_remainder_used,
    reason = "evaluated at compile time, on constants"
)]
const MAX_SLICE_WORDS: usize = isize::MAX.unsigned_abs() / size_of::<u64>();

/// [`Ring::invert`] computes `a^(2^k)` by squaring `k` times below this `k`
/// and with [`Ring::square_n`] from it up, as Drucker, Gueron and Kostic
/// do (CSCML 2020, Section 4). Measured at the BIKE lengths (Rust 1.100.1),
/// one `square_n` cost as much as about 8 squarings on x86-64, 10 on RV32I
/// and 11 on Cortex-M3.
const REPEATED_SQUARING_BELOW: usize = 8;

/// Errors returned by this crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Error {
    /// `r` is zero, or so large that the scratch buffer could not exist.
    InvalidDegree,
    /// A buffer has the wrong length.
    BufferLength {
        /// Which argument was wrong.
        buffer: Buffer,
        /// The length required (for scratch, the minimum).
        expected: usize,
        /// The length given.
        actual: usize,
    },
    /// [`Ring::invert`] does not support this `r`: it needs a prime `r` for
    /// which 2 generates the multiplicative group mod `r`, as in BIKE.
    InversionUnsupported,
}

/// Names the argument an [`Error::BufferLength`] refers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Buffer {
    /// The output.
    Out,
    /// The left operand.
    A,
    /// The right operand.
    B,
    /// The scratch buffer.
    Scratch,
    /// The byte string of [`Ring::load_bytes`] or [`Ring::store_bytes`].
    Bytes,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDegree => {
                f.write_str("ring degree r must be positive and fit buffer sizes")
            }
            Self::BufferLength {
                buffer,
                expected,
                actual,
            } => {
                let bound = if *buffer == Buffer::Scratch {
                    "at least "
                } else {
                    ""
                };
                let unit = if *buffer == Buffer::Bytes {
                    "bytes"
                } else {
                    "words"
                };
                write!(
                    f,
                    "{buffer} buffer has {actual} {unit}, expected {bound}{expected}"
                )
            }
            Self::InversionUnsupported => {
                f.write_str("inversion needs a prime r for which 2 generates the group mod r")
            }
        }
    }
}

impl core::error::Error for Error {}

impl fmt::Display for Buffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Out => "output",
            Self::A => "left operand",
            Self::B => "right operand",
            Self::Scratch => "scratch",
            Self::Bytes => "byte",
        })
    }
}

/// The ring GF(2)\[x\]/(x^r - 1) for a fixed `r`.
///
/// Holds only public sizes; it is cheap to copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ring {
    r: usize,
    words: usize,
    last_mask: u64,
    scratch: usize,
}

impl Ring {
    /// Creates the ring for `r`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidDegree`] if `r` is zero, or if the scratch buffer of
    /// [`Ring::invert`], the largest, would exceed `isize::MAX` bytes, the
    /// largest slice Rust allows.
    pub const fn new(r: usize) -> Result<Self, Error> {
        if r == 0 {
            return Err(Error::InvalidDegree);
        }
        let words = r.div_ceil(WORD_BITS);
        #[allow(
            clippy::integer_division_remainder_used,
            reason = "r is public, and the divisor is the constant 64"
        )]
        let bits_in_last = r % WORD_BITS;
        let last_mask = if bits_in_last == 0 {
            u64::MAX
        } else {
            (1u64 << bits_in_last) - 1
        };
        // The scratch of `invert`, `scratch + 2 * words`, is the largest
        // buffer, so if it fits in a slice so does every other one. Neither
        // `2 * words` nor the subtraction can overflow: `words <= usize::MAX
        // / 64 + 1`, and the subtraction runs only when `scratch` is at most
        // the limit.
        let scratch = match product::pieces_scratch_words(words) {
            Some(scratch)
                if scratch <= MAX_SLICE_WORDS && 2 * words <= MAX_SLICE_WORDS - scratch =>
            {
                scratch
            }
            _ => return Err(Error::InvalidDegree),
        };
        Ok(Self {
            r,
            words,
            last_mask,
            scratch,
        })
    }

    /// The degree `r` of the modulus `x^r - 1`.
    #[must_use]
    pub const fn r(&self) -> usize {
        self.r
    }

    /// Words per ring element: `ceil(r / 64)`.
    #[must_use]
    pub const fn words(&self) -> usize {
        self.words
    }

    /// Minimum scratch length, in words, for [`Ring::mul`] and the other
    /// products.
    ///
    /// About `3.7 * words()` at the HQC and BIKE ring lengths, and at most
    /// `4.1 * words()`: `8/3 * words()` for the partial products of the top
    /// Toom-3 level and about `words()` for the levels below. Below 28 words,
    /// the full product of `2 * words()` and the scratch of Karatsuba.
    ///
    /// Builds that select the carry-less multiply at compile time (see the
    /// crate documentation) need less: about `3 * words()`, `2 * words()` for
    /// the partial products of the top Karatsuba level and about `words()`
    /// for the levels below, and `2 * words()` up to 20 words. Where it is
    /// selected at run time, this is the larger of the two sizes, so that
    /// either base case fits. Size buffers from this function, not from a
    /// number computed for another build.
    #[must_use]
    pub const fn scratch_words(&self) -> usize {
        self.scratch
    }

    /// Sets `out = a * b mod (x^r - 1)`.
    ///
    /// `out`, `a` and `b` must each have exactly [`Ring::words`] words and
    /// `scratch` at least [`Ring::scratch_words`]. Padding bits of `a` and
    /// `b` are ignored; padding bits of `out` are cleared.
    ///
    /// During the call, the first [`Ring::scratch_words`] words of `scratch`
    /// hold operand-derived intermediates; on `Ok` they are all zero again.
    /// Words past that prefix are not touched. The base case also keeps
    /// operand-derived words on the stack, which it zeroes before returning:
    /// about 720 bytes on 64-bit targets, 640 with the carry-less multiply,
    /// and less on 32-bit targets. Wiping `a`, `b` and `out` is up to the
    /// caller, and copies the compiler keeps in registers or spills to the
    /// stack are not covered.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] if any length is wrong. Lengths are checked
    /// before anything is written, so on error `out` and `scratch` are
    /// unchanged.
    pub fn mul(
        &self,
        out: &mut [u64],
        a: &[u64],
        b: &[u64],
        scratch: &mut [u64],
    ) -> Result<(), Error> {
        self.product::<BothSecret>(out, a, b, scratch, false)
    }

    /// Sets `out = out + a * b mod (x^r - 1)`: [`Ring::mul`], with the
    /// product added to `out` instead of replacing it.
    ///
    /// This is the common pattern of quasi-cyclic schemes, such as
    /// `s = x + h y` in HQC, and it saves a buffer and a pass. Buffers,
    /// padding and wiping are as for [`Ring::mul`]; padding bits of `out`
    /// are cleared.
    ///
    /// # Example
    ///
    /// For a dot product, start with zero and reuse one scratch buffer
    /// across all terms. No temporary polynomial is needed.
    ///
    /// ```
    /// use qc_ring::Ring;
    ///
    /// const RING: Ring = match Ring::new(65) {
    ///     Ok(ring) => ring,
    ///     Err(_) => panic!("r = 65 is valid"),
    /// };
    /// let mut scratch = [0u64; RING.scratch_words()];
    /// let mut out = [0u64; RING.words()];
    /// let a = [[0, 1], [2, 0]]; // x^64, x
    /// let b = [[2, 0], [4, 0]]; // x, x^2
    /// for (left, right) in a.iter().zip(&b) {
    ///     RING.mul_acc(&mut out, left, right, &mut scratch)?;
    /// }
    /// // x^65 + x^3 reduces to 1 + x^3.
    /// assert_eq!(out, [9, 0]);
    /// # Ok::<(), qc_ring::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`Ring::mul`].
    pub fn mul_acc(
        &self,
        out: &mut [u64],
        a: &[u64],
        b: &[u64],
        scratch: &mut [u64],
    ) -> Result<(), Error> {
        self.product::<BothSecret>(out, a, b, scratch, true)
    }

    /// Sets `out = a * public_b mod (x^r - 1)`, where `public_b` is public:
    /// [`Ring::mul`], faster where the portable base case would run.
    ///
    /// **`public_b` must be public.** Memory addresses depend on its bits, so
    /// a secret passed as `public_b` can leak through the cache. `a` may be
    /// secret: as in [`Ring::mul`], no branch or memory address depends on
    /// it. In HQC every product has a public operand: `h` and `s` of the
    /// public key in encryption, and `u` of the ciphertext in decryption.
    ///
    /// Where the portable base case would run (see the crate
    /// documentation), the base case reads a table of the 16 products of a
    /// piece of `a` by the polynomials of degree below 4, four bits of
    /// `public_b` at a time; this was about 5 times faster than
    /// [`Ring::mul`] on x86-64 (see the crate documentation). Where the
    /// carry-less multiply runs, this is [`Ring::mul`]. The choice depends
    /// only on the build and the CPU, as for [`Ring::mul`].
    ///
    /// Buffers, scratch ([`Ring::scratch_words`]) and padding are as for
    /// [`Ring::mul`], and so is the scratch prefix, zero again on `Ok`.
    /// With the table, three stack arrays hold words derived from `a` and
    /// are zeroed before returning: the table (1152 bytes on 64-bit
    /// targets, 448 on 32-bit targets), the words of the current piece of
    /// `a` (72 and 28 bytes) and its product with the piece of `public_b`
    /// (128 and 48 bytes). With the carry-less multiply, wiping is as for
    /// [`Ring::mul`]. Wiping `a`, `public_b` and `out` is up to the caller,
    /// and copies the compiler keeps in registers or spills to the stack are
    /// not covered: on Cortex-M3, for one, the base case spills a partial
    /// sum of the product to its stack frame and leaves it there.
    ///
    /// # Errors
    ///
    /// As [`Ring::mul`].
    pub fn mul_vartime(
        &self,
        out: &mut [u64],
        a: &[u64],
        public_b: &[u64],
        scratch: &mut [u64],
    ) -> Result<(), Error> {
        self.product::<PublicB>(out, a, public_b, scratch, false)
    }

    /// Sets `out = out + a * public_b mod (x^r - 1)`, where `public_b` is
    /// public: [`Ring::mul_vartime`], with the product added to `out` as in
    /// [`Ring::mul_acc`]. `a` and `out` may be secret; **`public_b` must be
    /// public.** Padding bits of `out` are cleared.
    ///
    /// # Errors
    ///
    /// As [`Ring::mul`].
    pub fn mul_acc_vartime(
        &self,
        out: &mut [u64],
        a: &[u64],
        public_b: &[u64],
        scratch: &mut [u64],
    ) -> Result<(), Error> {
        self.product::<PublicB>(out, a, public_b, scratch, true)
    }

    /// Sets `out = a^2 mod (x^r - 1)`.
    ///
    /// Squaring in characteristic 2 only spreads the coefficients apart, so
    /// it costs one pass over the words and needs no scratch. `out` and `a`
    /// must each have exactly [`Ring::words`] words. Padding bits of `a` are
    /// ignored; padding bits of `out` are cleared.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] if a length is wrong; `out` is then unchanged.
    pub fn square(&self, out: &mut [u64], a: &[u64]) -> Result<(), Error> {
        let w = self.words;
        check_exact(Buffer::Out, out.len(), w)?;
        check_exact(Buffer::A, a.len(), w)?;
        let word = |i: usize| {
            if i == w - 1 {
                a[i] & self.last_mask
            } else {
                a[i]
            }
        };
        #[allow(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "truncation takes one 32-bit half of a word"
        )]
        self.fold(out, |j| {
            power::spread((word(j >> 1) >> (32 * (j & 1))) as u32)
        });
        Ok(())
    }

    /// Sets `out = a^(2^n) mod (x^r - 1)`, that is, `a` squared `n` times.
    ///
    /// In characteristic 2 this moves coefficient `i` to position
    /// `i 2^n mod r`, and needs no scratch. For odd `r`, each output word is
    /// gathered from its source bits and written once: `64 * words()`
    /// single-bit reads, the padding positions of the last word included
    /// and then cleared. For even `r`, where two coefficients can share a
    /// position, each of the `r` coefficients is added at its position. The
    /// cost does not depend on `n`, apart from computing `2^n mod r` or its
    /// inverse once, on the order of `log2(n) log2(r)` additions. The
    /// positions depend only on `r` and `n`, which must be public. At the
    /// BIKE lengths one call cost about as much as 8 to 11 calls of
    /// [`Ring::square`] (measured on x86-64, RV32I and Cortex-M3), so for
    /// small `n` squaring repeatedly is faster. `out` and `a` must each
    /// have exactly [`Ring::words`] words. Padding bits of `a` are ignored;
    /// padding bits of `out` are cleared.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] if a length is wrong; `out` is then unchanged.
    pub fn square_n(&self, out: &mut [u64], a: &[u64], n: usize) -> Result<(), Error> {
        let w = self.words;
        check_exact(Buffer::Out, out.len(), w)?;
        check_exact(Buffer::A, a.len(), w)?;
        let r = self.r;
        if r & 1 == 1 {
            power::frobenius_odd(out, a, r, n);
            out[w - 1] &= self.last_mask;
            return Ok(());
        }
        let step = power::pow2_mod(n, r);
        out.fill(0);
        let mut target = 0;
        for i in 0..r {
            let bit = (a[i >> 6] >> (i & 63)) & 1;
            // When r is even, two coefficients can land on the same position;
            // XOR adds them, as the Frobenius map requires.
            out[target >> 6] ^= bit << (target & 63);
            // target + step mod r, without overflow.
            target = if target >= r - step {
                target - (r - step)
            } else {
                target + step
            };
        }
        Ok(())
    }

    /// Minimum scratch length, in words, for [`Ring::invert`]:
    /// [`Ring::scratch_words`] plus two elements.
    #[must_use]
    pub const fn invert_scratch_words(&self) -> usize {
        self.scratch + 2 * self.words
    }

    /// Sets `out = a^-1 mod (x^r - 1)`.
    ///
    /// Supported when `r` is a prime for which 2 generates the
    /// multiplicative group mod `r`, as for the BIKE ring lengths. Then
    /// every invertible `a` has `a^-1 = a^(2^(r - 1) - 2)`, computed by a
    /// fixed chain of [`Ring::square_n`] and [`Ring::mul`] (Itoh and
    /// Tsujii) that depends only on `r`. About `2 log2(r)` products.
    ///
    /// Returns `Ok(true)` if `a` is invertible, and `Ok(false)` with `out`
    /// set to zero if not. In this ring `a` is invertible exactly when it
    /// has odd weight and is not a multiple of `(x^r - 1) / (x - 1)`. The
    /// flag comes from checking `a * out = 1` without branching, and the
    /// call makes no branch or memory access that depends on `a`: branch on
    /// the flag only where invertibility may be public, as in BIKE key
    /// generation, where it is retried or cannot fail.
    ///
    /// `out` and `a` must each have exactly [`Ring::words`] words and
    /// `scratch` at least [`Ring::invert_scratch_words`]. Padding bits of
    /// `a` are ignored; padding bits of `out` are cleared. The scratch
    /// prefix used is zeroed before returning.
    ///
    /// # Errors
    ///
    /// - [`Error::BufferLength`] if a length is wrong.
    /// - [`Error::InversionUnsupported`] if `r` is not such a prime.
    ///
    /// Lengths and `r` are checked before anything is written.
    #[must_use = "Ok(false) means `a` was not invertible and `out` is zero"]
    pub fn invert(&self, out: &mut [u64], a: &[u64], scratch: &mut [u64]) -> Result<bool, Error> {
        let w = self.words;
        check_exact(Buffer::Out, out.len(), w)?;
        check_exact(Buffer::A, a.len(), w)?;
        let needed = self.invert_scratch_words();
        if scratch.len() < needed {
            return Err(Error::BufferLength {
                buffer: Buffer::Scratch,
                expected: needed,
                actual: scratch.len(),
            });
        }
        if !power::has_fermat_inverse(self.r) {
            return Err(Error::InversionUnsupported);
        }

        let scratch = &mut scratch[..needed];
        let invertible = {
            let (t, rest) = scratch.split_at_mut(w);
            let (u, rest) = rest.split_at_mut(w);

            // With b_k = a^(2^k - 1): b_(j+k) = b_j^(2^k) b_k, and
            // a^-1 = a^(2^(r-1) - 2) = b_(r-2)^2. Walk the bits of r - 2
            // from the top, doubling k and adding one where a bit is set.
            let n = self.r - 2;
            out.copy_from_slice(a);
            out[w - 1] &= self.last_mask;
            let mut k = 1;
            // n >= 1, since r >= 3 here.
            let top = power::top_bit(n);
            for bit in (0..top).rev() {
                // t = out^(2^k), squaring k times while that is cheaper
                // (see REPEATED_SQUARING_BELOW). k is public.
                if k < REPEATED_SQUARING_BELOW {
                    self.square(t, out)?;
                    for _ in 1..k {
                        self.square(u, t)?;
                        t.copy_from_slice(u);
                    }
                } else {
                    self.square_n(t, out, k)?;
                }
                self.mul(u, t, out, rest)?;
                out.copy_from_slice(u);
                k *= 2;
                if (n >> bit) & 1 == 1 {
                    self.square(t, out)?;
                    self.mul(out, t, a, rest)?;
                    k += 1;
                }
            }
            debug_assert_eq!(k, n);
            self.square(t, out)?;
            out.copy_from_slice(t);

            // a * out = 1 exactly when a is invertible. Zero `out` otherwise,
            // with a mask rather than a branch.
            self.mul(u, out, a, rest)?;
            let not_one = u.iter().skip(1).fold(u[0] ^ 1, |acc, &x| acc | x);
            let invertible = u64::from(not_one == 0);
            let keep = hint::black_box(0u64.wrapping_sub(invertible));
            for o in out.iter_mut() {
                *o &= keep;
            }
            invertible == 1
        };
        scratch.zeroize();
        Ok(invertible)
    }

    /// Byte length of an element: `ceil(r / 8)`.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.r.div_ceil(8)
    }

    /// Reads an element from [`Ring::bytes`] little-endian bytes: the
    /// coefficient of `x^i` is bit `i % 8` of byte `i / 8`, the layout of
    /// HQC and BIKE. Bits above `x^(r-1)` in the last byte are ignored.
    ///
    /// Constant time in the byte values. `out` must have exactly
    /// [`Ring::words`] words; its padding bits are cleared.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] if a length is wrong; `out` is then unchanged.
    pub fn load_bytes(&self, out: &mut [u64], bytes: &[u8]) -> Result<(), Error> {
        check_exact(Buffer::Out, out.len(), self.words)?;
        check_exact(Buffer::Bytes, bytes.len(), self.bytes())?;
        out.fill(0);
        for (i, &byte) in bytes.iter().enumerate() {
            out[i >> 3] |= u64::from(byte) << ((i & 7) * 8);
        }
        out[self.words - 1] &= self.last_mask;
        Ok(())
    }

    /// Writes an element as [`Ring::bytes`] little-endian bytes, the
    /// inverse of [`Ring::load_bytes`]. Padding bits of `a` are ignored, and
    /// the unused high bits of the last byte are written as zero.
    ///
    /// Constant time in the coefficient values. `a` must have exactly
    /// [`Ring::words`] words.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] if a length is wrong; `out` is then unchanged.
    pub fn store_bytes(&self, out: &mut [u8], a: &[u64]) -> Result<(), Error> {
        let w = self.words;
        check_exact(Buffer::Bytes, out.len(), self.bytes())?;
        check_exact(Buffer::A, a.len(), w)?;
        for (i, byte) in out.iter_mut().enumerate() {
            let word = a[i >> 3]
                & if i >> 3 == w - 1 {
                    self.last_mask
                } else {
                    u64::MAX
                };
            *byte = word.to_le_bytes()[i & 7];
        }
        Ok(())
    }

    /// [`Ring::mul`] and [`Ring::mul_acc`] over [`BothSecret`], and
    /// [`Ring::mul_vartime`] and [`Ring::mul_acc_vartime`] over [`PublicB`]:
    /// the product is added to `out` when `accumulate` is set.
    fn product<O: Operands>(
        &self,
        out: &mut [u64],
        a: &[u64],
        b: &[u64],
        scratch: &mut [u64],
        accumulate: bool,
    ) -> Result<(), Error> {
        let w = self.words;
        check_exact(Buffer::Out, out.len(), w)?;
        check_exact(Buffer::A, a.len(), w)?;
        check_exact(Buffer::B, b.len(), w)?;
        if scratch.len() < self.scratch {
            return Err(Error::BufferLength {
                buffer: Buffer::Scratch,
                expected: self.scratch,
                actual: scratch.len(),
            });
        }

        let scratch = &mut scratch[..self.scratch];
        if !accumulate {
            out.fill(0);
        }
        // The padding bits of `a` and `b` are masked as they are read, so
        // the result does not depend on them, without a data-dependent
        // check. Each piece of the product is reduced as it arrives.
        O::mul_pieces(a, b, self.last_mask, scratch, |offset, piece| {
            self.add_piece(out, offset, piece);
        });
        // A product of reduced elements has no padding bits; for `mul_acc`
        // this clears any padding `out` had.
        out[w - 1] &= self.last_mask;
        // The partial products reveal the operands, which may be secret, so
        // they must not outlive the call.
        scratch.zeroize();
        Ok(())
    }

    /// Adds `x^(64 offset) piece`, a piece of the product of two reduced
    /// elements, to `out`, reduced modulo `x^r - 1`. The piece must lie
    /// within the `2 * words` words of the product and have no bit at
    /// `2r - 1` or above, as holds for the pieces of [`product::mul_pieces`].
    ///
    /// `x^r = 1` moves bit `r + j` to bit `j`. The bits of the piece at `r`
    /// and above that share the word of `x^(r-1)` are added to `out` both
    /// there, as padding, and moved down; the caller clears the padding
    /// once every piece is in. The branches on `r % 64` and the ranges
    /// depend only on public values.
    #[allow(
        clippy::integer_division_remainder_used,
        reason = "r is public, and the divisor is the constant 64"
    )]
    fn add_piece(&self, out: &mut [u64], offset: usize, piece: &[u64]) {
        let w = self.words;
        let q = self.r / WORD_BITS;
        let s = self.r % WORD_BITS;
        let end = offset + piece.len();
        debug_assert!(end <= 2 * w);
        // Words below word w, as they are.
        for t in offset..end.min(w) {
            out[t] ^= piece[t - offset];
        }
        // Word t from word q up, moved down by r bits. When s == 0, q = w
        // and t - q < w. When s != 0, q = w - 1, and word t goes to words
        // t - q and t - q - 1. Only t = 2w - 1 reaches t - q = w, and the
        // bits it would put there are at 2r - 1 or above, so zero.
        for t in offset.max(q)..end {
            let x = piece[t - offset];
            let i = t - q;
            if s == 0 {
                out[i] ^= x;
            } else {
                if i < w {
                    out[i] ^= x >> s;
                }
                if i > 0 {
                    out[i - 1] ^= x << (WORD_BITS - s);
                }
            }
        }
    }

    /// Writes into `out` the reduction of a full product of two reduced
    /// elements. `product(j)` is word `j` of the product, for
    /// `j < 2 * words`.
    ///
    /// Both factors have degree below `r`, so the product has degree at most
    /// `2r - 2` and one fold `low + (p >> r)` reduces it. The branches on
    /// `r % 64` and the index arithmetic depend only on public values.
    #[allow(
        clippy::integer_division_remainder_used,
        reason = "r is public, and the divisor is the constant 64"
    )]
    fn fold(&self, out: &mut [u64], product: impl Fn(usize) -> u64) {
        let w = self.words;
        let q = self.r / WORD_BITS;
        let s = self.r % WORD_BITS;
        for (i, o) in out.iter_mut().enumerate() {
            // Word i of p >> r. When s != 0, q = w - 1 and q + i + 1 <= 2w - 1;
            // when s == 0, q = w and q + i <= 2w - 1.
            let wrapped = if s == 0 {
                product(q + i)
            } else {
                (product(q + i) >> s) | (product(q + i + 1) << (WORD_BITS - s))
            };
            let low = if i == w - 1 {
                product(i) & self.last_mask
            } else {
                product(i)
            };
            *o = low ^ wrapped;
        }
        // `low` is masked and `wrapped` has degree at most `r - 2`, so the
        // padding bits are clear.
    }
}

/// Which operands of a product may be secret, and so which top level of the
/// product runs it.
trait Operands {
    /// Passes the product `a * b` to `add` in pieces, as
    /// `product::mul_pieces` does.
    fn mul_pieces(
        a: &[u64],
        b: &[u64],
        last: u64,
        scratch: &mut [u64],
        add: impl FnMut(usize, &[u64]),
    );
}

/// Both operands may be secret: the products of [`Ring::mul`] and
/// [`Ring::mul_acc`], constant time in both.
struct BothSecret;

impl Operands for BothSecret {
    #[inline(always)]
    fn mul_pieces(
        a: &[u64],
        b: &[u64],
        last: u64,
        scratch: &mut [u64],
        add: impl FnMut(usize, &[u64]),
    ) {
        product::mul_pieces(a, b, last, scratch, add);
    }
}

/// `b` is public and `a` may be secret: the products of
/// [`Ring::mul_vartime`] and [`Ring::mul_acc_vartime`], whose memory
/// addresses may depend on `b`.
struct PublicB;

impl Operands for PublicB {
    #[inline(always)]
    fn mul_pieces(
        a: &[u64],
        b: &[u64],
        last: u64,
        scratch: &mut [u64],
        add: impl FnMut(usize, &[u64]),
    ) {
        product::mul_pieces_vartime(a, b, last, scratch, add);
    }
}

fn check_exact(buffer: Buffer, actual: usize, expected: usize) -> Result<(), Error> {
    if actual == expected {
        Ok(())
    } else {
        Err(Error::BufferLength {
            buffer,
            expected,
            actual,
        })
    }
}

/// One of the products of [`Ring`], `mul` for one, for tests that run
/// each.
#[cfg(test)]
type ProductFn = fn(&Ring, &mut [u64], &[u64], &[u64], &mut [u64]) -> Result<(), Error>;

#[cfg(test)]
mod tests {
    extern crate std;
    use super::{Error, ProductFn, Ring, WORD_BITS, product};

    /// The base case this build selects on this CPU is the one CI expects,
    /// when it says so in `QC_RING_EXPECT_BASE_CASE`: `static` (selected at
    /// compile time), `dispatch-clmul` or `dispatch-portable` (selected at
    /// run time), or `portable`. CI sets it in each job that tests one build,
    /// so that the job cannot pass while testing another build or CPU path.
    #[test]
    fn selected_base_case_is_expected() {
        let selected = product::selected_base_case();
        let expected = std::env::var("QC_RING_EXPECT_BASE_CASE");
        assert!(
            expected.as_deref().ok().is_none_or(|e| e == selected),
            "selected {selected}, expected {expected:?}"
        );
    }

    /// `mul_vartime` and `mul_acc_vartime` run the table base case exactly
    /// where the selected base case is the portable one, and `mul` and
    /// `mul_acc` never run it, so the CI runs that name the base case also
    /// pin down the path of the products with a public operand.
    #[test]
    fn table_runs_exactly_on_the_portable_path() {
        use crate::table::tests::TABLE_CALLS;
        let ring = Ring::new(1000).unwrap();
        let a = std::vec![0x9e37_79b9_7f4a_7c15; ring.words()];
        let mut out = std::vec![0; ring.words()];
        let mut scratch = std::vec![0; ring.scratch_words()];
        let mut runs_table = |f: ProductFn| {
            let before = TABLE_CALLS.get();
            f(&ring, &mut out, &a, &a, &mut scratch).unwrap();
            TABLE_CALLS.get() > before
        };
        let portable = matches!(
            product::selected_base_case(),
            "portable" | "dispatch-portable"
        );
        assert_eq!(runs_table(Ring::mul_vartime), portable);
        assert_eq!(runs_table(Ring::mul_acc_vartime), portable);
        assert!(!runs_table(Ring::mul));
        assert!(!runs_table(Ring::mul_acc));
    }

    /// Whether elements of `words` words are allowed, by the rule
    /// [`Ring::new`] documents: the scratch of `invert`, the scratch of `mul`
    /// plus `2 * words` words, is at most `isize::MAX` bytes. In `u128`, so
    /// nothing overflows.
    fn fits(words: usize) -> bool {
        // At most `usize::MAX / 64` words here, whose scratch size does not
        // overflow.
        let scratch = product::pieces_scratch_words(words).unwrap();
        let wide = |x: usize| u128::try_from(x).unwrap();
        let bytes = (wide(scratch) + 2 * wide(words)) * 8;
        bytes <= u128::try_from(isize::MAX).unwrap()
    }

    /// `Ring::new` accepts `r` exactly up to the last `r` of the largest
    /// word count that fits.
    #[test]
    #[allow(
        clippy::integer_division_remainder_used,
        reason = "the search bounds are public"
    )]
    fn new_accepts_exactly_the_lengths_that_fit() {
        // The largest word count that fits, by binary search: the scratch
        // grows with the length (checked in the `karatsuba` and `toom`
        // tests). Invariant: `lo` fits and `hi` does not.
        let (mut lo, mut hi) = (1, usize::MAX / WORD_BITS);
        assert!(fits(lo) && !fits(hi));
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if fits(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let largest = lo * WORD_BITS;
        let ring = Ring::new(largest).unwrap();
        assert_eq!(ring.words(), lo);
        assert!(Ring::new(largest - (WORD_BITS - 1)).is_ok());
        for r in [largest + 1, largest + WORD_BITS] {
            assert_eq!(Ring::new(r), Err(Error::InvalidDegree), "r = {r}");
        }
    }
}
