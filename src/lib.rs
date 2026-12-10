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
//! - [`Ring::mul`] and [`Ring::mul_acc`]: `out = a b` and `out = out + a b`.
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
//! other terms, so each product is one call. Expanding `h`, sampling the
//! sparse vectors, encoding the message and truncating `v` are up to the
//! scheme.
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
//! // u = r1 + h r2: start from r1, then add the product.
//! let mut u = r1;
//! HQC1.mul_acc(&mut u, &h, &r2, &mut scratch)?;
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
//! Instructions and stack per `mul` under QEMU (Rust 1.100.1, release),
//! and the scratch it needs on these 32-bit targets:
//!
//! | `r` | RV32I | Cortex-M3 | Stack, RV32I | Stack, Cortex-M3 | Scratch |
//! |---|---|---|---|---|---|
//! | 12323 | 3.52 M | 3.92 M | 1040 B | 1068 B | 5648 B |
//! | 17669 | 5.91 M | 6.55 M | 1072 B | 1060 B | 8304 B |
//! | 24659 | 9.37 M | 11.0 M | 1092 B | 1096 B | 11456 B |
//! | 35851 | 17.2 M | 19.2 M | 1184 B | 1204 B | 16528 B |
//! | 40973 | 20.4 M | 23.0 M | 1204 B | 1240 B | 18912 B |
//! | 57637 | 33.5 M | 37.5 M | 1236 B | 1232 B | 26720 B |
//!
//! `invert` takes 66.1 M (RV32I) and 74.0 M (Cortex-M3) instructions at
//! r = 12323, and 432 M and 488 M at r = 40973.
//!
//! These are instruction counts, not cycles: QEMU does not model the
//! pipeline or memory of a real core.
//!
//! # Constant time
//!
//! The sequence of operations is designed to depend only on `r`, never on
//! operand values: no branches, early exits, or memory indices derived from
//! operands, and no multiply or divide instructions, whose timing depends on
//! their operands on some cores (such as Cortex-M3 and RV32I). Every mask
//! passes through [`core::hint::black_box`], so the optimizer cannot turn it
//! back into a branch. What has been checked (Rust 1.100.1, release):
//!
//! - **Instructions** (`ct/check-instructions.sh`): the library for
//!   `thumbv7m-none-eabi`, `thumbv7em-none-eabi`, `riscv32i-unknown-none-elf`
//!   and `riscv32imc-unknown-none-elf` contains no multiply or divide
//!   instruction and calls no multiply, divide or shift helper. A planted
//!   multiply and divide were caught on Cortex-M3 and RV32I.
//! - **Valgrind Memcheck** (`ct/check-memcheck.sh`), on
//!   `x86_64-unknown-linux-gnu` and `i686-unknown-linux-gnu` (which runs
//!   the 32-bit base case): with both
//!   operands marked secret, no branch, conditional move or memory address
//!   depends on them, for `r` from 1 to 17669 with dense, all-zero and
//!   sparse operands. A planted early exit on a zero word was reported on
//!   both targets. The other operations, with every element input
//!   secret, were checked at `r` = 83, 4096 and 12323 (`invert` at 83 and
//!   12323); a planted branch in `square_n` was reported.
//! - **BINSEC** (`ct/check-checkct.sh`, through cargo-checkct), on the
//!   compiled code for `thumbv7m-none-eabi` and `riscv32i-unknown-none-elf`:
//!   with every element input secret, no branch, memory address, or
//!   multiply or divide operand depends on them, for `mul`, `mul_acc`,
//!   `square`, `square_n` and `invert` at `r = 83` and `mul` at
//!   `r = 17669`. Planted branches in `square` and in the Karatsuba
//!   recursion, and a planted multiply, were reported on both targets.
//! - **Bare metal under QEMU** (`ct/check-qemu.sh`), on
//!   `riscv32i-unknown-none-elf` and `thumbv7m-none-eabi`: the product is
//!   checked on the target, and instructions per call are reported.
//! - **Assembly, by hand,** on `thumbv7m-none-eabi`: masks are built
//!   without branches, and the conditional branches seen test lengths, loop
//!   counters or bounds. This was a pattern review of the compiler output,
//!   not a proof. Another compiler version may differ. To repeat it, run
//!   `cargo rustc --release --lib --target <target> -- --emit asm`.
//! - **Timing, dudect-style** (`examples/ct_timing.rs`), of [`Ring::mul`],
//!   `r = 17669`, 60,000
//!   samples per run. The harness has two controls: `leak` (a multiply that
//!   skips an all-zero operand, which must be flagged) and `null` (the same
//!   input in both classes, which must not be).
//!   - x86-64 (Intel Core Ultra 5 238V): `leak` max |t| 41,046 (flagged),
//!     `null` 1.11; fixed all-zero, dense and sparse `b` against random `b`
//!     gave 1.44, 2.23 and 1.22, and all-zero with the caches evicted before
//!     each call 1.23. No leak detected.
//!   - The same modes and controls, on the same CPU, for [`Ring::mul_acc`]
//!     (60,000 samples), [`Ring::square`] and [`Ring::square_n`] (200,000)
//!     at `r = 17669`, and [`Ring::invert`] (10,000) at `r = 12323` with
//!     odd-weight inputs: every `leak` control was flagged, and no other run
//!     reached |t| 4.5 (largest 4.18, for `square` with all-zero input,
//!     then 1.38 and 1.98 on reruns).
//!   - AArch64: the `timing-aarch64` CI job runs every operation and mode
//!     on a GitHub macOS runner, with DIT off and on. Results from a shared
//!     virtual machine are weak evidence either way. An earlier version of this
//!     crate, with a different base case, showed all-zero `b` against random
//!     `b` at |t| 7.35 and 8.05 on one Apple CPU with DIT off, before the
//!     mask barrier and the controls were added; the same version on the CI
//!     runner showed no leak with DIT off or on. The cause of the first
//!     result is unresolved. One candidate is the CPU's data-memory-dependent
//!     prefetcher, which reacts to operand words that look like pointers
//!     (random words can, zero words cannot) and which DIT turns off on
//!     recent Apple CPUs.
//!
//! The secrets of HQC and BIKE are sparse, so most of their words are zero.
//! On AArch64, set DIT before multiplying secret operands where the CPU
//! supports it, and do not rely on this crate alone until it has been
//! measured on the deployed CPU.
//!
//! # Status
//!
//! Prototype. No independent review. Not for production use.

#![no_std]
#![forbid(unsafe_code)]

mod karatsuba;
mod power;
mod toom;

// The top level of the product.
use toom::{mul_pieces, pieces_scratch_words};

use core::fmt;
use core::hint::black_box;
use zeroize::Zeroize;

/// Bits per word of a packed ring element.
pub const WORD_BITS: usize = 64;

/// Errors returned by this crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
        let Some(scratch) = pieces_scratch_words(words) else {
            return Err(Error::InvalidDegree);
        };
        // The scratch of `invert` is the largest buffer, so if it fits in a
        // slice so does every other one. `2 * words` cannot overflow:
        // `words <= usize::MAX / 64 + 1`.
        let Some(invert_scratch) = scratch.checked_add(2 * words) else {
            return Err(Error::InvalidDegree);
        };
        match invert_scratch.checked_mul(size_of::<u64>()) {
            Some(bytes) if bytes <= isize::MAX.unsigned_abs() => {}
            _ => return Err(Error::InvalidDegree),
        }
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

    /// Minimum scratch length, in words, for [`Ring::mul`].
    ///
    /// About `3.7 * words()` at the HQC and BIKE ring lengths, and at most
    /// `4.1 * words()`: `8/3 * words()` for the partial products of the top
    /// Toom-3 level and about `words()` for the levels below. Below 28 words,
    /// the full product of `2 * words()` and the scratch of Karatsuba.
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
    /// about 720 bytes on 64-bit targets, and less on 32-bit targets. Wiping
    /// `a`, `b` and `out` is up to the caller, and copies
    /// the compiler keeps in registers or spills to the stack are not
    /// covered.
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
        self.product(out, a, b, scratch, false)
    }

    /// Sets `out = out + a * b mod (x^r - 1)`: [`Ring::mul`], with the
    /// product added to `out` instead of replacing it.
    ///
    /// This is the common pattern of quasi-cyclic schemes, such as
    /// `s = x + h y` in HQC, and it saves a buffer and a pass. Buffers,
    /// padding and wiping are as for [`Ring::mul`]; padding bits of `out`
    /// are cleared.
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
        self.product(out, a, b, scratch, true)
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
    /// `i 2^n mod r`, so it costs `r` single-bit moves for any `n`, and
    /// needs no scratch. The positions depend only on `r` and `n`, which
    /// must be public. `out` and `a` must each have exactly [`Ring::words`]
    /// words. Padding bits of `a` are ignored; padding bits of `out` are
    /// cleared.
    ///
    /// # Errors
    ///
    /// [`Error::BufferLength`] if a length is wrong; `out` is then unchanged.
    pub fn square_n(&self, out: &mut [u64], a: &[u64], n: usize) -> Result<(), Error> {
        let w = self.words;
        check_exact(Buffer::Out, out.len(), w)?;
        check_exact(Buffer::A, a.len(), w)?;
        let r = self.r;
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
                self.square_n(t, out, k)?;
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
            let keep = black_box(0u64.wrapping_sub(invertible));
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

    /// [`Ring::mul`] and [`Ring::mul_acc`]: the product is added to `out`
    /// when `accumulate` is set.
    fn product(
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
        mul_pieces(a, b, self.last_mask, scratch, |offset, piece| {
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
    /// `2r - 1` or above, as holds for the pieces of [`mul_pieces`].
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
