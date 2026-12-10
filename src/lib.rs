//! Multiplication in the ring GF(2)\[x\]/(x^r - 1).
//!
//! Multiplying by an element of this ring is multiplying by an `r x r` binary
//! circulant matrix, the core operation of quasi-cyclic code-based schemes
//! such as HQC and BIKE.
//!
//! # Representation
//!
//! A ring element is a slice of `ceil(r / 64)` words. The coefficient of
//! `x^i` is bit `i % 64` of word `i / 64`, counting bit 0 as the least
//! significant. Loading bytes into words little-endian and words into a
//! slice in order gives the usual packed bit-vector layout.
//!
//! The last word has `64 * words - r` padding bits above `x^(r-1)`.
//! [`Ring::mul`] **ignores** padding bits of its inputs and **clears** them
//! in its output.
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
//! # Algorithm
//!
//! The full product comes from recursive Karatsuba on 64-bit words, then
//! one fold reduces it modulo `x^r - 1`. The base case depends on the
//! target's word size:
//!
//! - 64-bit targets: masked shift-and-add on up to 8 words, written so the
//!   compiler can vectorize it.
//! - 32-bit targets: the comb method on 32-bit words, up to 3 64-bit words,
//!   so that no 64-bit shift has to be emulated.
//!
//! Instructions per call under QEMU (Rust 1.100.1, release):
//!
//! | `r` | RV32I | Cortex-M3 |
//! |---|---|---|
//! | 12323 | 3.97 M | 4.92 M |
//! | 17669 | 8.11 M | 9.90 M |
//! | 24659 | 11.9 M | 14.7 M |
//! | 35851 | 24.7 M | 30.3 M |
//! | 40973 | 29.0 M | 35.8 M |
//! | 57637 | 49.8 M | 59.9 M |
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
//!   both targets.
//! - **Bare metal under QEMU** (`ct/check-qemu.sh`), on
//!   `riscv32i-unknown-none-elf` and `thumbv7m-none-eabi`: the product is
//!   checked on the target, and instructions per call are reported.
//! - **Assembly, by hand,** on `thumbv7m-none-eabi`: masks are built
//!   without branches, and the conditional branches seen test lengths, loop
//!   counters or bounds. This was a pattern review of the compiler output,
//!   not a proof. Another compiler version may differ. To repeat it, run
//!   `cargo rustc --release --lib --target <target> -- --emit asm`.
//! - **Timing, dudect-style** (`examples/ct_timing.rs`), `r = 17669`, 60,000
//!   samples per run. The harness has two controls: `leak` (a multiply that
//!   skips zero words, which must be flagged) and `null` (the same input in
//!   both classes, which must not be).
//!   - x86-64 (Intel Core Ultra 5 238V): `leak` max |t| 41,046 (flagged),
//!     `null` 1.11; fixed all-zero, dense and sparse `b` against random `b`
//!     gave 1.44, 2.23 and 1.22, and all-zero with the caches evicted before
//!     each call 1.23. No leak detected.
//!   - AArch64: the `timing-aarch64` CI job runs every mode on a GitHub
//!     macOS runner, with DIT off and on. Results from a shared virtual
//!     machine are weak evidence either way. An earlier version of this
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

use core::fmt;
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
                write!(
                    f,
                    "{buffer} buffer has {actual} words, expected {bound}{expected}"
                )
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
    karatsuba_scratch: usize,
    scratch: usize,
}

impl Ring {
    /// Creates the ring for `r`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidDegree`] if `r` is zero, or if the scratch buffer
    /// would exceed `isize::MAX` bytes, the largest slice Rust allows.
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
        let Some(karatsuba_scratch) = karatsuba::scratch_words(words) else {
            return Err(Error::InvalidDegree);
        };
        // Two masked operand copies and the 2w-word product, then Karatsuba.
        // `4 * words` cannot overflow: `words <= usize::MAX / 64 + 1`.
        let Some(scratch) = (4 * words).checked_add(karatsuba_scratch) else {
            return Err(Error::InvalidDegree);
        };
        // Scratch is the largest buffer, so if it fits in a slice so does
        // every other one.
        match scratch.checked_mul(size_of::<u64>()) {
            Some(bytes) if bytes <= isize::MAX.unsigned_abs() => {}
            _ => return Err(Error::InvalidDegree),
        }
        Ok(Self {
            r,
            words,
            last_mask,
            karatsuba_scratch,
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
    /// Roughly `8 * words()`: `4 * words()` for the operand copies and the
    /// full product, and about as much again for Karatsuba.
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
    /// Words past that prefix are not touched. The base case also uses about
    /// 720 bytes of stack for operand-derived words, which it zeroes before
    /// returning. Wiping `a`, `b` and `out` is up to the caller, and copies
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
        {
            let (ca, rest) = scratch.split_at_mut(w);
            let (cb, rest) = rest.split_at_mut(w);
            let (product, rest) = rest.split_at_mut(2 * w);
            let karatsuba_scratch = &mut rest[..self.karatsuba_scratch];

            // Masking the copies makes the result independent of input
            // padding, without a data-dependent check.
            ca.copy_from_slice(a);
            cb.copy_from_slice(b);
            ca[w - 1] &= self.last_mask;
            cb[w - 1] &= self.last_mask;

            karatsuba::mul(product, ca, cb, karatsuba_scratch);
            self.reduce(out, product);
        }
        // The operand copies and partial products reveal the operands, which
        // may be secret, so they must not outlive the call.
        scratch.zeroize();
        Ok(())
    }

    /// Folds a full product of two reduced elements into `out`.
    ///
    /// Both factors have degree below `r`, so the product has degree at most
    /// `2r - 2` and one fold `low + (p >> r)` reduces it. The branch on
    /// `r % 64` and the index arithmetic depend only on `r`.
    #[allow(
        clippy::integer_division_remainder_used,
        reason = "r is public, and the divisor is the constant 64"
    )]
    fn reduce(&self, out: &mut [u64], product: &[u64]) {
        let w = self.words;
        let q = self.r / WORD_BITS;
        let s = self.r % WORD_BITS;
        for (i, o) in out.iter_mut().enumerate() {
            // Word i of p >> r. When s != 0, q = w - 1 and q + i + 1 <= 2w - 1;
            // when s == 0, q = w and q + i <= 2w - 1.
            let wrapped = if s == 0 {
                product[q + i]
            } else {
                (product[q + i] >> s) | (product[q + i + 1] << (WORD_BITS - s))
            };
            let low = if i == w - 1 {
                product[i] & self.last_mask
            } else {
                product[i]
            };
            *o = low ^ wrapped;
        }
        // Defensive: `low` is masked and `wrapped` has degree at most
        // `r - 2`, so the padding bits are already clear.
        out[w - 1] &= self.last_mask;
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
