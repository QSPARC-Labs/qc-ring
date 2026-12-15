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
//! # Backends
//!
//! Where the CPU has a carry-less multiply instruction (PCLMULQDQ on
//! x86-64, PMULL on AArch64), the base case of the product uses it:
//!
//! - chosen at compile time, with no check, when the build enables it:
//!   `-C target-feature=+pclmulqdq` or a `-C target-cpu` that has it, or
//!   the `aes` feature on AArch64, on by default for
//!   `aarch64-apple-darwin`. On `x86_64-unknown-none`, which has no SSE,
//!   the default build uses the portable base case, and Rust 1.100.1
//!   rejects a build with `+pclmulqdq`;
//! - otherwise detected at run time through `cpufeatures` and cached, on
//!   x86-64 with an operating system (not SGX or UEFI) and on 64-bit
//!   AArch64 Linux and Android, where detection calls `getauxval` and so
//!   links the C library. The choice depends only on the CPU.
//!
//! The carry-less multiply runs SIMD instructions, so the environment must
//! allow them and save their registers across context switches and
//! interrupts. An operating system does this for user processes. In a
//! kernel or other bare-metal code it is up to the caller, whether the
//! instruction is chosen at compile time or detected at run time:
//! detection only asks whether the CPU has it.
//!
//! Other targets and CPUs use a portable base case. Build with
//! `--cfg qc_ring_backend="portable"` to use it on every CPU, without the
//! run-time check and without any `unsafe` code in the library. The
//! [implementation notes][impl] describe the algorithms and give
//! measurements.
//!
//! # Constant time
//!
//! The sequence of operations is designed to depend only on `r` and, for
//! [`Ring::square_n`], the public exponent `n`, never on operand values: no
//! branches, early exits, or memory indices derived from operands, and no
//! integer multiply or divide instructions. The one exception is the right
//! operand `public_b` of [`Ring::mul_vartime`] and [`Ring::mul_acc_vartime`],
//! which selects the table rows that their table base case reads: it must be
//! public.
//!
//! No instruction is guaranteed to take data-independent time unless the
//! CPU vendor says so. PCLMULQDQ is on Intel's list of such instructions;
//! on CPUs that enumerate the DOITM control, the guarantee holds only while
//! that mode is active, normally because the operating system set it. Arm's guarantee for
//! PMULL holds only while `PSTATE.DIT` is set. This crate sets neither.
//!
//! The compiled code is checked with Valgrind Memcheck (x86-64, i686),
//! BINSEC (Cortex-M3, RV32I, x86-64), a scan for multiply and divide
//! instructions (Cortex-M and RV32), Intel's list (the default and
//! `+pclmulqdq` x86-64 builds, without AVX), and product checks with instruction counts under
//! QEMU (Cortex-M3, RV32I). Memcheck,
//! BINSEC, the instruction scan and the QEMU check have each caught a
//! planted fault, some on earlier code. Timing tests found two
//! differences for all-zero inputs: [`Ring::invert`] in the portable build
//! on one x86-64 CPU at its normal clock, not with the clock held at base
//! frequency, likely from frequency scaling (the Hertzbleed effect); and
//! version 0.1.0 on one AArch64 CPU with DIT off. The [full record][ct]
//! gives the targets, dates, versions, controls and results.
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
//!
//! [ct]: https://github.com/QSPARC-Labs/qc-ring/blob/main/docs/constant-time.md
//! [impl]: https://github.com/QSPARC-Labs/qc-ring/blob/main/docs/implementation.md

#![no_std]
// Unsafe code is denied in every build, and forbidden in every build
// without the carry-less multiply backend, so that nothing there can allow
// it. Where the backend is compiled, each function of `clmul` with unsafe
// code allows it for itself: `forbid` could not be relaxed there. The
// condition is that of `cfg_clmul!` below, which a crate attribute cannot
// use.
#![deny(unsafe_code)]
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

/// Compiles the items of its `if` block in builds with the carry-less
/// multiply backend, `clmul`, and those of its `else` block in the others.
///
/// The backend is compiled in two cases: where the build enables the
/// instruction (on any x86-64 or AArch64 target; Rust's Apple AArch64
/// targets enable it), or else where `cpufeatures` can detect it at run
/// time: x86-64 with an operating system, and 64-bit AArch64 Linux and
/// Android (not ILP32, which `cpufeatures` does not support).
/// `--cfg qc_ring_backend="portable"` leaves it out. The unsafe-code lint
/// above repeats this condition, and the `cpufeatures` dependency in
/// Cargo.toml repeats its run-time platform part.
macro_rules! cfg_clmul {
    (if { $($clmul:item)* } else { $($portable:item)* }) => {
        cfg_clmul! {
            @cfg(all(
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
            ))
            { $($clmul)* } else { $($portable)* }
        }
    };
    (@cfg($cond:meta) { $($clmul:item)* } else { $($portable:item)* }) => {
        $( #[cfg($cond)] $clmul )*
        $( #[cfg(not($cond))] $portable )*
    };
}

// The top level of the product, `product`: the carry-less multiply base
// case where it is compiled, which falls back to `toom` where it selects the
// base case at run time, and `toom` elsewhere. `cargo fmt` does not see a
// module declared inside a macro, so CI checks `src/clmul.rs` with rustfmt.
cfg_clmul! {
    if {
        mod clmul;
        use clmul as product;
    } else {
        use toom as product;
    }
}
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

mod error;

use error::check_exact;
pub use error::{Buffer, Error};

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
    /// Builds that select the carry-less multiply at compile time (see
    /// [Backends](crate#backends)) need less: about `3 * words()`, `2 * words()` for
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
    /// [`Ring::mul`] on x86-64 ([measurements]). Where the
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
    /// [measurements]: https://github.com/QSPARC-Labs/qc-ring/blob/main/docs/implementation.md#public-operand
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
    /// # Examples
    ///
    /// HQC-1 works in the ring with `r = 17669`. A public key holds a seed,
    /// from which `h` is expanded, and `s = x + h y`. Encryption computes
    /// `u = r1 + h r2` and `v`, the encoded message plus `s r2 + e`, truncated.
    /// [`Ring::mul_acc`] adds a product into a buffer that already holds the
    /// other terms, so each product is one call, and since `h` and `s` are
    /// public, [`Ring::mul_acc_vartime`] can take them as its public operand.
    /// Expanding `h`, sampling the sparse vectors, encoding the message and
    /// truncating `v` are up to the scheme.
    ///
    /// ```
    /// use qc_ring::Ring;
    ///
    /// const HQC1: Ring = match Ring::new(17669) {
    ///     Ok(ring) => ring,
    ///     Err(_) => panic!("r = 17669 is valid"),
    /// };
    /// const W: usize = HQC1.words();
    /// let mut scratch = [0u64; HQC1.scratch_words()];
    ///
    /// // The scheme expands `h` from the public seed; here `h` is x^2 + 1.
    /// let mut h_bytes = [0u8; HQC1.bytes()];
    /// h_bytes[0] = 0b101;
    /// let mut h = [0u64; W];
    /// HQC1.load_bytes(&mut h, &h_bytes)?;
    ///
    /// // Sparse secrets from the scheme's sampler; here r1 = x and r2 = 1.
    /// let (mut r1, mut r2) = ([0u64; W], [0u64; W]);
    /// r1[0] = 0b10;
    /// r2[0] = 1;
    ///
    /// // u = r1 + h r2: start from r1, then add the product. h is public,
    /// // r2 secret.
    /// let mut u = r1;
    /// HQC1.mul_acc_vartime(&mut u, &r2, &h, &mut scratch)?;
    /// assert_eq!(u[0], 0b111);
    ///
    /// let mut u_bytes = [0u8; HQC1.bytes()];
    /// HQC1.store_bytes(&mut u_bytes, &u)?;
    /// # Ok::<(), qc_ring::Error>(())
    /// ```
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
        check_exact(Buffer::Out, out.len(), self.words)?;
        check_exact(Buffer::A, a.len(), self.words)?;
        if self.r & 1 == 1 {
            power::frobenius_odd(out, a, self.r, n);
            out[self.words - 1] &= self.last_mask;
        } else {
            power::frobenius_even(out, a, self.r, n);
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
    /// # Examples
    ///
    /// BIKE-L1 works in the ring with `r = 12323`, and key generation sets
    /// `h = h1 h0^-1`. [`Ring::invert`] supports every BIKE length; the test
    /// suite checks this against the official known-answer keys.
    ///
    /// ```
    /// use qc_ring::Ring;
    ///
    /// const BIKE1: Ring = match Ring::new(12323) {
    ///     Ok(ring) => ring,
    ///     Err(_) => panic!("r = 12323 is valid"),
    /// };
    /// const W: usize = BIKE1.words();
    ///
    /// // h0 and h1 come from the scheme's sampler, with odd weight. Here
    /// // h0 = 1 + x + x^2 and h1 = x.
    /// let (mut h0, mut h1) = ([0u64; W], [0u64; W]);
    /// h0[0] = 0b111;
    /// h1[0] = 0b10;
    ///
    /// let mut h0_inv = [0u64; W];
    /// let mut scratch = [0u64; BIKE1.invert_scratch_words()];
    /// let invertible = BIKE1.invert(&mut h0_inv, &h0, &mut scratch)?;
    /// // h0 has odd weight and is not all ones, so it is invertible.
    /// assert!(invertible);
    ///
    /// let mut h = [0u64; W];
    /// BIKE1.mul(&mut h, &h1, &h0_inv, &mut scratch)?;
    ///
    /// // Check: h h0 = h1.
    /// let mut check = [0u64; W];
    /// BIKE1.mul(&mut check, &h, &h0, &mut scratch)?;
    /// assert_eq!(check, h1);
    /// # Ok::<(), qc_ring::Error>(())
    /// ```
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
        // r = 64 q + shift: x^r is bit `shift` of word q.
        let q = self.r / WORD_BITS;
        let shift = self.r % WORD_BITS;
        let end = offset + piece.len();
        debug_assert!(end <= 2 * w);
        // Words below word w, as they are.
        for t in offset..end.min(w) {
            out[t] ^= piece[t - offset];
        }
        // Word t from word q up, moved down by r bits. When shift == 0,
        // q = w and t - q < w. When shift != 0, q = w - 1, and word t goes to
        // words t - q and t - q - 1. Only t = 2w - 1 reaches t - q = w, and the
        // bits it would put there are at 2r - 1 or above, so zero.
        for t in offset.max(q)..end {
            let x = piece[t - offset];
            let i = t - q;
            if shift == 0 {
                out[i] ^= x;
            } else {
                if i < w {
                    out[i] ^= x >> shift;
                }
                if i > 0 {
                    out[i - 1] ^= x << (WORD_BITS - shift);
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
        // r = 64 q + shift: x^r is bit `shift` of word q.
        let q = self.r / WORD_BITS;
        let shift = self.r % WORD_BITS;
        for (i, o) in out.iter_mut().enumerate() {
            // Word i of p >> r. When shift != 0, q = w - 1 and
            // q + i + 1 <= 2w - 1; when shift == 0, q = w and q + i <= 2w - 1.
            let wrapped = if shift == 0 {
                product(q + i)
            } else {
                (product(q + i) >> shift) | (product(q + i + 1) << (WORD_BITS - shift))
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

/// One of the products of [`Ring`], `mul` for one, for tests that run
/// each.
#[cfg(test)]
type ProductFn = fn(&Ring, &mut [u64], &[u64], &[u64], &mut [u64]) -> Result<(), Error>;

#[cfg(test)]
mod test_rng;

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
