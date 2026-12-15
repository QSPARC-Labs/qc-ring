//! Base case of the product on the CPU's carry-less multiply: PCLMULQDQ on
//! x86-64 and PMULL on AArch64, each of which multiplies two 64-bit words as
//! polynomials over GF(2) into 128 bits.
//!
//! The instruction is selected at compile time when the build enables it
//! (the `pclmulqdq` target feature on x86-64, `aes` on AArch64), and
//! otherwise at run time, where the crate can ask the CPU or the operating
//! system whether it has the instruction (see [`Clmul`]). The kernel, [`mul`],
//! is compiled with the target feature in both cases, so the intrinsics are
//! inlined into it; only the Karatsuba levels above it are compiled for the
//! baseline target. It is called once per base-case product, on up to 20
//! words, so the call costs little next to the product.
//!
//! This is the only module of the crate with `unsafe` code. The
//! `core::arch` intrinsics must be called in an `unsafe` block, and so must
//! the kernel, an `unsafe fn` compiled with the target feature. Each block
//! calls intrinsics on values only, never on pointers, so it relies on two
//! things: that the CPU has the instruction, which its `SAFETY` comment
//! explains, and that the environment lets SIMD instructions run and saves
//! their registers across context switches and interrupts. An operating
//! system does the second for user processes; in a kernel or other
//! bare-metal code it is up to the caller, whether the instruction is
//! selected at compile time or detected at run time, since detection only
//! asks whether the CPU has it. The crate denies unsafe code; each function
//! here that has some allows it for itself, with `#[expect(unsafe_code)]`.
//!
//! The operands are split into lanes of two words. Each pair of lanes is
//! multiplied by one Karatsuba step on words, three carry-less multiplies,
//! and the product is formed one lane at a time from the pairs that land
//! on it. Every loop bound depends only on the operand length. The
//! threshold and the choice of Karatsuba alone above this base case were
//! measured at the HQC and BIKE ring lengths on x86-64 (Rust 1.100.1): base
//! cases of 20 to 32 words were within about 10% of each other and 15% or
//! more faster than 16 words at some lengths; 20 has the least code. A
//! 256-bit VPCLMULQDQ variant was no faster on the CPU measured, and
//! Valgrind cannot run it, so it is left out.

use crate::karatsuba::{self, BaseCase};
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    all(target_arch = "aarch64", target_feature = "aes")
)))]
use crate::toom;
use zeroize::Zeroize;

/// Operand length, in 64-bit words, at or below which this base case is
/// used.
pub(crate) const BASE_WORDS: usize = 20;

/// Lanes of two words in an operand of `BASE_WORDS` words.
const LANES: usize = BASE_WORDS.div_ceil(2);

/// The carry-less multiply base case. A value of this type exists only
/// where the CPU has the instruction, which is what makes it safe to call
/// the kernel through it in an environment that allows SIMD instructions
/// (see the module documentation).
///
/// Whether the CPU has the instruction is public: it depends on the
/// hardware, never on the operands. Selecting a base case from it is a
/// branch on a public flag.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Clmul(());

impl Clmul {
    /// The base case, in builds that enable the instruction at compile time
    /// and so may run only on CPUs that have it.
    #[cfg(any(
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        all(target_arch = "aarch64", target_feature = "aes")
    ))]
    pub(crate) const fn new() -> Self {
        Self(())
    }

    /// The base case if this CPU has the instruction, `None` if not.
    ///
    /// The answer comes from `cpufeatures`: CPUID on x86-64, and
    /// `getauxval` (through `libc`) on 64-bit AArch64 Linux and Android. It
    /// is cached in an atomic once computed; threads that make their first
    /// calls at the same time may each compute it, with the same result.
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        all(target_arch = "aarch64", target_feature = "aes")
    )))]
    #[inline]
    pub(crate) fn detect() -> Option<Self> {
        #[cfg(test)]
        tests::DETECT_CALLS.set(tests::DETECT_CALLS.get() + 1);
        if detected::get() && !portable_forced() {
            Some(Self(()))
        } else {
            None
        }
    }
}

// The `cpufeatures` check behind `Clmul::detect`. Rust's `aes` feature on
// AArch64 needs FEAT_AES and FEAT_PMULL (and implies `neon`), and
// `cpufeatures` checks all of them.
#[cfg(all(target_arch = "x86_64", not(target_feature = "pclmulqdq")))]
cpufeatures::new!(detected, "pclmulqdq");
#[cfg(all(target_arch = "aarch64", not(target_feature = "aes")))]
cpufeatures::new!(detected, "aes");

/// Whether a test has asked for the portable base case on this thread (see
/// `tests::portable`); never outside the tests.
#[cfg(not(any(
    test,
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    all(target_arch = "aarch64", target_feature = "aes")
)))]
const fn portable_forced() -> bool {
    false
}

#[cfg(all(
    test,
    not(any(
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        all(target_arch = "aarch64", target_feature = "aes")
    ))
))]
use tests::portable_forced;

impl BaseCase for Clmul {
    const WORDS: usize = BASE_WORDS;

    #[inline(always)]
    #[expect(unsafe_code, reason = "calls the kernel, which needs the instruction")]
    fn mul(self, out: &mut [u64], a: &[u64], b: &[u64], last: u64) {
        // SAFETY: `self` exists, so the CPU has the instruction (see
        // `Clmul`). The environment allowing SIMD instructions, the other
        // precondition of `mul`, is the caller's (see the module
        // documentation).
        unsafe { mul(out, a, b, last) }
    }
}

/// The base case of this build on this CPU, by the names the tests and CI
/// use: `static` where it is selected at compile time, else
/// `dispatch-clmul` or `dispatch-portable`.
#[cfg(test)]
pub(crate) fn selected_base_case() -> &'static str {
    #[cfg(any(
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        all(target_arch = "aarch64", target_feature = "aes")
    ))]
    return "static";
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        all(target_arch = "aarch64", target_feature = "aes")
    )))]
    match Clmul::detect() {
        Some(_) => "dispatch-clmul",
        None => "dispatch-portable",
    }
}

/// Scratch words [`mul_pieces`] needs for `n`-word operands, or `None` on
/// overflow: that of Karatsuba over this base case.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    all(target_arch = "aarch64", target_feature = "aes")
))]
pub(crate) const fn pieces_scratch_words(n: usize) -> Option<usize> {
    karatsuba::pieces_scratch_words::<Clmul>(n)
}

/// Scratch words [`mul_pieces`] needs for `n`-word operands, or `None` on
/// overflow: enough for either base case, since the choice is made at run
/// time. At the HQC and BIKE lengths the portable product needs more.
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    all(target_arch = "aarch64", target_feature = "aes")
)))]
pub(crate) const fn pieces_scratch_words(n: usize) -> Option<usize> {
    match (
        karatsuba::pieces_scratch_words::<Clmul>(n),
        toom::pieces_scratch_words(n),
    ) {
        (Some(x), Some(y)) if x >= y => Some(x),
        (Some(_), y) => y,
        (None, _) => None,
    }
}

/// Passes the product `a * b` to `add` in pieces, as `toom::mul_pieces`
/// does: Karatsuba over this base case. Toom-3 over it was slower at every
/// length measured.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    all(target_arch = "aarch64", target_feature = "aes")
))]
pub(crate) fn mul_pieces(
    a: &[u64],
    b: &[u64],
    last: u64,
    scratch: &mut [u64],
    add: impl FnMut(usize, &[u64]),
) {
    karatsuba::mul_pieces(a, b, last, scratch, Clmul::new(), add);
}

/// [`mul_pieces`] for a public `b`: the same product, since the carry-less
/// multiply is as fast with either operand public.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    all(target_arch = "aarch64", target_feature = "aes")
))]
pub(crate) fn mul_pieces_vartime(
    a: &[u64],
    b: &[u64],
    last: u64,
    scratch: &mut [u64],
    add: impl FnMut(usize, &[u64]),
) {
    mul_pieces(a, b, last, scratch, add);
}

/// Passes the product `a * b` to `add` in pieces, as `toom::mul_pieces`
/// does: Karatsuba over this base case if the CPU has the instruction, and
/// `toom::mul_pieces` over the portable one if not. The branch depends only
/// on the CPU, never on the operands. `scratch` must hold
/// [`pieces_scratch_words`], enough for either.
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    all(target_arch = "aarch64", target_feature = "aes")
)))]
pub(crate) fn mul_pieces(
    a: &[u64],
    b: &[u64],
    last: u64,
    scratch: &mut [u64],
    add: impl FnMut(usize, &[u64]),
) {
    match Clmul::detect() {
        Some(clmul) => karatsuba::mul_pieces(a, b, last, scratch, clmul, add),
        None => toom::mul_pieces(a, b, last, scratch, add),
    }
}

/// [`mul_pieces`] for a public `b`: Karatsuba over this base case if the
/// CPU has the instruction, as for [`mul_pieces`], and
/// `toom::mul_pieces_vartime` over the table base case if not, in place of
/// the portable one. The branch depends only on the CPU.
#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "pclmulqdq"),
    all(target_arch = "aarch64", target_feature = "aes")
)))]
pub(crate) fn mul_pieces_vartime(
    a: &[u64],
    b: &[u64],
    last: u64,
    scratch: &mut [u64],
    add: impl FnMut(usize, &[u64]),
) {
    match Clmul::detect() {
        Some(clmul) => karatsuba::mul_pieces(a, b, last, scratch, clmul, add),
        None => toom::mul_pieces_vartime(a, b, last, scratch, add),
    }
}

/// Writes `a * b` into `out` for operands of `1 <= n <= BASE_WORDS` words,
/// dispatching on the public number of lanes so that each size gets
/// fixed-size, unrolled code.
///
/// Contract as for the portable base case: `a.len() == b.len() == n`,
/// `out.len() == 2 * n`, and the last word of `a` and of `b` is read through
/// the mask `last`.
///
/// # Safety
///
/// The CPU must have the carry-less multiply: PCLMULQDQ on x86-64, `FEAT_AES`
/// and `FEAT_PMULL` on AArch64. Call it through [`Clmul`]. The environment
/// must also allow SIMD instructions (see the module documentation).
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "pclmulqdq"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "aes"))]
#[expect(unsafe_code, reason = "needs the instruction; calls `mul_lanes`")]
unsafe fn mul(out: &mut [u64], a: &[u64], b: &[u64], last: u64) {
    #[cfg(test)]
    tests::KERNEL_CALLS.set(tests::KERNEL_CALLS.get() + 1);
    // SAFETY: for every arm, `mul_lanes` has the same target feature and
    // precondition as this function.
    unsafe {
        match a.len().div_ceil(2) {
            1 => mul_lanes::<1>(out, a, b, last),
            2 => mul_lanes::<2>(out, a, b, last),
            3 => mul_lanes::<3>(out, a, b, last),
            4 => mul_lanes::<4>(out, a, b, last),
            5 => mul_lanes::<5>(out, a, b, last),
            6 => mul_lanes::<6>(out, a, b, last),
            7 => mul_lanes::<7>(out, a, b, last),
            8 => mul_lanes::<8>(out, a, b, last),
            9 => mul_lanes::<9>(out, a, b, last),
            10 => mul_lanes::<10>(out, a, b, last),
            _ => unreachable!("clmul::mul: operands of 0 or more than BASE_WORDS words"),
        }
    }
}

/// Writes `a * b` into `out` for operands of `2 L - 1` or `2 L` words; an
/// odd length is padded with a zero word. The last word of each operand is
/// read through `last`.
///
/// With lanes `x_i = x_i0 + t x_i1` and `y_j` likewise, where `t = x^64`,
/// each lane product is `l + t m + t^2 h` with `l = x_i0 y_j0`,
/// `h = x_i1 y_j1` and `m = (x_i0 + x_i1)(y_j0 + y_j1) + l + h`. The lanes
/// of the product are formed in order: for lane `k`, the sums of `l`, `h`
/// and `(x_i0 + x_i1)(y_j0 + y_j1)` over `i + j = k` are accumulated in
/// registers, and `m` is formed from them once.
///
/// # Safety
///
/// The preconditions of [`mul`]. The lengths are checked by slice indexing,
/// not assumed.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "pclmulqdq"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "aes"))]
#[inline]
#[expect(unsafe_code, reason = "needs the instruction; calls the lane products")]
unsafe fn mul_lanes<const L: usize>(out: &mut [u64], a: &[u64], b: &[u64], last: u64) {
    let n = a.len();
    debug_assert!(n.div_ceil(2) == L && b.len() == n && out.len() == 2 * n);
    let mut x = [Lane::zero(); LANES];
    let mut y = [Lane::zero(); LANES];
    let mut fx = [Lane::zero(); LANES];
    let mut fy = [Lane::zero(); LANES];
    // Lane L - 1 holds the last word, read through `last`: its low word
    // when n is odd, with the zero padding above it, else its high word.
    // The choice depends only on n.
    let last_lane = |v: &[u64]| {
        if n & 1 == 1 {
            Lane::new(v[n - 1] & last, 0)
        } else {
            Lane::new(v[n - 2], v[n - 1] & last)
        }
    };
    for i in 0..L - 1 {
        x[i] = Lane::new(a[2 * i], a[2 * i + 1]);
        y[i] = Lane::new(b[2 * i], b[2 * i + 1]);
    }
    x[L - 1] = last_lane(a);
    y[L - 1] = last_lane(b);
    for i in 0..L {
        fx[i] = x[i].fold();
        fy[i] = y[i].fold();
    }

    // Lane k of the product is low_k + t m_k + t (m_(k-1) + t high_(k-1)),
    // where the last two terms are carried over from k - 1. The product has
    // 2n words, so an odd-length product ends one lane early: its last lane
    // is zero and is not written.
    let mut carry = Lane::zero();
    for k in 0..n {
        let mut low = Lane::zero();
        let mut high = Lane::zero();
        let mut mid = Lane::zero();
        for i in k.saturating_sub(L - 1)..=k.min(L - 1) {
            let j = k - i;
            // SAFETY: the caller of this function guarantees the
            // carry-less multiply, the only precondition of these calls.
            unsafe {
                low = low.xor(x[i].mul_low(y[j]));
                high = high.xor(x[i].mul_high(y[j]));
                mid = mid.xor(fx[i].mul_low(fy[j]));
            }
        }
        let m = mid.xor(low).xor(high);
        let lane = low.xor(m.shift_up()).xor(carry);
        carry = high.xor(m.shift_down());
        (out[2 * k], out[2 * k + 1]) = lane.words();
    }

    // The lanes are derived from the operands, which may be secret.
    x.zeroize();
    y.zeroize();
    fx.zeroize();
    fy.zeroize();
}

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{
    __m128i, _mm_clmulepi64_si128, _mm_cvtsi128_si64, _mm_set_epi64x, _mm_shuffle_epi32,
    _mm_slli_si128, _mm_srli_si128, _mm_unpackhi_epi64, _mm_xor_si128,
};

/// Two words `w0 + x^64 w1` in one 128-bit register.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Lane(__m128i);

// Every intrinsic below needs SSE2, except `_mm_clmulepi64_si128`, which
// needs PCLMULQDQ and is called only from the `unsafe` methods that require
// it. Every x86-64 CPU has SSE2, and the x86-64 targets with an operating
// system enable it. `x86_64-unknown-none` does not, and compiles this module
// only with `+pclmulqdq`, which implies SSE2; Rust 1.100.1 rejects that
// build (rust-lang/rust#117938). Its default build leaves this module out
// and uses the portable base case. None takes a pointer, so beyond these features the
// intrinsics rely only on the environment allowing SIMD instructions (see
// the module documentation).
#[cfg(target_arch = "x86_64")]
impl Lane {
    #[inline(always)]
    fn zero() -> Self {
        Self::new(0, 0)
    }

    #[inline(always)]
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_wrap,
        reason = "the casts reinterpret the bits of each word"
    )]
    #[expect(unsafe_code, reason = "calls an SSE2 intrinsic")]
    fn new(w0: u64, w1: u64) -> Self {
        // SAFETY: needs SSE2 (see above `impl Lane`).
        Self(unsafe { _mm_set_epi64x(w1 as i64, w0 as i64) })
    }

    #[inline(always)]
    #[allow(
        clippy::as_conversions,
        clippy::cast_sign_loss,
        reason = "the casts reinterpret the bits of each word"
    )]
    #[expect(unsafe_code, reason = "calls SSE2 intrinsics")]
    fn words(self) -> (u64, u64) {
        // SAFETY: needs SSE2 (see above `impl Lane`).
        unsafe {
            (
                _mm_cvtsi128_si64(self.0) as u64,
                _mm_cvtsi128_si64(_mm_unpackhi_epi64(self.0, self.0)) as u64,
            )
        }
    }

    #[inline(always)]
    #[expect(unsafe_code, reason = "calls an SSE2 intrinsic")]
    fn xor(self, other: Self) -> Self {
        // SAFETY: needs SSE2 (see above `impl Lane`).
        Self(unsafe { _mm_xor_si128(self.0, other.0) })
    }

    /// `(w0 + w1) + x^64 (w0 + w1)`, for the Karatsuba middle product.
    #[inline(always)]
    #[expect(unsafe_code, reason = "calls SSE2 intrinsics")]
    fn fold(self) -> Self {
        // SAFETY: needs SSE2 (see above `impl Lane`).
        Self(unsafe { _mm_xor_si128(self.0, _mm_shuffle_epi32::<0x4e>(self.0)) })
    }

    /// The low word times `x^64`; the high word is shifted out.
    #[inline(always)]
    #[expect(unsafe_code, reason = "calls an SSE2 intrinsic")]
    fn shift_up(self) -> Self {
        // SAFETY: needs SSE2 (see above `impl Lane`).
        Self(unsafe { _mm_slli_si128::<8>(self.0) })
    }

    /// The high word moved to the low word, divided by `x^64`.
    #[inline(always)]
    #[expect(unsafe_code, reason = "calls an SSE2 intrinsic")]
    fn shift_down(self) -> Self {
        // SAFETY: needs SSE2 (see above `impl Lane`).
        Self(unsafe { _mm_srli_si128::<8>(self.0) })
    }

    /// Carry-less product of the low words.
    ///
    /// # Safety
    ///
    /// The CPU must have PCLMULQDQ, and the environment must allow SIMD
    /// instructions (see the module documentation).
    #[inline(always)]
    #[expect(unsafe_code, reason = "needs PCLMULQDQ; calls its intrinsic")]
    unsafe fn mul_low(self, other: Self) -> Self {
        // SAFETY: the caller guarantees PCLMULQDQ, which the intrinsic
        // needs, and an environment that allows it; it takes no pointer.
        Self(unsafe { _mm_clmulepi64_si128::<0x00>(self.0, other.0) })
    }

    /// Carry-less product of the high words.
    ///
    /// # Safety
    ///
    /// The CPU must have PCLMULQDQ, and the environment must allow SIMD
    /// instructions (see the module documentation).
    #[inline(always)]
    #[expect(unsafe_code, reason = "needs PCLMULQDQ; calls its intrinsic")]
    unsafe fn mul_high(self, other: Self) -> Self {
        // SAFETY: as in `mul_low`.
        Self(unsafe { _mm_clmulepi64_si128::<0x11>(self.0, other.0) })
    }
}

#[cfg(target_arch = "x86_64")]
impl Zeroize for Lane {
    fn zeroize(&mut self) {
        self.0.zeroize();
    }
}

/// Two words `w0 + x^64 w1` in one 128-bit integer.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
struct Lane(u128);

#[cfg(target_arch = "aarch64")]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "truncation takes the low word of a lane"
)]
impl Lane {
    #[inline(always)]
    fn zero() -> Self {
        Self(0)
    }

    #[inline(always)]
    fn new(w0: u64, w1: u64) -> Self {
        Self(u128::from(w0) | (u128::from(w1) << 64))
    }

    #[inline(always)]
    fn words(self) -> (u64, u64) {
        (self.0 as u64, (self.0 >> 64) as u64)
    }

    #[inline(always)]
    fn xor(self, other: Self) -> Self {
        Self(self.0 ^ other.0)
    }

    /// `(w0 + w1) + x^64 (w0 + w1)`, for the Karatsuba middle product.
    #[inline(always)]
    fn fold(self) -> Self {
        let (w0, w1) = self.words();
        Self::new(w0 ^ w1, w0 ^ w1)
    }

    /// The low word times `x^64`; the high word is shifted out.
    #[inline(always)]
    fn shift_up(self) -> Self {
        Self(self.0 << 64)
    }

    /// The high word moved to the low word, divided by `x^64`.
    #[inline(always)]
    fn shift_down(self) -> Self {
        Self(self.0 >> 64)
    }

    /// Carry-less product of the low words.
    ///
    /// # Safety
    ///
    /// As for [`pmull`].
    #[inline(always)]
    #[expect(unsafe_code, reason = "needs PMULL; calls `pmull`")]
    unsafe fn mul_low(self, other: Self) -> Self {
        // SAFETY: the caller's guarantee is that of `pmull`.
        Self(unsafe { pmull(self.0 as u64, other.0 as u64) })
    }

    /// Carry-less product of the high words.
    ///
    /// # Safety
    ///
    /// As for [`pmull`].
    #[inline(always)]
    #[expect(unsafe_code, reason = "needs PMULL; calls `pmull`")]
    unsafe fn mul_high(self, other: Self) -> Self {
        // SAFETY: the caller's guarantee is that of `pmull`.
        Self(unsafe { pmull((self.0 >> 64) as u64, (other.0 >> 64) as u64) })
    }
}

/// Carry-less product of two words, by PMULL.
///
/// # Safety
///
/// The CPU must have `FEAT_AES` and `FEAT_PMULL` (Rust's `aes` feature,
/// which implies `neon`), and the environment must allow SIMD instructions
/// (see the module documentation).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[expect(unsafe_code, reason = "needs PMULL; calls its intrinsic")]
unsafe fn pmull(a: u64, b: u64) -> u128 {
    // SAFETY: the caller guarantees the features `vmull_p64` requires and an
    // environment that allows them; it takes no pointer.
    unsafe { core::arch::aarch64::vmull_p64(a, b) }
}

#[cfg(target_arch = "aarch64")]
impl Zeroize for Lane {
    fn zeroize(&mut self) {
        self.0.zeroize();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    extern crate alloc;
    extern crate std;
    use super::{BASE_WORDS, Clmul};
    use crate::karatsuba::{self, BaseCase, tests as karatsuba_tests};
    use crate::test_rng::next;
    use alloc::{vec, vec::Vec};
    use core::cell::Cell;

    std::thread_local! {
        /// Calls of the kernel on this thread, counted in test builds.
        pub(crate) static KERNEL_CALLS: Cell<usize> = const { Cell::new(0) };

        /// Calls of `Clmul::detect` on this thread, counted in test builds.
        pub(crate) static DETECT_CALLS: Cell<usize> = const { Cell::new(0) };
    }

    /// A product through the public API calls the kernel exactly when this
    /// build and CPU select it, so a run that reports the carry-less
    /// multiply has also executed it. It calls `Clmul::detect` exactly when
    /// the selection is made at run time: a run that reports `static` calls
    /// the kernel and not the run-time check, and one that reports
    /// `dispatch-clmul` calls both. CI relies on this in place of looking
    /// for function names in the coverage report. The same holds for the
    /// product with a public operand.
    #[test]
    fn product_runs_the_selected_kernel() {
        let selected = super::selected_base_case();
        let expected = (selected != "dispatch-portable", selected != "static");
        assert_eq!(calls(crate::Ring::mul), expected, "{selected}");
        assert_eq!(calls(crate::Ring::mul_vartime), expected, "{selected}");
    }

    /// Whether the product `f`, on this thread, calls the kernel and
    /// whether it calls `Clmul::detect`. Both counters are read around the
    /// product call alone.
    fn calls(f: crate::ProductFn) -> (bool, bool) {
        let ring = crate::Ring::new(12323).unwrap();
        let a = vec![0x9e37_79b9_7f4a_7c15; ring.words()];
        let mut out = vec![0; ring.words()];
        let mut scratch = vec![0; ring.scratch_words()];
        let (kernel, detect) = (KERNEL_CALLS.get(), DETECT_CALLS.get());
        f(&ring, &mut out, &a, &a, &mut scratch).unwrap();
        (KERNEL_CALLS.get() > kernel, DETECT_CALLS.get() > detect)
    }

    /// The base case, if this CPU has the instruction. Every test of it
    /// runs only then; the coverage check of CI fails if they do not run.
    #[cfg(any(
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        all(target_arch = "aarch64", target_feature = "aes")
    ))]
    pub(crate) fn available() -> Option<Clmul> {
        Some(Clmul::new())
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        all(target_arch = "aarch64", target_feature = "aes")
    )))]
    pub(crate) use runtime::{available, portable_forced};

    /// The test override of the run-time selection, in builds that make
    /// it.
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        all(target_arch = "aarch64", target_feature = "aes")
    )))]
    mod runtime {
        extern crate alloc;
        extern crate std;
        use super::Clmul;
        use core::cell::Cell;

        std::thread_local! {
            static PORTABLE: Cell<bool> = const { Cell::new(false) };
        }

        pub(crate) fn available() -> Option<Clmul> {
            Clmul::detect()
        }

        /// Whether [`portable`] is running on this thread.
        pub(crate) fn portable_forced() -> bool {
            PORTABLE.get()
        }

        /// Runs `f` with [`Clmul::detect`] answering `None` on this thread,
        /// so that the product takes the portable base case on a CPU that
        /// has the instruction. It can only take the instruction away, never
        /// claim it.
        pub(crate) fn portable<T>(f: impl FnOnce() -> T) -> T {
            /// Restores the previous setting, even if `f` panics.
            struct Restore(bool);
            impl Drop for Restore {
                fn drop(&mut self) {
                    PORTABLE.set(self.0);
                }
            }
            let _restore = Restore(PORTABLE.replace(true));
            f()
        }

        /// The detection agrees with the standard library's, and the
        /// override hides the instruction.
        #[test]
        fn detection_matches_std() {
            #[cfg(target_arch = "x86_64")]
            let has = std::arch::is_x86_feature_detected!("pclmulqdq");
            #[cfg(target_arch = "aarch64")]
            let has = std::arch::is_aarch64_feature_detected!("aes");
            assert_eq!(available().is_some(), has);
            // Cached: the same answer again.
            assert_eq!(available().is_some(), has);
            assert!(portable(|| available().is_none() && portable_forced()));
            assert!(!portable_forced());
            // Nested, and after a panic, the previous setting comes back.
            assert!(portable(|| {
                portable(|| ());
                portable_forced()
            }));
            assert!(std::panic::catch_unwind(|| portable(|| panic!("in portable"))).is_err());
            assert!(!portable_forced());
        }

        /// The override keeps the products off the kernel, `mul_vartime`
        /// takes the table base case instead, and the tests name it.
        #[test]
        fn portable_skips_the_kernel() {
            use crate::table::tests::TABLE_CALLS;
            assert!(portable(|| {
                let before = TABLE_CALLS.get();
                !super::calls(crate::Ring::mul).0
                    && !super::calls(crate::Ring::mul_vartime).0
                    && TABLE_CALLS.get() > before
                    && super::super::selected_base_case() == "dispatch-portable"
            }));
        }

        /// The scratch covers both base cases, and is `None` where either
        /// size overflows.
        #[test]
        fn scratch_covers_both_base_cases() {
            use crate::{karatsuba, toom};
            let large = [
                usize::MAX >> 6,
                usize::MAX >> 2,
                usize::MAX >> 1,
                usize::MAX,
            ];
            for n in (0..2000).chain(large) {
                let x = karatsuba::pieces_scratch_words::<Clmul>(n);
                let y = toom::pieces_scratch_words(n);
                let want = match (x, y) {
                    (Some(x), Some(y)) => Some(x.max(y)),
                    _ => None,
                };
                assert_eq!(super::super::pieces_scratch_words(n), want, "n = {n}");
            }
            // Both orders occur: the base cases need the same at 8 words,
            // and the portable one more at the HQC and BIKE lengths.
            let both = |n| {
                (
                    karatsuba::pieces_scratch_words::<Clmul>(n).unwrap(),
                    toom::pieces_scratch_words(n).unwrap(),
                )
            };
            assert_eq!(both(8).0, both(8).1);
            assert!(both(277).0 < both(277).1);
        }

        /// `Ring::mul`, `mul_acc`, `mul_vartime`, `mul_acc_vartime` and
        /// `invert` give the same results over both base cases, the table
        /// base case included.
        #[test]
        fn base_cases_agree_through_the_ring() {
            use crate::Ring;
            use alloc::{vec, vec::Vec};
            // Plain xorshift64, not the shared generator: these fixed
            // inputs are kept so that the inversions cover both outcomes,
            // `a` invertible at 12323 and not at 83 and 17669.
            let mut state = 0x4528_21e6_38d0_1377u64;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            for r in [1, 63, 64, 65, 83, 127, 1000, 1281, 1795, 4096, 12323, 17669] {
                let ring = Ring::new(r).unwrap();
                let w = ring.words();
                let a: Vec<u64> = (0..w).map(|_| next()).collect();
                let b: Vec<u64> = (0..w).map(|_| next()).collect();
                let c: Vec<u64> = (0..w).map(|_| next()).collect();
                let mut scratch = vec![0; ring.invert_scratch_words()];
                let mut run = || {
                    let mut product = vec![0; w];
                    ring.mul(&mut product, &a, &b, &mut scratch).unwrap();
                    let mut sum = c.clone();
                    ring.mul_acc(&mut sum, &a, &b, &mut scratch).unwrap();
                    let mut vartime = vec![0; w];
                    ring.mul_vartime(&mut vartime, &a, &b, &mut scratch)
                        .unwrap();
                    let mut vartime_sum = c.clone();
                    ring.mul_acc_vartime(&mut vartime_sum, &a, &b, &mut scratch)
                        .unwrap();
                    assert_eq!((&vartime, &vartime_sum), (&product, &sum), "r = {r}");
                    let mut inverse = vec![0; w];
                    let invertible = ring.invert(&mut inverse, &a, &mut scratch);
                    (product, sum, inverse, invertible)
                };
                let selected = run();
                let portable = portable(&mut run);
                assert_eq!(selected, portable, "r = {r}");
            }
        }
    }

    /// `a * b` bit by bit with ordinary branches, for testing only.
    #[allow(
        clippy::integer_division_remainder_used,
        reason = "bit indices in a test oracle are public"
    )]
    fn reference(a: &[u64], b: &[u64]) -> Vec<u64> {
        let mut out = vec![0u64; a.len() + b.len()];
        for i in 0..64 * a.len() {
            if (a[i / 64] >> (i % 64)) & 1 == 1 {
                let (word, shift) = (i / 64, i % 64);
                for (j, &w) in b.iter().enumerate() {
                    out[word + j] ^= w << shift;
                    if shift != 0 {
                        out[word + j + 1] ^= w >> (64 - shift);
                    }
                }
            }
        }
        out
    }

    /// Random operands, operands with every bit set, and operands with only
    /// the top or bottom bit of each word set, of `n` words each.
    fn cases(n: usize, state: &mut u64) -> Vec<(Vec<u64>, Vec<u64>)> {
        let random = |state: &mut u64| (0..n).map(|_| next(state)).collect::<Vec<u64>>();
        vec![
            (random(state), random(state)),
            (random(state), random(state)),
            (vec![u64::MAX; n], vec![u64::MAX; n]),
            (vec![1 << 63; n], vec![1 << 63; n]),
            (vec![1; n], random(state)),
            (random(state), vec![0; n]),
        ]
    }

    #[test]
    fn base_case_matches_reference_and_portable() {
        let Some(clmul) = available() else { return };
        let mut state = 0x243f_6a88_85a3_08d3;
        for n in 1..=BASE_WORDS {
            for (a, b) in cases(n, &mut state) {
                let want = reference(&a, &b);
                // Dirty output: every word must be written.
                let mut got = vec![0x5555_5555_5555_5555; 2 * n];
                clmul.mul(&mut got, &a, &b, u64::MAX);
                assert_eq!(got, want, "n = {n}, a = {a:x?}, b = {b:x?}");
                if n <= karatsuba::BASE_WORDS {
                    let mut portable = vec![0; 2 * n];
                    karatsuba::schoolbook(&mut portable, &a, &b, u64::MAX);
                    assert_eq!(got, portable, "n = {n}, a = {a:x?}, b = {b:x?}");
                }
                // A partial mask on the last word acts as if it were
                // applied to both operands first.
                for last in [0, 1, u64::MAX >> 1, (1 << 37) - 1] {
                    let masked = |x: &[u64]| {
                        let mut x = x.to_vec();
                        x[n - 1] &= last;
                        x
                    };
                    clmul.mul(&mut got, &a, &b, last);
                    let want = reference(&masked(&a), &masked(&b));
                    assert_eq!(got, want, "n = {n}, last = {last:#x}");
                }
            }
        }
    }

    #[test]
    fn karatsuba_over_base_case_matches_reference() {
        let Some(clmul) = available() else { return };
        karatsuba_tests::check_mul(clmul);
        karatsuba_tests::check_pieces(clmul);
        karatsuba_tests::check_scratch_sizes::<Clmul>();
        let mut state = 0x1319_8a2e_0370_7344;
        let b = BASE_WORDS;
        // Every length up to 64 words, and around one, two and four times
        // the base case length.
        let mut sizes: Vec<usize> = (1..=64).collect();
        sizes.extend([2 * b - 1, 2 * b, 2 * b + 1, 4 * b - 1, 4 * b, 4 * b + 1]);
        sizes.extend([8 * b - 1, 8 * b + 1]);
        for &n in &sizes {
            for (x, y) in cases(n, &mut state) {
                let mut got = vec![u64::MAX; 2 * n];
                let words = karatsuba::scratch_words::<Clmul>(n).unwrap();
                let mut scratch = vec![0x5555_5555_5555_5555; words];
                karatsuba::mul(&mut got, &x, &y, u64::MAX, &mut scratch, clmul);
                assert_eq!(got, reference(&x, &y), "n = {n}");
            }
        }
    }

    /// The kernel refuses operands longer than its base case rather than
    /// computing a wrong product; `karatsuba::mul` never passes them.
    #[test]
    fn refuses_long_operands() {
        let Some(clmul) = available() else { return };
        let x = [1u64; BASE_WORDS + 1];
        let mut out = [0u64; 2 * (BASE_WORDS + 1)];
        let result = std::panic::catch_unwind(move || clmul.mul(&mut out, &x, &x, u64::MAX));
        // The message is a constant, so the payload is a `&str`.
        let message = *result.unwrap_err().downcast_ref::<&str>().unwrap();
        assert!(message.ends_with("clmul::mul: operands of 0 or more than BASE_WORDS words"));
    }

    /// The kernel also refuses empty operands; the ring's products never
    /// pass them, since every ring has at least one word.
    #[test]
    fn refuses_empty_operands() {
        let Some(clmul) = available() else { return };
        let mut out = [0u64; 0];
        let result = std::panic::catch_unwind(move || clmul.mul(&mut out, &[], &[], u64::MAX));
        let message = *result.unwrap_err().downcast_ref::<&str>().unwrap();
        assert!(message.ends_with("clmul::mul: operands of 0 or more than BASE_WORDS words"));
    }
}
