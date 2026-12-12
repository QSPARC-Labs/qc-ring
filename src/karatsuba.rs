//! Full products in GF(2)[x] by recursive Karatsuba over 64-bit words.
//!
//! Every loop bound and split point depends only on operand lengths, which
//! are public, so the sequence of operations is the same for all operand
//! values.

use core::hint;
use zeroize::Zeroize;

/// Operand length, in 64-bit words, at or below which the schoolbook base
/// case is used. Rust 1.100.1, release, at the HQC and BIKE ring lengths:
///
/// - 64-bit targets: on x86-64, 8 to 16 were within measurement noise of
///   each other and 30 to 60% faster than 1; 8 keeps the stack buffers of
///   the base case under 1 KiB.
/// - 32-bit targets: under QEMU, 3 retired fewer instructions than 2 or 4 on
///   RV32I. On Cortex-M3, 4 retired 2 to 6% fewer than 3 but added about
///   2 KB of code.
#[cfg(target_pointer_width = "64")]
pub(crate) const BASE_WORDS: usize = 8;
#[cfg(not(target_pointer_width = "64"))]
pub(crate) const BASE_WORDS: usize = 3;
const _: () = assert!(BASE_WORDS >= 1 && BASE_WORDS <= 8);

/// The product of operands of at most [`BaseCase::WORDS`] words, where the
/// recursion of [`mul`] stops.
///
/// `a` is always made of words of the left operand of the top-level
/// product, and `b` of the right one: every level of the recursion, here
/// and in `toom`, splits and sums each operand on its own, by XOR and
/// shifts by public amounts. The table base case (`crate::table`), whose
/// memory addresses depend on `b`, relies on this to keep a secret left
/// operand out of them.
pub(crate) trait BaseCase: Copy {
    /// Longest operand, in 64-bit words.
    const WORDS: usize;

    /// Writes `a * b` into `out`. Contract as for [`mul`], with
    /// `n <= Self::WORDS` and no scratch.
    fn mul(self, out: &mut [u64], a: &[u64], b: &[u64], last: u64);
}

/// The portable base case, [`schoolbook`].
///
/// Compiled where `toom` is: in builds that select the carry-less multiply
/// at compile time, only the tests use it.
#[derive(Clone, Copy, Debug)]
#[cfg(any(
    test,
    qc_ring_backend = "portable",
    not(any(
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        all(target_arch = "aarch64", target_feature = "aes")
    ))
))]
pub(crate) struct Portable;

#[cfg(any(
    test,
    qc_ring_backend = "portable",
    not(any(
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        all(target_arch = "aarch64", target_feature = "aes")
    ))
))]
impl BaseCase for Portable {
    const WORDS: usize = BASE_WORDS;

    #[inline(always)]
    fn mul(self, out: &mut [u64], a: &[u64], b: &[u64], last: u64) {
        schoolbook(out, a, b, last);
    }
}

/// Scratch words [`mul`] needs for `n`-word operands, or `None` on overflow.
///
/// Each Karatsuba level with half length `l = ceil(n / 2)` keeps the
/// `2l`-word middle product in scratch and recurses on `l`. The two `l`-word
/// sums go in the low words of `out`, which the half products overwrite only
/// after the middle product is done (Thomé, "Karatsuba multiplication with
/// temporary space of size <= n", 2002).
pub(crate) const fn scratch_words<B: BaseCase>(n: usize) -> Option<usize> {
    let mut n = n;
    let mut total: usize = 0;
    while n > B::WORDS {
        let l = n.div_ceil(2);
        let Some(level) = l.checked_mul(2) else {
            return None;
        };
        let Some(sum) = total.checked_add(level) else {
            return None;
        };
        total = sum;
        n = l;
    }
    Some(total)
}

/// Scratch words [`mul_pieces`] needs for `n`-word operands, or `None` on
/// overflow.
///
/// At or below [`BaseCase::WORDS`], the `2n`-word product. Above it, `4l`
/// words with `l = ceil(n / 2)`, for the middle product and for one half
/// product at a time, and the scratch of [`mul`] on `l` words.
#[allow(
    dead_code,
    reason = "used only over the carry-less multiply, which some builds lack, and by the tests"
)]
pub(crate) const fn pieces_scratch_words<B: BaseCase>(n: usize) -> Option<usize> {
    if n <= B::WORDS {
        return n.checked_mul(2);
    }
    let l = n.div_ceil(2);
    let Some(level) = l.checked_mul(4) else {
        return None;
    };
    checked_sum(scratch_words::<B>(l), level)
}

/// `x + y`, or `None` if `x` is `None` or the sum overflows: a step of a
/// checked sum of scratch sizes.
pub(crate) const fn checked_sum(x: Option<usize>, y: usize) -> Option<usize> {
    match x {
        Some(x) => x.checked_add(y),
        None => None,
    }
}

/// Writes the full product `a * b` into `out`, overwriting it.
///
/// Contract (checked by `Ring::mul`): `a.len() == b.len() == n`,
/// `out.len() == 2 * n`, and `scratch.len() >= scratch_words(n)`. The first
/// two are asserted in debug builds; a short scratch panics on slicing.
/// The last word of `a` and of `b` is read through the mask `last`, which
/// clears the padding bits of a ring element; `u64::MAX` reads it whole.
/// Scratch contents on return are unspecified and may hold values derived
/// from the operands. Operands of at most `B::WORDS` words go to `base`.
pub(crate) fn mul<B: BaseCase>(
    out: &mut [u64],
    a: &[u64],
    b: &[u64],
    last: u64,
    scratch: &mut [u64],
    base: B,
) {
    let n = a.len();
    debug_assert_eq!(b.len(), n);
    debug_assert_eq!(out.len(), 2 * n);

    if n <= B::WORDS {
        base.mul(out, a, b, last);
        return;
    }

    // Split a = a0 + x^(64 l) a1 with a0 of l words and a1 of m <= l words.
    // a1 holds the last word of a.
    let l = n.div_ceil(2);
    let m = n - l;
    let (a0, a1) = a.split_at(l);
    let (b0, b1) = b.split_at(l);

    // The middle product t = (a0 + a1)(b0 + b1), with the sums in `out`.
    let (t, rest) = scratch.split_at_mut(2 * l);
    {
        let (sa, sb) = out[..2 * l].split_at_mut(l);
        add_halves(sa, a0, a1, last);
        add_halves(sb, b0, b1, last);
        mul(t, sa, sb, u64::MAX, rest, base);
    }
    {
        let (lo, hi) = out.split_at_mut(2 * l);
        mul(lo, a0, b0, u64::MAX, rest, base);
        mul(hi, a1, b1, last, rest, base);
    }

    // Over GF(2) subtraction is XOR, so t + a0 b0 + a1 b1 is the middle
    // term a0 b1 + a1 b0. Its words at index l + m and above are zero, and
    // 2n - l is the room left in `out` past offset l, so adding the first
    // min(2l, 2n - l) words at offset l covers it and stays inside `out`.
    xor_into(t, &out[..2 * l]);
    xor_into(&mut t[..2 * m], &out[2 * l..]);
    let len = (2 * l).min(2 * n - l);
    xor_into(&mut out[l..l + len], &t[..len]);
}

/// Passes the full product `a * b` to `add` in pieces: `add(offset, piece)`
/// must add `x^(64 offset) piece` to the result. The pieces sum to the
/// product, and each lies within its `2n` words.
///
/// Contract as for [`mul`], with `scratch.len() >= pieces_scratch_words(n)`
/// in place of `out`. This is the top level of the product over the
/// carry-less multiply, as `toom::mul_pieces` is over the portable base
/// case: it keeps its three products in scratch only until they are added,
/// so the full product never has to be stored.
#[allow(
    dead_code,
    reason = "used only over the carry-less multiply, which some builds lack, and by the tests"
)]
pub(crate) fn mul_pieces<B: BaseCase>(
    a: &[u64],
    b: &[u64],
    last: u64,
    scratch: &mut [u64],
    base: B,
    mut add: impl FnMut(usize, &[u64]),
) {
    let n = a.len();
    debug_assert_eq!(b.len(), n);

    if n <= B::WORDS {
        let (product, rest) = scratch.split_at_mut(2 * n);
        mul(product, a, b, last, rest, base);
        add(0, product);
        return;
    }

    // The split of `mul`.
    let l = n.div_ceil(2);
    let m = n - l;
    let (a0, a1) = a.split_at(l);
    let (b0, b1) = b.split_at(l);

    // The middle product t = (a0 + a1)(b0 + b1), with the sums in the space
    // of the half products.
    let (t, rest) = scratch.split_at_mut(2 * l);
    let (p, rest) = rest.split_at_mut(2 * l);
    {
        let (sa, sb) = p.split_at_mut(l);
        add_halves(sa, a0, a1, last);
        add_halves(sb, b0, b1, last);
        mul(t, sa, sb, u64::MAX, rest, base);
    }

    // The product is p0 + y (t + p0 + p2) + y^2 p2, with y = x^(64 l),
    // p0 = a0 b0 and p2 = a1 b1. Words l to 3l of it collect in `t`, and
    // the words below and above are added as they are known, so each word
    // of the product reaches `add` once. p0 and p2 are formed in turn in
    // `p`.
    mul(p, a0, b0, u64::MAX, rest, base);
    xor_into(t, p);
    xor_into(t, &p[l..]);
    add(0, &p[..l]);
    // p2 has 2m >= l words, since m >= l - 1 and l >= 2.
    let p = &mut p[..2 * m];
    mul(p, a1, b1, last, rest, base);
    xor_into(t, p);
    xor_into(&mut t[l..], p);
    add(3 * l, &p[l..]);
    add(l, t);
}

/// Sets `s = x0 + x1`, where `x1` may be shorter and its last word is read
/// through the mask `last`.
fn add_halves(s: &mut [u64], x0: &[u64], x1: &[u64], last: u64) {
    let m = x1.len();
    s.copy_from_slice(x0);
    xor_into(&mut s[..m], x1);
    // Take the masked-off bits back out.
    s[m - 1] ^= x1[m - 1] & !last;
}

/// Writes `a * b` into `out` for operands of `n <= BASE_WORDS` words,
/// dispatching on the public length `n` so that each size gets fixed-size,
/// unrolled code. The last word of each operand is read through `last`.
///
/// In builds that select the carry-less multiply at compile time, only the
/// tests call it, to check that base case against this one.
#[cfg_attr(
    any(
        all(target_arch = "x86_64", target_feature = "pclmulqdq"),
        all(target_arch = "aarch64", target_feature = "aes")
    ),
    allow(
        dead_code,
        reason = "unused when the build selects the carry-less multiply"
    )
)]
pub(crate) fn schoolbook(out: &mut [u64], a: &[u64], b: &[u64], last: u64) {
    match a.len() {
        1 => schoolbook_n::<1>(out, a, b, last),
        2 => schoolbook_n::<2>(out, a, b, last),
        3 => schoolbook_n::<3>(out, a, b, last),
        4 => schoolbook_n::<4>(out, a, b, last),
        5 => schoolbook_n::<5>(out, a, b, last),
        6 => schoolbook_n::<6>(out, a, b, last),
        7 => schoolbook_n::<7>(out, a, b, last),
        8 => schoolbook_n::<8>(out, a, b, last),
        _ => unreachable!("schoolbook: operands longer than BASE_WORDS"),
    }
}

/// Writes `a * b` into `out` by masked shift-and-add, for operands of
/// exactly `N` words: the base case of 64-bit targets.
///
/// For each word `a_i` and bit `k`, the shifted copy `x^k b` (`N + 1` words,
/// word `j` being `(b_j << k) | (b_{j-1} >> (64 - k))`) is added at word `i`
/// of the product under a mask made from bit `k` of `a_i`. The 64 masks of a
/// word are built first, so each is made once and used for a whole row, and
/// the row loop carries no dependency, so the compiler can unroll and
/// vectorize it.
///
/// Each mask passes through [`hint::black_box`], so the optimizer cannot see that
/// it is all zeros or all ones and turn the masked XOR back into a branch or
/// a conditional select. The masked words are not barriered: once the mask is
/// opaque there is nothing left to specialize on, and a barrier per word
/// would block vectorization. `black_box` is best effort, which is why the
/// compiled code is still checked (see the crate documentation).
#[cfg(target_pointer_width = "64")]
fn schoolbook_n<const N: usize>(out: &mut [u64], a: &[u64], b: &[u64], last: u64) {
    debug_assert!(N <= BASE_WORDS && a.len() == N && b.len() == N && out.len() == 2 * N);
    // bz[j + 1] = b[j], with a zero word below b and at least one above.
    let mut bz = [0u64; BASE_WORDS + 2];
    bz[1..=N].copy_from_slice(b);
    bz[N] &= last;
    let mut acc = [0u64; 2 * BASE_WORDS];
    let mut masks = [0u64; 64];
    for i in 0..N {
        let x = if i == N - 1 { a[i] & last } else { a[i] };
        for (k, m) in masks.iter_mut().enumerate() {
            *m = hint::black_box(0u64.wrapping_sub((x >> k) & 1));
        }
        for (k, &m) in masks.iter().enumerate() {
            // (bz[j] >> 1) >> (63 - k) is bz[j] >> (64 - k) without the
            // undefined shift by 64 when k == 0.
            #[allow(
                clippy::range_plus_one,
                reason = "an inclusive range kept the compiler from unrolling this loop"
            )]
            for j in 0..N + 1 {
                acc[i + j] ^= ((bz[j + 1] << k) | ((bz[j] >> 1) >> (63 - k))) & m;
            }
        }
    }
    out.copy_from_slice(&acc[..2 * N]);
    // The masks and copies are derived from the operands, which may be
    // secret.
    masks.zeroize();
    bz.zeroize();
    acc.zeroize();
}

/// Whether the 32-bit base case multiplies operands of 3 64-bit words by one
/// Karatsuba level over three 3-word combs instead of one 6-word comb.
///
/// The 6-word comb keeps 18 words of accumulator and operand in registers.
/// RV32I has enough, and there the single comb retired fewer instructions
/// under QEMU. The Cortex-M3 has about 12 free, so the 6-word comb spills on
/// every pass while a 3-word comb nearly fits, and there the split retired
/// 2 to 7% fewer instructions per `Ring::mul`.
#[cfg(not(target_pointer_width = "64"))]
const SPLIT_SIX_WORDS: bool = cfg!(target_arch = "arm");

/// Writes `a * b` into `out` for operands of exactly `N` 64-bit words: the
/// base case of 32-bit targets, where every 64-bit shift costs several
/// instructions.
///
/// The operands are split into `2N` words of 32 bits and multiplied by
/// [`comb`], or by [`karatsuba32`] for `N = 3` where [`SPLIT_SIX_WORDS`] is
/// set.
///
/// Kept out of line: inlined into the recursive [`mul`], its buffers took
/// stack in every Karatsuba level, and `Ring::mul` used about twice the
/// stack, for 2 to 3% fewer instructions on Cortex-M3 and within 1% on
/// RV32I.
#[cfg(not(target_pointer_width = "64"))]
#[inline(never)]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "truncation splits a 64-bit word into its two halves"
)]
fn schoolbook_n<const N: usize>(out: &mut [u64], a: &[u64], b: &[u64], last: u64) {
    debug_assert!(N <= BASE_WORDS && a.len() == N && b.len() == N && out.len() == 2 * N);
    let mut a32 = [0u32; 2 * BASE_WORDS];
    let mut b32 = [0u32; 2 * BASE_WORDS];
    let mut acc = [0u32; 4 * BASE_WORDS];
    for i in 0..N {
        let mask = if i == N - 1 { last } else { u64::MAX };
        let (x, y) = (a[i] & mask, b[i] & mask);
        a32[2 * i] = x as u32;
        a32[2 * i + 1] = (x >> 32) as u32;
        b32[2 * i] = y as u32;
        b32[2 * i + 1] = (y >> 32) as u32;
    }
    match N {
        1 => comb::<2>(&mut acc, &a32, &b32),
        2 => comb::<4>(&mut acc, &a32, &b32),
        3 if SPLIT_SIX_WORDS => karatsuba32::<3>(&mut acc, &a32, &b32),
        3 => comb::<6>(&mut acc, &a32, &b32),
        _ => unreachable!("schoolbook_n: operands longer than BASE_WORDS"),
    }
    for i in 0..2 * N {
        out[i] = u64::from(acc[2 * i]) | (u64::from(acc[2 * i + 1]) << 32);
    }
    // The halves and the product are derived from the operands, which may be
    // secret.
    a32.zeroize();
    b32.zeroize();
    acc.zeroize();
}

/// Writes `a * b` into `out[..4 H]` for operands of `2 H` 32-bit words, read
/// from `a[..2 H]` and `b[..2 H]`, by one Karatsuba level over three
/// [`comb`] products of `H` words.
///
/// With `a = a0 + x^(32 H) a1` and `b` likewise, the product is
/// `p0 + x^(32 H) (p0 + p1 + p2) + x^(64 H) p2`, where `p0 = a0 b0`,
/// `p2 = a1 b1` and `p1 = (a0 + a1)(b0 + b1)`.
#[cfg(not(target_pointer_width = "64"))]
#[inline(always)]
fn karatsuba32<const H: usize>(out: &mut [u32], a: &[u32], b: &[u32]) {
    let (a0, a1) = a[..2 * H].split_at(H);
    let (b0, b1) = b[..2 * H].split_at(H);
    let out = &mut out[..4 * H];
    comb::<H>(&mut out[..2 * H], a0, b0);
    comb::<H>(&mut out[2 * H..], a1, b1);
    let mut sa = [0u32; H];
    let mut sb = [0u32; H];
    for i in 0..H {
        sa[i] = a0[i] ^ a1[i];
        sb[i] = b0[i] ^ b1[i];
    }
    let mut mid = [[0u32; H]; 2];
    let mid32 = mid.as_flattened_mut();
    comb::<H>(mid32, &sa, &sb);
    for t in 0..2 * H {
        mid32[t] ^= out[t] ^ out[2 * H + t];
    }
    for t in 0..2 * H {
        out[H + t] ^= mid32[t];
    }
    // The sums and the middle product are derived from the operands, which
    // may be secret.
    sa.zeroize();
    sb.zeroize();
    mid.zeroize();
}

/// Writes `a * b` into `out[..2 M]` for operands of `M` 32-bit words, read
/// from `a[..M]` and `b[..M]`, by the comb method.
///
/// The product is `sum_k x^k sum_i a_{i,k} x^(32 i) b`, where `a_{i,k}` is
/// bit `k` of word `i` of `a`. Horner's rule over `k`, from 31 down to 0,
/// adds `b` at word `i` under a mask made from `a_{i,k}` for every `i`, then
/// shifts the accumulator left by one bit. Unlike shift-and-add, `b` is never
/// shifted: each masked addition is one AND and one XOR per word, and the
/// only shifts are the 31 one-bit shifts of the accumulator. With `M` fixed
/// the loops over words unroll, so the accumulator and `b` stay in registers
/// where the target has enough of them.
///
/// Each mask is made by shifting bit `k` of `a_i` to the sign bit and
/// spreading it with an arithmetic shift, two instructions, and passes
/// through [`hint::black_box`], as in the 64-bit base case.
#[cfg(not(target_pointer_width = "64"))]
#[inline(always)]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "the casts reinterpret the bits for an arithmetic shift"
)]
fn comb<const M: usize>(out: &mut [u32], a: &[u32], b: &[u32]) {
    let (a, b) = (&a[..M], &b[..M]);
    // 2 M words; an array length cannot be written `2 * M`.
    let mut halves = [[0u32; M]; 2];
    let acc = halves.as_flattened_mut();
    for k in (0..32).rev() {
        for i in 0..M {
            let mask = hint::black_box((((a[i] << (31 - k)) as i32) >> 31) as u32);
            for j in 0..M {
                acc[i + j] ^= b[j] & mask;
            }
        }
        if k > 0 {
            // The product has fewer than 64 M bits, so nothing is shifted
            // out of the top word.
            for t in (1..2 * M).rev() {
                acc[t] = (acc[t] << 1) | (acc[t - 1] >> 31);
            }
            acc[0] <<= 1;
        }
    }
    out[..2 * M].copy_from_slice(acc);
    // The partial products are derived from the operands, which may be
    // secret.
    halves.zeroize();
}

/// `dst[k] ^= src[k]` over the shorter of the two lengths.
fn xor_into(dst: &mut [u64], src: &[u64]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d ^= s;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    extern crate alloc;
    use super::{
        BASE_WORDS, BaseCase, Portable, mul, mul_pieces, pieces_scratch_words, schoolbook,
        scratch_words,
    };
    use alloc::{vec, vec::Vec};

    fn next(state: &mut u64) -> u64 {
        // xorshift64*, deterministic test data only.
        let mut x = *state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Product with ordinary branches, for testing only: `b` shifted by
    /// `i` is added for every bit `i` set in `a`. Shifting whole words keeps
    /// it fast enough for the 901-word case in debug builds.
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

    fn edge_words(state: &mut u64) -> Vec<u64> {
        let mut words = vec![0, 1, 1 << 63, u64::MAX, 0x8000_0000_0000_0001];
        words.extend((0..3).map(|_| next(state)));
        words
    }

    #[test]
    fn schoolbook_matches_reference() {
        let mut state = 0x0123_4567_89ab_cdef;
        let edges = edge_words(&mut state);
        for n in 1..=BASE_WORDS {
            // Every edge word in every position, against random words.
            for &e in &edges {
                for pos in 0..n {
                    let mut a: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
                    let mut b: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
                    a[pos] = e;
                    b[n - 1 - pos] = e;
                    let mut got = vec![u64::MAX; 2 * n];
                    schoolbook(&mut got, &a, &b, u64::MAX);
                    assert_eq!(got, reference(&a, &b), "n = {n}");
                }
            }
            let ones = vec![u64::MAX; n];
            let mut got = vec![0; 2 * n];
            schoolbook(&mut got, &ones, &ones, u64::MAX);
            assert_eq!(got, reference(&ones, &ones), "all ones, n = {n}");
        }
    }

    #[test]
    fn one_word_products_match_reference() {
        let words = [
            0,
            1,
            2,
            3,
            1 << 63,
            u64::MAX,
            0x8000_0000_0000_0001,
            0xdead_beef_cafe_f00d,
        ];
        for &a in &words {
            for &b in &words {
                let mut got = [u64::MAX; 2];
                schoolbook(&mut got, &[a], &[b], u64::MAX);
                assert_eq!(got.to_vec(), reference(&[a], &[b]), "a={a:#x} b={b:#x}");
            }
        }
    }

    /// Both ways the 32-bit base case can multiply 3-word operands, one
    /// 6-word comb or one Karatsuba level over 3-word combs, whichever
    /// `SPLIT_SIX_WORDS` selects on this target.
    #[cfg(not(target_pointer_width = "64"))]
    #[test]
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "truncation splits a 64-bit word into its two halves"
    )]
    fn six_word_comb_and_split_match_reference() {
        use super::{comb, karatsuba32};
        fn halves(x: &[u64]) -> Vec<u32> {
            x.iter()
                .flat_map(|&w| [w as u32, (w >> 32) as u32])
                .collect()
        }
        let mut state = 0x6a09_e667_f3bc_c908;
        let edges = edge_words(&mut state);
        let mut cases = vec![(vec![u64::MAX; 3], vec![u64::MAX; 3])];
        for &e in &edges {
            for pos in 0..3 {
                let mut a: Vec<u64> = (0..3).map(|_| next(&mut state)).collect();
                let mut b: Vec<u64> = (0..3).map(|_| next(&mut state)).collect();
                a[pos] = e;
                b[2 - pos] = e;
                cases.push((a, b));
            }
        }
        for (a, b) in &cases {
            let want = halves(&reference(a, b));
            let (a32, b32) = (halves(a), halves(b));
            let mut got = [u32::MAX; 12];
            comb::<6>(&mut got, &a32, &b32);
            assert_eq!(got.to_vec(), want, "comb, a = {a:x?}, b = {b:x?}");
            let mut got = [u32::MAX; 12];
            karatsuba32::<3>(&mut got, &a32, &b32);
            assert_eq!(got.to_vec(), want, "split, a = {a:x?}, b = {b:x?}");
        }
    }

    #[test]
    fn top_bits_carry_into_high_word() {
        let mut got = [0u64; 2];
        // x^63 * x^63 = x^126, which is bit 62 of the high word.
        schoolbook(&mut got, &[1 << 63], &[1 << 63], u64::MAX);
        assert_eq!(got, [0, 1 << 62]);
        // (x + 1)^2 = x^2 + 1 over GF(2).
        schoolbook(&mut got, &[3], &[3], u64::MAX);
        assert_eq!(got, [5, 0]);
    }

    /// The base case boundaries, odd splits, and the HQC word counts.
    fn sizes() -> Vec<usize> {
        let mut sizes = vec![1, 2, 7, 8, 9, 15, 16, 17, 19, 20, 21, 33];
        sizes.extend([39, 40, 41, 100, 193, 277, 561, 901]);
        sizes
    }

    /// [`mul`] over `base` matches the reference, for every last-word mask.
    pub(crate) fn check_mul<B: BaseCase>(base: B) {
        let mut state = 0x9e37_79b9_7f4a_7c15;
        for n in sizes() {
            let a: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
            let b: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
            // Dirty output and scratch: mul must not depend on prior contents.
            let mut got = vec![u64::MAX; 2 * n];
            let mut scratch = vec![0x5555_5555_5555_5555u64; scratch_words::<B>(n).unwrap()];
            mul(&mut got, &a, &b, u64::MAX, &mut scratch, base);
            assert_eq!(got, reference(&a, &b), "n = {n}");
            // A partial mask on the last word acts as if it were applied
            // to both operands first.
            for last in [0, 1, u64::MAX >> 1, (1 << 37) - 1] {
                let masked = |x: &[u64]| {
                    let mut x = x.to_vec();
                    x[n - 1] &= last;
                    x
                };
                mul(&mut got, &a, &b, last, &mut scratch, base);
                let want = reference(&masked(&a), &masked(&b));
                assert_eq!(got, want, "n = {n}, last = {last:#x}");
            }
        }
    }

    /// The pieces of [`mul_pieces`] over `base` lie within the product and
    /// sum to it.
    pub(crate) fn check_pieces<B: BaseCase>(base: B) {
        let mut state = 0x3c6e_f372_fe94_f82b;
        for n in sizes() {
            let a: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
            let b: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
            for last in [u64::MAX, 0, (1 << 37) - 1] {
                let mut got = vec![0u64; 2 * n];
                let mut scratch = vec![u64::MAX; pieces_scratch_words::<B>(n).unwrap()];
                mul_pieces(&a, &b, last, &mut scratch, base, |offset, piece| {
                    assert!(offset + piece.len() <= 2 * n, "piece within the product");
                    for (g, p) in got[offset..].iter_mut().zip(piece) {
                        *g ^= p;
                    }
                });
                let masked = |x: &[u64]| {
                    let mut x = x.to_vec();
                    x[n - 1] &= last;
                    x
                };
                let want = reference(&masked(&a), &masked(&b));
                assert_eq!(got, want, "n = {n}, last = {last:#x}");
            }
        }
    }

    #[test]
    fn karatsuba_matches_reference() {
        check_mul(Portable);
    }

    #[test]
    fn pieces_sum_to_the_product() {
        check_pieces(Portable);
    }

    /// The scratch sizes over `B`: each level's share, growth with the
    /// length, and `None` exactly where the size overflows `usize`.
    pub(crate) fn check_scratch_sizes<B: BaseCase>() {
        let leaf = B::WORDS;
        assert_eq!(scratch_words::<B>(leaf), Some(0));
        for n in 0..=leaf {
            assert_eq!(pieces_scratch_words::<B>(n), Some(2 * n), "n = {n}");
        }
        for n in leaf + 1..4000 {
            let l = n.div_ceil(2);
            let want = 4 * l + scratch_words::<B>(l).unwrap();
            assert_eq!(pieces_scratch_words::<B>(n), Some(want), "n = {n}");
        }
        // Scratch grows with length, so the half products on m <= l words
        // fit in the scratch of l words.
        for n in 1..4000 {
            assert!(
                scratch_words::<B>(n - 1) <= scratch_words::<B>(n),
                "n = {n}"
            );
        }
        assert_eq!(scratch_words::<B>(usize::MAX), None);
        assert_eq!(pieces_scratch_words::<B>(usize::MAX), None);
        none_exactly_on_overflow::<B>();
    }

    #[test]
    fn scratch_sizes() {
        check_scratch_sizes::<Portable>();
    }

    /// Each level above the base case keeps twice its half length.
    #[test]
    fn scratch_words_counts_levels() {
        // The half lengths of 33 words above the portable base case.
        #[cfg(target_pointer_width = "64")]
        let halves = [17, 9, 5];
        #[cfg(not(target_pointer_width = "64"))]
        let halves = [17, 9, 5, 3];
        let want = 2 * halves.iter().sum::<usize>();
        assert_eq!(scratch_words::<Portable>(33), Some(want));
    }

    /// The scratch sizes computed without overflow, in `u128`.
    #[allow(clippy::as_conversions, reason = "a usize constant widened to u128")]
    fn scratch_words_u128<B: BaseCase>(n: u128) -> u128 {
        let leaf = B::WORDS as u128;
        let (mut n, mut total) = (n, 0);
        while n > leaf {
            n = n.div_ceil(2);
            total += 2 * n;
        }
        total
    }

    #[allow(clippy::as_conversions, reason = "a usize constant widened to u128")]
    fn pieces_scratch_words_u128<B: BaseCase>(n: u128) -> u128 {
        if n <= B::WORDS as u128 {
            return 2 * n;
        }
        let l = n.div_ceil(2);
        4 * l + scratch_words_u128::<B>(l)
    }

    /// Lengths near the top of `usize`, where some scratch sizes overflow
    /// and some do not. The base-case branch of `pieces_scratch_words`
    /// (at most `B::WORDS` words) cannot overflow and is covered by the
    /// small lengths.
    #[allow(
        clippy::integer_division_remainder_used,
        reason = "test lengths are public"
    )]
    fn large_lengths() -> Vec<usize> {
        let mut lengths = Vec::new();
        for shift in [0, 1, 2, 3] {
            let top = usize::MAX >> shift;
            lengths.extend([top, top - 1, top - 2, top / 2 + 1, top / 3, top / 4 * 3]);
        }
        lengths.extend((1..=12).map(|k| usize::MAX / k));
        lengths
    }

    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "usize fits in u128, and the u128 is compared with usize::MAX first"
    )]
    fn none_exactly_on_overflow<B: BaseCase>() {
        let exact = |x: u128| (x <= usize::MAX as u128).then_some(x as usize);
        // Small lengths too, where nothing overflows.
        for n in (0..100).chain(large_lengths()) {
            let wide = n as u128;
            assert_eq!(
                scratch_words::<B>(n),
                exact(scratch_words_u128::<B>(wide)),
                "n = {n}"
            );
            assert_eq!(
                pieces_scratch_words::<B>(n),
                exact(pieces_scratch_words_u128::<B>(wide)),
                "n = {n}"
            );
        }
        // Each function returns `None` for some of these lengths and a size
        // for others, so the comparison above checks both outcomes.
        let lengths = large_lengths();
        assert!(lengths.iter().any(|&n| scratch_words::<B>(n).is_none()));
        assert!(lengths.iter().any(|&n| scratch_words::<B>(n).is_some()));
        assert!(
            lengths
                .iter()
                .any(|&n| pieces_scratch_words::<B>(n).is_none())
        );
        assert!(
            lengths
                .iter()
                .any(|&n| pieces_scratch_words::<B>(n).is_some())
        );
    }

    /// `schoolbook` refuses operands longer than the 8 words it dispatches
    /// on, rather than computing a wrong product; `mul` never passes them.
    #[test]
    #[should_panic(expected = "schoolbook: operands longer than BASE_WORDS")]
    fn schoolbook_refuses_long_operands() {
        let x = [1u64; 9];
        let mut out = [0u64; 18];
        schoolbook(&mut out, &x, &x, u64::MAX);
    }
}
