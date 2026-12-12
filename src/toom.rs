//! Full products in GF(2)\[x\] by Toom-3 over 64-bit words, recursing down to
//! Karatsuba ([`crate::karatsuba`]) below a length threshold.
//!
//! Toom-3 splits each operand into three parts, evaluates at five points,
//! multiplies the five values and interpolates. Over GF(2) the points are
//! 0, 1, x, x + 1 and infinity, as in Bodrato ("Towards Optimal Toom-Cook
//! Multiplication for Univariate and Multivariate Polynomials in
//! Characteristic 2 and 0", WAIFI 2007). Evaluation and interpolation then
//! need only XOR, shifts by constant amounts and two exact divisions by
//! `x^2 + x`, each one linear pass. Every loop bound and split point
//! depends only on operand lengths, which are public, so the sequence of
//! operations is the same for all operand values.
//!
//! The linear passes are kept out of line: inlined, each copy is unrolled,
//! which on Cortex-M3 made the library 6 KB larger and no faster.

use crate::karatsuba::{self, BaseCase, Portable, checked_sum};
use crate::table::PublicTable;

/// Operand length, in 64-bit words, from which Toom-3 is used; shorter
/// operands go to Karatsuba. Rust 1.100.1, release, at the HQC and BIKE
/// ring lengths, trying 12 to 96: 28 retired the fewest instructions at
/// every length under QEMU on RV32I and Cortex-M3 (tied with neighbors at
/// some), and was among the fastest on x86-64. Over Karatsuba alone it
/// saves 13 to 34% of the instructions on the 32-bit targets.
const TOOM_WORDS: usize = 28;
// From 5 words up, the split below has a nonempty top part and the middle
// products fit in `out` (see `mul`), and each level shrinks the length.
const _: () = assert!(TOOM_WORDS >= 5);

/// `ceil(n / 3)` by binary long division, since `/ 3` may compile to a
/// multiply. `n` is public.
const fn third(n: usize) -> usize {
    let mut q = 0;
    let mut r = 0;
    let mut bit = usize::BITS;
    while bit > 0 {
        bit -= 1;
        r = (r << 1) | ((n >> bit) & 1);
        q <<= 1;
        if r >= 3 {
            r -= 3;
            q |= 1;
        }
    }
    if r != 0 { q + 1 } else { q }
}

/// Scratch words [`mul`] needs for `n`-word operands, or `None` on overflow.
///
/// Each Toom-3 level with part length `k = ceil(n / 3)` uses `6 k + 6`
/// words (two `(k + 1)`-word evaluations and the two `(2k + 2)`-word
/// products at `x` and `x + 1`) and recurses on `k + 1`, the longest
/// evaluation. The product at 1 goes in the middle of `out`. The products
/// at 0 and infinity, on `k` and `n - 2k <= k` words, run before anything
/// is kept in scratch, so they reuse the whole scratch; they fit because
/// the scratch needed grows with the length.
pub(crate) const fn scratch_words(n: usize) -> Option<usize> {
    let mut n = n;
    let mut total: usize = 0;
    while n >= TOOM_WORDS {
        // k <= usize::MAX / 3 + 1, so neither k + 1 nor 2 (k + 1) overflows.
        n = third(n) + 1;
        // 6 (k + 1) by additions: a multiply by 6, unlike one by a power of
        // two, can compile to a multiply instruction.
        let two = 2 * n;
        let level = checked_sum(checked_sum(Some(two), two), two);
        let Some(sum) = checked_sum(level, total) else {
            return None;
        };
        total = sum;
    }
    checked_sum(karatsuba::scratch_words::<Portable>(n), total)
}

/// Scratch words [`mul_pieces`] needs for `n`-word operands, or `None` on
/// overflow.
///
/// Below [`TOOM_WORDS`], the `2n`-word product and the scratch of [`mul`].
/// From there, `2k` words more than [`mul`], with `k = ceil(n / 3)`: the top
/// level keeps the product at 1 in scratch, where [`mul`] puts it in `out`,
/// and the products at 0 and infinity in the space of the evaluations.
pub(crate) const fn pieces_scratch_words(n: usize) -> Option<usize> {
    // `part` is below TOOM_WORDS or at most usize::MAX / 3 + 1, so 2 part
    // cannot overflow.
    let part = if n < TOOM_WORDS { n } else { third(n) };
    checked_sum(scratch_words(n), 2 * part)
}

/// Writes the full product `a * b` into `out`, overwriting it.
///
/// Contract as for [`karatsuba::mul`]: `a.len() == b.len() == n`,
/// `out.len() == 2 * n`, `scratch.len() >= scratch_words(n)`, and the last
/// word of each operand is read through `last`. Scratch contents on return
/// are unspecified and may hold values derived from the operands. Operands
/// of at most `B::WORDS` words go to `base`, which must stop the recursion
/// where [`Portable`] does, since [`scratch_words`] is computed for it.
///
/// `a` is split, evaluated and summed apart from `b`, so every operand that
/// reaches `base` on the left is made of words of `a` only, by XOR and
/// shifts by public amounts, and every one on the right of words of `b`.
pub(crate) fn mul<B: BaseCase>(
    out: &mut [u64],
    a: &[u64],
    b: &[u64],
    last: u64,
    scratch: &mut [u64],
    base: B,
) {
    const { assert!(B::WORDS == Portable::WORDS) };
    let n = a.len();
    debug_assert_eq!(b.len(), n);
    debug_assert_eq!(out.len(), 2 * n);

    if n < TOOM_WORDS {
        karatsuba::mul(out, a, b, last, scratch, base);
        return;
    }

    // Split a = a0 + a1 y + a2 y^2 with y = x^(64 k), a0 and a1 of k words
    // and a2 of n - 2k words, between 1 and k. The product is
    // w0 + w1 y + w2 y^2 + w3 y^3 + w4 y^4 with w0 = a0 b0, w4 = a2 b2 and
    // w1, w2, w3 of at most 2k words each.
    let k = third(n);
    debug_assert!(n - 2 * k >= 1 && n - 2 * k <= k);
    let (a0, a2) = (&a[..k], &a[2 * k..]);
    let (b0, b2) = (&b[..k], &b[2 * k..]);

    // W(0) = w0 and W(infinity) = w4 go straight to their places in `out`,
    // and W(1) to the 2k words between them.
    let (w0, rest) = out.split_at_mut(2 * k);
    let (p1, w4) = rest.split_at_mut(2 * k);
    mul(w0, a0, b0, u64::MAX, scratch, base);
    mul(w4, a2, b2, last, scratch, base);

    let (px, rest) = scratch.split_at_mut(2 * k + 2);
    let (px1, rest) = rest.split_at_mut(2 * k + 2);
    let (e, rest) = rest.split_at_mut(2 * k + 2);
    evaluated_products(p1, px, px1, e, a, b, k, last, rest, base);

    // Interpolation. Over GF(2), (x + 1)^2 = x^2 + 1 and
    // (x + 1)^3 = x^3 + x^2 + x + 1, so
    //   W(x + 1) + W(1) = x w1 + x^2 w2 + (x^3 + x^2 + x) w3 + x^4 w4,
    //   W(x) + W(0)     = x w1 + x^2 w2 + x^3 w3 + x^4 w4,
    // and their sum is (x^2 + x) w3.
    xor_into(px1, p1);
    xor_into(px, w0);
    xor_into(px1, px);
    divide_by_x2_plus_x(px1);
    let w3 = &px1[..2 * k];

    // W(1) + w0 + w3 + w4 = w1 + w2, and adding x^3 w3, x^4 w4 and
    // x (w1 + w2) to W(x) + W(0) leaves (x^2 + x) w2.
    xor_into(p1, w0);
    xor_into(p1, w3);
    xor_into(p1, w4);
    add_shifted::<3>(px, w3);
    add_shifted::<4>(px, w4);
    add_shifted::<1>(px, p1);
    divide_by_x2_plus_x(px);
    let w2 = &px[..2 * k];
    xor_into(p1, w2);
    let w1 = p1;

    // `out` holds w0 in words [0, 2k), w1 in [2k, 4k) and w4 from 4k on.
    // Add the low half of w1 at word k, rewrite [2k, 4k) as the high half
    // of w1 plus w2, and add w3 at word 3k. The words of w3 at index n - k
    // and above are zero, and 2n - 3k >= n - k, so the part of w3 that
    // would reach past `out` is zero.
    let (mid_lo, mid_hi) = w1.split_at_mut(k);
    xor_into(&mut w0[k..], mid_lo);
    mid_lo.copy_from_slice(mid_hi);
    xor_into(mid_lo, &w2[..k]);
    mid_hi.copy_from_slice(&w2[k..]);
    xor_into(mid_hi, &w3[..k]);
    xor_into(w4, &w3[k..]);
}

/// Passes the full product `a * b` to `add` in pieces: `add(offset, piece)`
/// must add `x^(64 offset) piece` to the result. The pieces sum to the
/// product, and each lies within its `2n` words.
///
/// Contract as for [`mul`], with `scratch.len() >= pieces_scratch_words(n)`
/// in place of `out`. This is for a caller that reduces the product as it
/// arrives, so that the full product never has to be stored: the top Toom-3
/// level keeps its five products in scratch only until they are added.
pub(crate) fn mul_pieces(
    a: &[u64],
    b: &[u64],
    last: u64,
    scratch: &mut [u64],
    add: impl FnMut(usize, &[u64]),
) {
    pieces(a, b, last, scratch, Portable, add);
}

/// [`mul_pieces`] for a public `b`, over the table base case
/// ([`crate::table`]): memory addresses depend on `b`, and only on the
/// pieces of `b`, never on `a` (see [`mul`]). The table lives on this
/// function's stack and is wiped when it is dropped, on return or on a
/// panic that unwinds.
pub(crate) fn mul_pieces_vartime(
    a: &[u64],
    b: &[u64],
    last: u64,
    scratch: &mut [u64],
    add: impl FnMut(usize, &[u64]),
) {
    // The rows are products of pieces of `a`, which may be secret; the
    // table's `Drop` wipes them.
    let table = PublicTable::new();
    pieces(a, b, last, scratch, &table, add);
}

/// [`mul_pieces`] over `base`. Inlined into both callers, so that each
/// holds the whole top level and the generic adds no stack frame.
#[inline(always)]
fn pieces<B: BaseCase>(
    a: &[u64],
    b: &[u64],
    last: u64,
    scratch: &mut [u64],
    base: B,
    mut add: impl FnMut(usize, &[u64]),
) {
    let n = a.len();
    debug_assert_eq!(b.len(), n);

    if n < TOOM_WORDS {
        let (product, rest) = scratch.split_at_mut(2 * n);
        mul(product, a, b, last, rest, base);
        add(0, product);
        return;
    }

    // The split of `mul`.
    let k = third(n);
    let m = n - 2 * k;
    let (a0, a2) = (&a[..k], &a[2 * k..]);
    let (b0, b2) = (&b[..k], &b[2 * k..]);

    let (p1, rest) = scratch.split_at_mut(2 * k);
    let (px, rest) = rest.split_at_mut(2 * k + 2);
    let (px1, rest) = rest.split_at_mut(2 * k + 2);
    let (e, rest) = rest.split_at_mut(2 * k + 2);
    evaluated_products(p1, px, px1, e, a, b, k, last, rest, base);

    // W(0) and W(infinity), in turn in the space of the evaluations: each is
    // added to the result and taken out of the other three products, which
    // leaves
    //   W(1)     + w0 + w4             = w1 + w2 + w3,
    //   W(x)     + w0 + x^4 w4         = x w1 + x^2 w2 + x^3 w3,
    //   W(x + 1) + w0 + (x^4 + 1) w4   = (x + 1) w1 + (x^2 + 1) w2
    //                                    + (x^3 + x^2 + x + 1) w3.
    let w0 = &mut e[..2 * k];
    mul(w0, a0, b0, u64::MAX, rest, base);
    xor_into(p1, w0);
    xor_into(px, w0);
    xor_into(px1, w0);
    add(0, w0);
    let w4 = &mut e[..2 * m];
    mul(w4, a2, b2, last, rest, base);
    xor_into(p1, w4);
    add_shifted::<4>(px, w4);
    xor_into(px1, w4);
    add_shifted::<4>(px1, w4);
    add(4 * k, w4);

    // The sum of the three is (x^2 + x) w3. The words of w3 at index n - k
    // and above are zero, and only those below 2n - 3k lie within the
    // product.
    xor_into(px1, px);
    xor_into(px1, p1);
    divide_by_x2_plus_x(px1);
    let w3 = &px1[..2 * k];
    add(3 * k, &w3[..(2 * k).min(2 * n - 3 * k)]);

    // With w1 + w2 from the first, x^3 w3 and x (w1 + w2) added to the
    // second leave (x^2 + x) w2.
    xor_into(p1, w3);
    add_shifted::<3>(px, w3);
    add_shifted::<1>(px, p1);
    divide_by_x2_plus_x(px);
    let w2 = &px[..2 * k];
    add(2 * k, w2);
    xor_into(p1, w2);
    add(k, p1);
}

/// Writes W(1) into `p1` (`2k` words), W(x) into `px` and W(x + 1) into
/// `px1` (`2k + 2` words each), the products of the values of `a` and `b`
/// at those points under the split of [`mul`]. The values go in `e`
/// (`2k + 2` words), and `scratch` must hold [`scratch_words`] of `k + 1`.
///
/// Inlined, so that a Toom-3 level takes one stack frame rather than two.
#[inline(always)]
#[allow(
    clippy::too_many_arguments,
    reason = "the buffers of one Toom-3 level, kept apart for the borrow checker"
)]
fn evaluated_products<B: BaseCase>(
    p1: &mut [u64],
    px: &mut [u64],
    px1: &mut [u64],
    e: &mut [u64],
    a: &[u64],
    b: &[u64],
    k: usize,
    last: u64,
    scratch: &mut [u64],
    base: B,
) {
    let (a0, a12) = a.split_at(k);
    let (a1, a2) = a12.split_at(k);
    let (b0, b12) = b.split_at(k);
    let (b1, b2) = b12.split_at(k);
    let (ea, eb) = e.split_at_mut(k + 1);

    // W(1), from A(1) = a0 + a1 + a2.
    evaluate_at_one(&mut ea[..k], a0, a1, a2, last);
    evaluate_at_one(&mut eb[..k], b0, b1, b2, last);
    mul(p1, &ea[..k], &eb[..k], u64::MAX, scratch, base);

    // W(x), from A(x) = a0 + x a1 + x^2 a2, of k + 1 words.
    evaluate_at_x(ea, a0, a1, a2, last);
    evaluate_at_x(eb, b0, b1, b2, last);
    mul(px, ea, eb, u64::MAX, scratch, base);

    // W(x + 1), from A(x + 1) = a0 + (x + 1) a1 + (x^2 + 1) a2
    // = A(x) + a1 + a2.
    xor_into(ea, a1);
    xor_masked(ea, a2, last);
    xor_into(eb, b1);
    xor_masked(eb, b2, last);
    mul(px1, ea, eb, u64::MAX, scratch, base);
}

/// Sets `e = p0 + p1 + p2`, the value at 1; `p2` may be shorter, and its
/// last word is read through `last`.
#[inline(never)]
fn evaluate_at_one(e: &mut [u64], p0: &[u64], p1: &[u64], p2: &[u64], last: u64) {
    e.copy_from_slice(p0);
    xor_into(e, p1);
    xor_masked(e, p2, last);
}

/// Sets `e = p0 + x p1 + x^2 p2`, the value at `x`, where `e` has one word
/// more than `p0` and `p1`, and `p2` may be shorter; the last word of `p2`
/// is read through `last`.
#[inline(never)]
fn evaluate_at_x(e: &mut [u64], p0: &[u64], p1: &[u64], p2: &[u64], last: u64) {
    let (low, top) = e.split_at_mut(p0.len());
    low.copy_from_slice(p0);
    top.fill(0);
    add_shifted::<1>(e, p1);
    add_shifted::<2>(e, p2);
    // Take the masked-off bits of p2 back out.
    let j = p2.len() - 1;
    let off = p2[j] & !last;
    e[j] ^= off << 2;
    e[j + 1] ^= off >> 62;
}

/// Adds `x^S src` to `dst`, which needs at least one word more than `src`.
///
/// `S` is a constant so that on 32-bit targets the 64-bit shifts compile
/// to fixed instruction sequences rather than calls to a shift helper.
#[inline(never)]
fn add_shifted<const S: u32>(dst: &mut [u64], src: &[u64]) {
    const { assert!(S >= 1 && S < 64) };
    debug_assert!(dst.len() > src.len());
    let mut carry = 0;
    for (d, &s) in dst.iter_mut().zip(src) {
        *d ^= (s << S) | carry;
        carry = s >> (64 - S);
    }
    dst[src.len()] ^= carry;
}

/// Divides `p` in place by `x^2 + x`, which must divide it exactly.
///
/// Dividing by `x` is a right shift by one bit, exact because the constant
/// term is zero. Dividing by `x + 1` solves `p = q (x + 1)` from the bottom:
/// `q_i = p_i + q_(i-1)`, so `q` is the prefix XOR of the bits of `p`.
/// Within a word, six shift-and-XOR steps form the prefix XOR; the bit
/// carried in from the word below is XORed into bit 0 first, which adds it
/// to every bit of the word because the prefix XOR is linear. No step
/// depends on the values, and the result is exact over the whole slice:
/// the top words of the quotient come out zero.
#[inline(never)]
fn divide_by_x2_plus_x(p: &mut [u64]) {
    let len = p.len();
    let mut carry = 0;
    for i in 0..len {
        let above = if i + 1 < len { p[i + 1] } else { 0 };
        let mut q = (p[i] >> 1) | (above << 63);
        q ^= carry;
        q ^= q << 1;
        q ^= q << 2;
        q ^= q << 4;
        q ^= q << 8;
        q ^= q << 16;
        q ^= q << 32;
        carry = q >> 63;
        p[i] = q;
    }
}

/// `dst[k] ^= src[k]` over the shorter of the two lengths. The same as in
/// [`crate::karatsuba`], but kept out of line here (see the module docs).
#[inline(never)]
fn xor_into(dst: &mut [u64], src: &[u64]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d ^= s;
    }
}

/// [`xor_into`], with the last word of `src` read through the mask `last`.
fn xor_masked(dst: &mut [u64], src: &[u64], last: u64) {
    xor_into(dst, src);
    let j = src.len() - 1;
    dst[j] ^= src[j] & !last;
}

/// The base case of builds whose product is Toom-3 alone, by the name the
/// tests and CI use (see `selected_base_case` in `clmul`).
#[cfg(test)]
#[allow(
    dead_code,
    reason = "used only where Toom-3 is the top level of the product"
)]
pub(crate) const fn selected_base_case() -> &'static str {
    "portable"
}

#[cfg(test)]
mod tests {
    extern crate alloc;
    use super::{
        TOOM_WORDS, divide_by_x2_plus_x, mul, mul_pieces, pieces_scratch_words, scratch_words,
        third,
    };
    use crate::karatsuba::{self, Portable};
    use alloc::{vec, vec::Vec};

    /// Every test build has the name, including those whose product is not
    /// Toom-3 alone and so do not use it.
    #[test]
    fn names_the_portable_base_case() {
        assert_eq!(super::selected_base_case(), "portable");
    }

    fn next(state: &mut u64) -> u64 {
        // xorshift64*, deterministic test data only.
        let mut x = *state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// `a * b` bit by bit with ordinary branches, for testing only: for
    /// every set bit `i` of `a`, adds `x^i b`.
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

    #[test]
    fn third_rounds_up() {
        for n in 0..1000 {
            assert_eq!(third(n), n.div_ceil(3), "n = {n}");
        }
        assert_eq!(third(usize::MAX), usize::MAX.div_ceil(3));
    }

    #[test]
    fn division_by_x2_plus_x_is_exact() {
        let mut state = 0x0bad_c0de_1234_5678;
        for len in 1..12 {
            // q of degree below 64 len - 2, so q (x^2 + x) fits in len words.
            let mut q: Vec<u64> = (0..len).map(|_| next(&mut state)).collect();
            q[len - 1] &= u64::MAX >> 2;
            let mut p = reference(&q, &[0b110]);
            assert!(p[len..].iter().all(|&w| w == 0));
            p.truncate(len);
            divide_by_x2_plus_x(&mut p);
            assert_eq!(p, q, "len = {len}");
        }
    }

    /// The operands with the last word masked by `last`.
    fn masked(x: &[u64], last: u64) -> Vec<u64> {
        let mut x = x.to_vec();
        let n = x.len();
        x[n - 1] &= last;
        x
    }

    /// Around the threshold, odd sizes and sizes not divisible by 3, two
    /// and three Toom levels, and the HQC and BIKE word counts.
    fn sizes() -> Vec<usize> {
        let t = TOOM_WORDS;
        let mut sizes = vec![1, 5, t - 1, t, t + 1, t + 2, t + 3, 2 * t + 1];
        sizes.extend([3 * t - 4, 3 * t - 3, 3 * t - 2, 3 * t + 1, 9 * t - 5]);
        sizes.extend([193, 277, 386, 561, 641, 901]);
        sizes
    }

    #[test]
    fn toom_matches_reference() {
        let mut state = 0x2545_f491_4f6c_dd1d;
        for n in sizes() {
            let a: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
            let b: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
            for last in [u64::MAX, 0, (1 << 37) - 1] {
                // Dirty output and scratch: mul must not depend on prior
                // contents.
                let mut got = vec![u64::MAX; 2 * n];
                let mut scratch = vec![0x5555_5555_5555_5555u64; scratch_words(n).unwrap()];
                mul(&mut got, &a, &b, last, &mut scratch, Portable);
                let want = reference(&masked(&a, last), &masked(&b, last));
                assert_eq!(got, want, "n = {n}, last = {last:#x}");
            }
        }
        // Operands with every bit set, where every carry is taken.
        let t = TOOM_WORDS;
        for n in [t, 3 * t - 2] {
            let ones = vec![u64::MAX; n];
            let mut got = vec![0; 2 * n];
            let mut scratch = vec![u64::MAX; scratch_words(n).unwrap()];
            mul(&mut got, &ones, &ones, u64::MAX, &mut scratch, Portable);
            assert_eq!(got, reference(&ones, &ones), "all ones, n = {n}");
        }
    }

    #[test]
    fn pieces_sum_to_the_product() {
        let mut state = 0x6a09_e667_f3bc_c908;
        for n in sizes() {
            let a: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
            let b: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
            for last in [u64::MAX, (1 << 37) - 1] {
                let mut got = vec![0u64; 2 * n];
                let mut scratch = vec![u64::MAX; pieces_scratch_words(n).unwrap()];
                mul_pieces(&a, &b, last, &mut scratch, |offset, piece| {
                    assert!(offset + piece.len() <= 2 * n, "piece within the product");
                    for (g, p) in got[offset..].iter_mut().zip(piece) {
                        *g ^= p;
                    }
                });
                let want = reference(&masked(&a, last), &masked(&b, last));
                assert_eq!(got, want, "n = {n}, last = {last:#x}");
            }
        }
    }

    #[test]
    fn scratch_words_covers_the_outer_products() {
        // The products at 0 and infinity use the whole scratch of their
        // level, which is exact only if it is at least what k words need.
        for n in TOOM_WORDS..4000 {
            let k = third(n);
            let level = 6 * k + 6 + scratch_words(k + 1).unwrap();
            assert_eq!(scratch_words(n), Some(level), "n = {n}");
            assert!(scratch_words(k).unwrap() <= level, "n = {n}");
            let pieces = 8 * k + 6 + scratch_words(k + 1).unwrap();
            assert_eq!(pieces_scratch_words(n), Some(pieces), "n = {n}");
        }
        for n in 0..TOOM_WORDS {
            assert_eq!(scratch_words(n), karatsuba::scratch_words::<Portable>(n));
            let pieces = 2 * n + scratch_words(n).unwrap();
            assert_eq!(pieces_scratch_words(n), Some(pieces), "n = {n}");
        }
        // Scratch grows with length, across the threshold too.
        for n in 1..4000 {
            assert!(scratch_words(n - 1) <= scratch_words(n), "n = {n}");
        }
        assert_eq!(scratch_words(usize::MAX), None);
        assert_eq!(pieces_scratch_words(usize::MAX), None);
    }

    /// The scratch sizes computed without overflow, in `u128`.
    #[allow(clippy::as_conversions, reason = "usize constants widened to u128")]
    fn scratch_words_u128(n: u128) -> u128 {
        let (mut n, mut total) = (n, 0);
        while n >= TOOM_WORDS as u128 {
            n = n.div_ceil(3) + 1;
            total += 6 * n;
        }
        total + karatsuba::scratch_words::<Portable>(n as usize).unwrap() as u128
    }

    #[allow(clippy::as_conversions, reason = "a usize constant widened to u128")]
    fn pieces_scratch_words_u128(n: u128) -> u128 {
        let part = if n < TOOM_WORDS as u128 {
            n
        } else {
            n.div_ceil(3)
        };
        scratch_words_u128(n) + 2 * part
    }

    #[test]
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::integer_division_remainder_used,
        reason = "u128 values are compared with usize::MAX before narrowing"
    )]
    fn scratch_sizes_are_none_exactly_on_overflow() {
        let exact = |x: u128| (x <= usize::MAX as u128).then_some(x as usize);
        // Lengths near the top of `usize`, where some sizes overflow and
        // some do not. `usize::MAX / 10 * 3` fits `scratch_words` but
        // overflows the final addition of `pieces_scratch_words`.
        let mut lengths: Vec<usize> = (1..=16).map(|k| usize::MAX / k).collect();
        lengths.extend([
            usize::MAX - 1,
            usize::MAX / 5 * 3,
            usize::MAX / 16 * 7,
            usize::MAX / 10 * 3,
        ]);
        // Small lengths too, where nothing overflows.
        for n in (0..100).chain(lengths.iter().copied()) {
            let wide = n as u128;
            assert_eq!(scratch_words(n), exact(scratch_words_u128(wide)), "n = {n}");
            assert_eq!(
                pieces_scratch_words(n),
                exact(pieces_scratch_words_u128(wide)),
                "n = {n}"
            );
        }
        assert!(lengths.iter().any(|&n| scratch_words(n).is_none()));
        assert!(lengths.iter().any(|&n| scratch_words(n).is_some()));
        assert!(lengths.iter().any(|&n| pieces_scratch_words(n).is_none()));
        assert!(lengths.iter().any(|&n| pieces_scratch_words(n).is_some()));
        let n = usize::MAX / 10 * 3;
        assert!(scratch_words(n).is_some() && pieces_scratch_words(n).is_none());
    }
}
