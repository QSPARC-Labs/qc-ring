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

use crate::karatsuba;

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
/// Each Toom-3 level with part length `k = ceil(n / 3)` uses `8 k + 6`
/// words (two `(k + 1)`-word evaluations, two `(2k + 2)`-word products and
/// one `2k`-word product) and recurses on `k + 1`, the longest evaluation.
/// The products at 0 and infinity, on `k` and `n - 2k <= k` words, run
/// before anything is kept in scratch, so they reuse the whole scratch;
/// they fit because the Karatsuba scratch of `k` words is below `8 k` and
/// scratch grows with length within each method.
pub(crate) const fn scratch_words(n: usize) -> Option<usize> {
    let mut n = n;
    let mut total: usize = 0;
    while n >= TOOM_WORDS {
        let k = third(n);
        let Some(level) = k.checked_mul(8) else {
            return None;
        };
        let Some(level) = level.checked_add(6) else {
            return None;
        };
        let Some(sum) = total.checked_add(level) else {
            return None;
        };
        total = sum;
        // k <= usize::MAX / 3 + 1, so k + 1 cannot overflow.
        n = k + 1;
    }
    let Some(base) = karatsuba::scratch_words(n) else {
        return None;
    };
    total.checked_add(base)
}

/// Writes the full product `a * b` into `out`, overwriting it.
///
/// Contract as for [`karatsuba::mul`]: `a.len() == b.len() == n`,
/// `out.len() == 2 * n`, and `scratch.len() >= scratch_words(n)`. Scratch
/// contents on return are unspecified and may hold values derived from the
/// operands.
pub(crate) fn mul(out: &mut [u64], a: &[u64], b: &[u64], scratch: &mut [u64]) {
    let n = a.len();
    debug_assert_eq!(b.len(), n);
    debug_assert_eq!(out.len(), 2 * n);

    if n < TOOM_WORDS {
        karatsuba::mul(out, a, b, scratch);
        return;
    }

    // Split a = a0 + a1 y + a2 y^2 with y = x^(64 k), a0 and a1 of k words
    // and a2 of n - 2k words, between 1 and k. The product is
    // w0 + w1 y + w2 y^2 + w3 y^3 + w4 y^4 with w0 = a0 b0, w4 = a2 b2 and
    // w1, w2, w3 of at most 2k words each.
    let k = third(n);
    debug_assert!(n - 2 * k >= 1 && n - 2 * k <= k);
    let (a0, a12) = a.split_at(k);
    let (a1, a2) = a12.split_at(k);
    let (b0, b12) = b.split_at(k);
    let (b1, b2) = b12.split_at(k);

    // W(0) = w0 and W(infinity) = w4 go straight to their places in `out`.
    {
        let (lo, hi) = out.split_at_mut(4 * k);
        mul(&mut lo[..2 * k], a0, b0, scratch);
        mul(hi, a2, b2, scratch);
    }

    let (px, rest) = scratch.split_at_mut(2 * k + 2);
    let (px1, rest) = rest.split_at_mut(2 * k + 2);
    let (p1, rest) = rest.split_at_mut(2 * k);
    let (ea, rest) = rest.split_at_mut(k + 1);
    let (eb, rest) = rest.split_at_mut(k + 1);

    // W(1), from A(1) = a0 + a1 + a2.
    evaluate_at_one(&mut ea[..k], a0, a1, a2);
    evaluate_at_one(&mut eb[..k], b0, b1, b2);
    mul(p1, &ea[..k], &eb[..k], rest);

    // W(x), from A(x) = a0 + x a1 + x^2 a2, of k + 1 words.
    evaluate_at_x(ea, a0, a1, a2);
    evaluate_at_x(eb, b0, b1, b2);
    mul(px, ea, eb, rest);

    // W(x + 1), from A(x + 1) = a0 + (x + 1) a1 + (x^2 + 1) a2
    // = A(x) + a1 + a2.
    xor_into(ea, a1);
    xor_into(ea, a2);
    xor_into(eb, b1);
    xor_into(eb, b2);
    mul(px1, ea, eb, rest);

    // Interpolation. Over GF(2), (x + 1)^2 = x^2 + 1 and
    // (x + 1)^3 = x^3 + x^2 + x + 1, so
    //   W(x + 1) + W(1) = x w1 + x^2 w2 + (x^3 + x^2 + x) w3 + x^4 w4,
    //   W(x) + W(0)     = x w1 + x^2 w2 + x^3 w3 + x^4 w4,
    // and their sum is (x^2 + x) w3.
    let (w0, w4) = (&out[..2 * k], &out[4 * k..]);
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
    let w1 = &*p1;

    // `out` holds w0 in words [0, 2k) and w4 from 4k on; the middle is
    // still unwritten. Put w2 there, then add w1 at word k and w3 at word
    // 3k. The words of w3 at index n - k and above are zero, and
    // 2n - 3k >= n - k, so adding the first min(2k, 2n - 3k) words covers
    // it and stays inside `out`.
    out[2 * k..4 * k].copy_from_slice(w2);
    xor_into(&mut out[k..3 * k], w1);
    let len = (2 * k).min(2 * n - 3 * k);
    xor_into(&mut out[3 * k..3 * k + len], &w3[..len]);
}

/// Sets `e = p0 + p1 + p2`, the value at 1; `p2` may be shorter.
#[inline(never)]
fn evaluate_at_one(e: &mut [u64], p0: &[u64], p1: &[u64], p2: &[u64]) {
    e.copy_from_slice(p0);
    xor_into(e, p1);
    xor_into(e, p2);
}

/// Sets `e = p0 + x p1 + x^2 p2`, the value at `x`, where `e` has one word
/// more than `p0` and `p1`, and `p2` may be shorter.
#[inline(never)]
fn evaluate_at_x(e: &mut [u64], p0: &[u64], p1: &[u64], p2: &[u64]) {
    let (low, top) = e.split_at_mut(p0.len());
    low.copy_from_slice(p0);
    top.fill(0);
    add_shifted::<1>(e, p1);
    add_shifted::<2>(e, p2);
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

#[cfg(test)]
mod tests {
    extern crate alloc;
    use super::{TOOM_WORDS, divide_by_x2_plus_x, mul, scratch_words, third};
    use crate::karatsuba;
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

    #[test]
    fn toom_matches_reference() {
        let mut state = 0x2545_f491_4f6c_dd1d;
        let t = TOOM_WORDS;
        // Around the threshold, odd sizes and sizes not divisible by 3, two
        // and three Toom levels, and the HQC and BIKE word counts.
        let mut sizes = vec![t - 1, t, t + 1, t + 2, t + 3, 2 * t + 1];
        sizes.extend([3 * t - 4, 3 * t - 3, 3 * t - 2, 3 * t + 1, 9 * t - 5]);
        sizes.extend([193, 277, 386, 561, 641, 901]);
        for &n in &sizes {
            let a: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
            let b: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
            // Dirty output and scratch: mul must not depend on prior contents.
            let mut got = vec![u64::MAX; 2 * n];
            let mut scratch = vec![0x5555_5555_5555_5555u64; scratch_words(n).unwrap()];
            mul(&mut got, &a, &b, &mut scratch);
            assert_eq!(got, reference(&a, &b), "n = {n}");
        }
        // Operands with every bit set, where every carry is taken.
        for n in [t, 3 * t - 2] {
            let ones = vec![u64::MAX; n];
            let mut got = vec![0; 2 * n];
            let mut scratch = vec![u64::MAX; scratch_words(n).unwrap()];
            mul(&mut got, &ones, &ones, &mut scratch);
            assert_eq!(got, reference(&ones, &ones), "all ones, n = {n}");
        }
    }

    #[test]
    fn scratch_words_covers_the_outer_products() {
        // The products at 0 and infinity use the whole scratch of their
        // level, which is exact only if it is at least what k words need.
        for n in TOOM_WORDS..4000 {
            let k = third(n);
            let level = 8 * k + 6 + scratch_words(k + 1).unwrap();
            assert_eq!(scratch_words(n), Some(level), "n = {n}");
            assert!(scratch_words(k).unwrap() <= level, "n = {n}");
        }
        for n in 0..TOOM_WORDS {
            assert_eq!(scratch_words(n), karatsuba::scratch_words(n));
        }
        assert_eq!(scratch_words(usize::MAX), None);
    }
}
