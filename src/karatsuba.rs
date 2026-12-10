//! Full products in GF(2)[x] by recursive Karatsuba over 64-bit words.
//!
//! Every loop bound and split point depends only on operand lengths, which
//! are public, so the sequence of operations is the same for all operand
//! values.

use crate::clmul::clmul;

/// Operand length, in words, at or below which schoolbook multiplication is
/// used. Each word product costs 64 masked shifts, so saving one by a
/// Karatsuba split outweighs the extra additions even at one word: on x86-64
/// (Rust 1.100.1, release), 1 was 26 to 41% faster than 8 at the HQC ring
/// lengths, and faster than every other value from 2 to 16.
const BASE_WORDS: usize = 1;

/// Scratch words [`mul`] needs for `n`-word operands, or `None` on overflow.
///
/// Each Karatsuba level with half length `l = ceil(n / 2)` uses `4 * l` words
/// (two `l`-word sums and one `2l`-word middle product) and recurses on `l`.
/// The two half products run before the sums are formed, so they reuse the
/// whole scratch; only the middle product needs scratch past the `4 * l`
/// words.
pub(crate) const fn scratch_words(n: usize) -> Option<usize> {
    let mut n = n;
    let mut total: usize = 0;
    while n > BASE_WORDS {
        let l = n.div_ceil(2);
        let Some(level) = l.checked_mul(4) else {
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

/// Writes the full product `a * b` into `out`, overwriting it.
///
/// Contract (checked by `Ring::mul`): `a.len() == b.len() == n`,
/// `out.len() == 2 * n`, and `scratch.len() >= scratch_words(n)`. The first
/// two are asserted in debug builds; a short scratch panics on slicing.
/// Scratch contents on return are unspecified and may hold values derived
/// from the operands.
pub(crate) fn mul(out: &mut [u64], a: &[u64], b: &[u64], scratch: &mut [u64]) {
    let n = a.len();
    debug_assert_eq!(b.len(), n);
    debug_assert_eq!(out.len(), 2 * n);

    if n <= BASE_WORDS {
        schoolbook(out, a, b);
        return;
    }

    // Split a = a0 + x^(64 l) a1 with a0 of l words and a1 of m <= l words.
    let l = n.div_ceil(2);
    let m = n - l;
    let (a0, a1) = a.split_at(l);
    let (b0, b1) = b.split_at(l);

    {
        let (lo, hi) = out.split_at_mut(2 * l);
        mul(lo, a0, b0, scratch);
        mul(hi, a1, b1, scratch);
    }

    let (sa, rest) = scratch.split_at_mut(l);
    let (sb, rest) = rest.split_at_mut(l);
    let (t, rest) = rest.split_at_mut(2 * l);
    sa.copy_from_slice(a0);
    sb.copy_from_slice(b0);
    xor_into(&mut sa[..m], a1);
    xor_into(&mut sb[..m], b1);
    mul(t, sa, sb, rest);

    // Over GF(2) subtraction is XOR, so t + a0 b0 + a1 b1 is the middle
    // term a0 b1 + a1 b0. Its words at index l + m and above are zero, and
    // 2n - l is the room left in `out` past offset l, so adding the first
    // min(2l, 2n - l) words at offset l covers it and stays inside `out`.
    xor_into(t, &out[..2 * l]);
    xor_into(&mut t[..2 * m], &out[2 * l..]);
    let len = (2 * l).min(2 * n - l);
    xor_into(&mut out[l..l + len], &t[..len]);
}

/// Writes `a * b` into `out` by the schoolbook method. `a` and `b` have equal
/// length and `out` has length `2 * a.len()`.
fn schoolbook(out: &mut [u64], a: &[u64], b: &[u64]) {
    out.fill(0);
    for (i, &ai) in a.iter().enumerate() {
        for (j, &bj) in b.iter().enumerate() {
            let (lo, hi) = clmul(ai, bj);
            out[i + j] ^= lo;
            out[i + j + 1] ^= hi;
        }
    }
}

/// `dst[k] ^= src[k]` over the shorter of the two lengths.
fn xor_into(dst: &mut [u64], src: &[u64]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d ^= s;
    }
}

#[cfg(test)]
mod tests {
    extern crate alloc;
    use super::{mul, schoolbook, scratch_words};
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

    #[test]
    fn karatsuba_matches_schoolbook() {
        let mut state = 0x9e37_79b9_7f4a_7c15;
        // Base-case boundary, odd splits, and the HQC word counts.
        let sizes = [1, 2, 7, 8, 9, 15, 16, 17, 33, 100, 277, 561, 901];
        for &n in &sizes {
            let a: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
            let b: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
            let mut expected = vec![0u64; 2 * n];
            schoolbook(&mut expected, &a, &b);
            // Dirty output and scratch: mul must not depend on prior contents.
            let mut got = vec![u64::MAX; 2 * n];
            let mut scratch = vec![0x5555_5555_5555_5555u64; scratch_words(n).unwrap()];
            mul(&mut got, &a, &b, &mut scratch);
            assert_eq!(got, expected, "n = {n}");
        }
    }

    #[test]
    fn scratch_words_counts_levels() {
        assert_eq!(scratch_words(1), Some(0));
        assert_eq!(scratch_words(2), Some(4));
        // 5 -> 3 -> 2 -> 1.
        assert_eq!(scratch_words(5), Some(4 * 3 + 4 * 2 + 4));
        assert_eq!(scratch_words(usize::MAX), None);
    }
}
