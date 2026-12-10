//! Carry-less multiplication of two 64-bit words.

use core::hint::black_box;

/// Returns the carry-less product of `a` and `b` as `(low, high)` words.
///
/// Branch-free by construction: a fixed 64 iterations, each bit of `b`
/// becomes an all-zeros or all-ones mask, and there are no table lookups,
/// multiplications or branches on either operand. That alone does not make
/// it constant time: the compiled code must be checked on each target, and a
/// CPU may still time some operand values differently (see the crate
/// documentation).
///
/// Each mask passes through [`core::hint::black_box`], so the optimizer
/// cannot see that it is all zeros or all ones and turn the masked XOR back
/// into a branch or a conditional select. `black_box` is documented as best
/// effort, which is why the compiled code is still checked.
#[inline]
pub(crate) fn clmul(a: u64, b: u64) -> (u64, u64) {
    let a = u128::from(a);
    let mut acc: u128 = 0;
    for i in 0..64 {
        let mask = black_box(0u64.wrapping_sub((b >> i) & 1));
        let mask = u128::from(mask) | (u128::from(mask) << 64);
        acc ^= (a << i) & mask;
    }
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "truncation splits the 128-bit product into its two words"
    )]
    (acc as u64, (acc >> 64) as u64)
}

#[cfg(test)]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "the reference splits a 128-bit product the same way"
)]
mod tests {
    use super::clmul;

    /// Bit-by-bit reference with ordinary branches, for testing only.
    fn reference(a: u64, b: u64) -> (u64, u64) {
        let mut acc: u128 = 0;
        for i in 0..64 {
            if (b >> i) & 1 == 1 {
                acc ^= u128::from(a) << i;
            }
        }
        (acc as u64, (acc >> 64) as u64)
    }

    #[test]
    fn matches_reference_on_edge_words() {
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
                assert_eq!(clmul(a, b), reference(a, b), "a={a:#x} b={b:#x}");
            }
        }
    }

    #[test]
    fn top_bits_carry_into_high_word() {
        // x^63 * x^63 = x^126, which is bit 62 of the high word.
        assert_eq!(clmul(1 << 63, 1 << 63), (0, 1 << 62));
        // (x + 1)^2 = x^2 + 1 over GF(2).
        assert_eq!(clmul(3, 3), (5, 0));
    }
}
