//! Squaring, powers `a^(2^k)` and the inversion exponent chain.
//!
//! In characteristic 2, `(sum a_i x^i)^(2^k) = sum a_i x^(i 2^k)`: raising
//! to a power of two only moves coefficients. Indices, shifts and loop
//! bounds here depend on `r` and `k`, which are public, never on
//! coefficient values.

/// Spreads the 32 bits of `x` to the even bit positions of a 64-bit word:
/// bit `i` moves to bit `2i`. This is the square of `x` in GF(2)[x].
pub(crate) fn spread(x: u32) -> u64 {
    let mut x = u64::from(x);
    x = (x | (x << 16)) & 0x0000_ffff_0000_ffff;
    x = (x | (x << 8)) & 0x00ff_00ff_00ff_00ff;
    x = (x | (x << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
    x = (x | (x << 2)) & 0x3333_3333_3333_3333;
    (x | (x << 1)) & 0x5555_5555_5555_5555
}

/// `x + y mod r` for `x, y < r`, without overflow for any `r`.
const fn add_mod(x: usize, y: usize, r: usize) -> usize {
    if x >= r - y { x - (r - y) } else { x + y }
}

/// `x * y mod r` for `x, y < r`, by doubling and adding, so that no
/// multiply instruction is emitted. All values are public.
const fn mul_mod(x: usize, y: usize, r: usize) -> usize {
    let mut acc = 0;
    let mut i = usize::BITS;
    while i > 0 {
        i -= 1;
        acc = add_mod(acc, acc, r);
        if (y >> i) & 1 == 1 {
            acc = add_mod(acc, x, r);
        }
    }
    acc
}

/// `2^k mod r` for `r >= 1`.
pub(crate) const fn pow2_mod(k: usize, r: usize) -> usize {
    if r == 1 {
        return 0;
    }
    let mut result = 1;
    // r >= 2 here.
    let mut base = if r == 2 { 0 } else { 2 };
    let mut k = k;
    while k > 0 {
        if k & 1 == 1 {
            result = mul_mod(result, base, r);
        }
        base = mul_mod(base, base, r);
        k >>= 1;
    }
    result
}

/// Position of the top set bit of `n >= 1`. A cursor bit is shifted up one
/// place at a time while it does not exceed `n`, and the loop stops when it
/// is shifted out, so no shift amount reaches `usize::BITS`. Not
/// `leading_zeros`, which some targets (RV32IMC) implement with a multiply.
/// `n` is public.
pub(crate) const fn top_bit(n: usize) -> u32 {
    let mut top = 0;
    let mut cursor: usize = 2;
    while cursor != 0 && cursor <= n {
        top += 1;
        cursor <<= 1;
    }
    top
}

/// Whether `r` is a prime at least 3 for which 2 generates the
/// multiplicative group mod `r`.
///
/// Then `x^r - 1 = (x + 1) Phi_r(x)` with `Phi_r` irreducible of degree
/// `r - 1`, the ring is `GF(2) x GF(2^(r - 1))`, its unit group has order
/// `2^(r - 1) - 1`, and every unit `a` has `a^-1 = a^(2^(r - 1) - 2)`. BIKE
/// chooses its ring lengths this way.
///
/// Only the order of 2 is computed: it divides `phi(r)`, which is below
/// `r - 1` unless `r` is prime, so order `r - 1` already implies a prime.
/// Doubling mod `r` needs no division instruction.
pub(crate) fn has_fermat_inverse(r: usize) -> bool {
    if r < 3 || r & 1 == 0 {
        return false;
    }
    // The order of 2 mod r is r - 1 if no smaller power of 2 is 1.
    let mut x = 2;
    for _ in 1..r - 1 {
        if x == 1 {
            return false;
        }
        x = add_mod(x, x, r);
    }
    x == 1
}

#[cfg(test)]
mod tests {
    use super::{has_fermat_inverse, mul_mod, pow2_mod, spread, top_bit};

    #[test]
    fn spread_squares_a_word() {
        assert_eq!(spread(0), 0);
        assert_eq!(spread(1), 1);
        assert_eq!(spread(0b11), 0b101);
        assert_eq!(spread(u32::MAX), 0x5555_5555_5555_5555);
        assert_eq!(spread(1 << 31), 1 << 62);
    }

    #[test]
    fn modular_arithmetic() {
        assert_eq!(mul_mod(6, 7, 11), 9);
        assert_eq!(mul_mod((1 << 30) - 1, (1 << 30) - 1, (1 << 30) + 1), 4);
        // No overflow near usize::MAX.
        assert_eq!(mul_mod(usize::MAX - 1, usize::MAX - 1, usize::MAX), 1);
        assert_eq!(pow2_mod(0, 13), 1);
        assert_eq!(pow2_mod(10, 1000), 24);
        assert_eq!(pow2_mod(usize::MAX, 1), 0);
        // 2 has order 12 mod 13.
        assert_eq!(pow2_mod(12, 13), 1);
        assert_eq!(pow2_mod(12 * 1000 + 5, 13), 6);
    }

    #[test]
    fn top_bit_of_every_width() {
        assert_eq!(top_bit(1), 0);
        for i in 1..usize::BITS {
            assert_eq!(top_bit(1 << i), i, "i = {i}");
            assert_eq!(top_bit((1 << i) | ((1 << i) - 1)), i, "i = {i}");
        }
        assert_eq!(top_bit(usize::MAX), usize::BITS - 1);
        // r - 2 for r = 2147483659, a prime with 2 primitive that
        // `Ring::new` accepts on 32-bit targets: its top bit is bit 31.
        assert_eq!(top_bit(2_147_483_657), 31);
    }

    #[test]
    fn fermat_lengths() {
        // Primes with 2 primitive, including the BIKE lengths.
        for r in [
            3, 5, 11, 13, 19, 29, 37, 53, 59, 61, 67, 83, 12323, 24659, 40973,
        ] {
            assert!(has_fermat_inverse(r), "r = {r}");
        }
        // 7, 17, 31 and 73: 2 is not primitive. The rest are not prime.
        for r in [0, 1, 2, 4, 7, 9, 15, 17, 31, 64, 73, 65537 * 3] {
            assert!(!has_fermat_inverse(r), "r = {r}");
        }
    }
}
