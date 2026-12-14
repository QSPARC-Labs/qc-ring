//! Squaring, powers `a^(2^k)` and the inversion exponent chain.
//!
//! In characteristic 2, `(sum a_i x^i)^(2^k) = sum a_i x^(i 2^k)`: raising
//! to a power of two only moves coefficients. Indices, shifts and loop
//! bounds here depend on `r` and `k`, which are public, never on
//! coefficient values.

/// Spreads the 32 bits of `x` to the even bit positions of a 64-bit word:
/// bit `i` moves to bit `2i`. This is the square of `x` in `GF(2)[x]`.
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
/// multiply instruction is emitted. The loop runs once per bit of `y` up to
/// its top set bit. All values are public.
const fn mul_mod(x: usize, y: usize, r: usize) -> usize {
    let mut acc = 0;
    let mut x = x;
    let mut y = y;
    while y > 0 {
        if y & 1 == 1 {
            acc = add_mod(acc, x, r);
        }
        x = add_mod(x, x, r);
        y >>= 1;
    }
    acc
}

/// `base^k mod r` for `base < r`, by squaring and multiplying.
const fn pow_mod(base: usize, k: usize, r: usize) -> usize {
    let mut result = 1;
    let mut base = base;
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

/// `2^k mod r` for `r >= 2`. Outside tests only [`frobenius_even`] calls
/// it; odd `r`, `r = 1` included, goes to [`frobenius_odd`].
pub(crate) const fn pow2_mod(k: usize, r: usize) -> usize {
    debug_assert!(r >= 2);
    if r == 2 {
        pow_mod(0, k, r)
    } else {
        pow_mod(2, k, r)
    }
}

/// `2^-k mod r` for odd `r`. The inverse of 2 is `(r + 1) / 2`, written
/// so that it does not overflow.
const fn inverse_pow2_mod(k: usize, r: usize) -> usize {
    if r == 1 {
        0
    } else {
        pow_mod((r >> 1) + 1, k, r)
    }
}

/// Coefficient `s` of `a`, for `s < r`.
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "the value is a single bit"
)]
fn coefficient(a: &[u64], s: usize) -> u32 {
    ((a[s >> 6] >> (s & 63)) & 1) as u32
}

/// Index streams in [`frobenius_odd`], each filling a run of
/// `64 / STREAMS` bits of every output word. Four were fastest on x86-64.
/// On 32-bit targets, which have fewer registers, two took 14% fewer
/// instructions than four on Cortex-M3 and 6% more on RV32I.
#[cfg(target_pointer_width = "64")]
const STREAMS: usize = 4;
#[cfg(not(target_pointer_width = "64"))]
const STREAMS: usize = 2;
#[allow(
    clippy::integer_division_remainder_used,
    reason = "evaluated at compile time"
)]
const RUN: usize = 64 / STREAMS;

/// Writes `a^(2^n)` into `out` for odd `r`, except the padding bits of the
/// last word, which the caller clears.
///
/// For odd `r`, 2 is invertible mod `r`, so `i -> i 2^n mod r` is a
/// permutation, and coefficient `j` of `a^(2^n)` is coefficient
/// `j 2^-n mod r` of `a`. Applying this inverted permutation reads each
/// output bit from its source and writes each output word once, instead of
/// writing every bit to a scattered position (Drucker, Gueron and Kostic,
/// "Fast polynomial inversion for post quantum QC-MDPC cryptography",
/// CSCML 2020, Section 4). Their tables of positions are replaced here by
/// additions mod `r`, kept in [`STREAMS`] independent streams so that
/// consecutive loads do not wait on one chain of additions. Every position
/// depends only on `r` and `n`.
pub(crate) fn frobenius_odd(out: &mut [u64], a: &[u64], r: usize, n: usize) {
    debug_assert!(r & 1 == 1 && a.len() == out.len() && r <= 64 * out.len());
    let step = inverse_pow2_mod(n, r);
    // Stream g starts at bit RUN g of word 0. After its run it is at bit
    // RUN (g + 1), and it skips the other runs to reach bit RUN g of the
    // next word.
    let mut run_step = 0;
    for _ in 0..RUN {
        run_step = add_mod(run_step, step, r);
    }
    let mut skip = 0;
    for _ in 1..STREAMS {
        skip = add_mod(skip, run_step, r);
    }
    let mut source = [0; STREAMS];
    for g in 1..STREAMS {
        source[g] = add_mod(source[g - 1], run_step, r);
    }
    for o in out.iter_mut() {
        let mut runs = [0u32; STREAMS];
        for t in 0..RUN {
            for (run, s) in runs.iter_mut().zip(source.iter_mut()) {
                *run |= coefficient(a, *s) << t;
                *s = add_mod(*s, step, r);
            }
        }
        for s in &mut source {
            *s = add_mod(*s, skip, r);
        }
        let mut word = 0;
        for (g, run) in runs.iter().enumerate() {
            word |= u64::from(*run) << (RUN * g);
        }
        *o = word;
    }
}

/// Writes `a^(2^n)` into `out` for even `r`, with its padding bits clear.
///
/// Coefficient `i` of `a` moves to position `i 2^n mod r`. For even `r` and
/// `n >= 1` this map is not a permutation: `i` and `i + r / 2` land on the
/// same position, so [`frobenius_odd`]'s gather does not apply. Instead
/// `out` is cleared and each of the `r` coefficients is added at its
/// position. Positions stay below `r`, so the padding bits of the last word
/// stay clear and the caller need not mask them.
///
/// The loop runs `r` times whatever `a` holds. Every word index and shift
/// depends only on `r`, `n` and the loop counter, and each bit of `a` is
/// moved by shifts and XOR, never branched on. `2^n mod r` depends only on
/// `r` and `n`.
pub(crate) fn frobenius_even(out: &mut [u64], a: &[u64], r: usize, n: usize) {
    debug_assert!(r & 1 == 0 && a.len() == out.len() && r <= 64 * out.len());
    let step = pow2_mod(n, r);
    out.fill(0);
    let mut target = 0;
    for i in 0..r {
        let bit = (a[i >> 6] >> (i & 63)) & 1;
        // When r is even, two coefficients can land on the same position;
        // XOR adds them, as the Frobenius map requires.
        out[target >> 6] ^= bit << (target & 63);
        // target + step mod r, without overflow.
        target = add_mod(target, step, r);
    }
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
        assert_eq!(pow2_mod(0, 2), 1);
        assert_eq!(pow2_mod(usize::MAX, 2), 0);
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
