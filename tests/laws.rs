//! Ring laws and the naive reference on random ring lengths and operands.
//!
//! Each case draws `r`, then operands whose padding bits are random, and
//! checks every operation against a definition or against another
//! operation. The lengths are drawn from 1 to 700 and from the edges of
//! the word boundaries and of the base case, Karatsuba and Toom-3
//! thresholds. Failures print `r` and the seed of the case.

#![allow(
    clippy::integer_division_remainder_used,
    reason = "test code indexes bits of public test data"
)]

use qc_ring::Ring;

/// xorshift64*, deterministic test data only.
fn next(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn below(n: usize, state: &mut u64) -> usize {
    usize::try_from(next(state) % u64::try_from(n).unwrap()).unwrap()
}

/// Random words, padding bits included.
fn dirty(ring: &Ring, state: &mut u64) -> Vec<u64> {
    (0..ring.words()).map(|_| next(state)).collect()
}

fn clean(ring: &Ring, v: &[u64]) -> Vec<u64> {
    let mut v = v.to_vec();
    for i in ring.r()..64 * v.len() {
        v[i / 64] &= !(1 << (i % 64));
    }
    v
}

fn bit(v: &[u64], i: usize) -> bool {
    (v[i / 64] >> (i % 64)) & 1 == 1
}

fn xor(x: &[u64], y: &[u64]) -> Vec<u64> {
    x.iter().zip(y).map(|(a, b)| a ^ b).collect()
}

/// Cyclic convolution bit by bit, written directly from the definition.
fn naive(r: usize, a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; r.div_ceil(64)];
    for i in (0..r).filter(|&i| bit(a, i)) {
        for j in (0..r).filter(|&j| bit(b, j)) {
            let k = (i + j) % r;
            out[k / 64] ^= 1 << (k % 64);
        }
    }
    out
}

/// `ring.mul` into a dirty output with dirty scratch, which must be wiped.
fn mul(ring: &Ring, a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![u64::MAX; ring.words()];
    let mut scratch = vec![u64::MAX; ring.scratch_words()];
    ring.mul(&mut out, a, b, &mut scratch).unwrap();
    assert!(scratch.iter().all(|&w| w == 0), "scratch must be wiped");
    out
}

fn square_n(ring: &Ring, a: &[u64], n: usize) -> Vec<u64> {
    let mut out = vec![u64::MAX; ring.words()];
    ring.square_n(&mut out, a, n).unwrap();
    out
}

/// Ring lengths at the edges of one word, the 8-word base case on 64-bit
/// targets (3 words on 32-bit ones), and the 28-word Toom-3 threshold.
const EDGES: [usize; 20] = [
    1, 2, 3, 63, 64, 65, 127, 128, 129, 191, 192, 193, 511, 512, 513, 1727, 1728, 1729, 1792, 1793,
];

/// `a^(2^n)` computed independently of the crate: squaring n times sends
/// bit i to bit `i * 2^n mod r`.
fn square_n_oracle(r: usize, a: &[u64], n: usize) -> Vec<u64> {
    let wide = |v: usize| u128::try_from(v).unwrap();
    let r128 = wide(r);
    let (mut e, mut base, mut k) = (n, 2 % r128, 1 % r128);
    while e > 0 {
        if e & 1 == 1 {
            k = k * base % r128;
        }
        base = base * base % r128;
        e >>= 1;
    }
    let mut out = vec![0u64; r.div_ceil(64)];
    for i in (0..r).filter(|&i| bit(a, i)) {
        let j = usize::try_from(wide(i) * k % r128).unwrap();
        out[j / 64] ^= 1 << (j % 64);
    }
    out
}

/// Ring lengths: every edge, then random lengths up to 700.
fn lengths(state: &mut u64) -> Vec<usize> {
    let random = (0..40).map(|_| 1 + below(700, state));
    EDGES.into_iter().chain(random).collect()
}

#[test]
fn products_match_naive_and_obey_ring_laws() {
    let mut state = 0x5eed_0001;
    for r in lengths(&mut state) {
        let seed = next(&mut state);
        let mut s = seed;
        let ring = Ring::new(r).unwrap();
        let (a, b, c) = (
            dirty(&ring, &mut s),
            dirty(&ring, &mut s),
            dirty(&ring, &mut s),
        );
        let (ca, cb, cc) = (clean(&ring, &a), clean(&ring, &b), clean(&ring, &c));
        let ab = mul(&ring, &a, &b);
        let msg = format!("r = {r}, seed = {seed:#x}");

        assert_eq!(ab, naive(r, &ca, &cb), "{msg}");
        assert_eq!(ab, clean(&ring, &ab), "output padding, {msg}");
        assert_eq!(mul(&ring, &b, &a), ab, "commutative, {msg}");
        assert_eq!(
            mul(&ring, &a, &xor(&b, &c)),
            xor(&ab, &mul(&ring, &a, &c)),
            "distributive, {msg}"
        );
        assert_eq!(
            mul(&ring, &ab, &c),
            mul(&ring, &a, &mul(&ring, &b, &c)),
            "associative, {msg}"
        );

        // mul_acc adds the product to `out`, whose padding is dirty.
        let mut acc = c.clone();
        let mut scratch = vec![u64::MAX; ring.scratch_words()];
        ring.mul_acc(&mut acc, &a, &b, &mut scratch).unwrap();
        assert_eq!(acc, xor(&cc, &ab), "mul_acc, {msg}");
        assert!(scratch.iter().all(|&w| w == 0), "scratch wiped, {msg}");
    }
}

#[test]
fn powers_of_two_match_products() {
    let mut state = 0x5eed_0002;
    for r in lengths(&mut state) {
        let seed = next(&mut state);
        let mut s = seed;
        let ring = Ring::new(r).unwrap();
        let a = dirty(&ring, &mut s);
        let msg = format!("r = {r}, seed = {seed:#x}");

        let mut sq = vec![u64::MAX; ring.words()];
        ring.square(&mut sq, &a).unwrap();
        assert_eq!(sq, mul(&ring, &a, &a), "square, {msg}");
        assert_eq!(square_n(&ring, &a, 0), clean(&ring, &a), "n = 0, {msg}");
        assert_eq!(square_n(&ring, &a, 1), sq, "n = 1, {msg}");

        // a^(2^(n1 + n2)) = (a^(2^n1))^(2^n2), including exponents past r
        // and near the top of usize.
        let n1 = below(3 * r + 70, &mut s);
        let n2 = usize::MAX / 2 - below(r + 1, &mut s);
        for (x, y) in [(n1, n2), (n2, n1), (n1, n1)] {
            let composed = square_n(&ring, &square_n(&ring, &a, x), y);
            assert_eq!(composed, square_n(&ring, &a, x + y), "{x} + {y}, {msg}");
        }
        for n in [n1, n2, usize::MAX] {
            let want = square_n_oracle(r, &a, n);
            assert_eq!(square_n(&ring, &a, n), want, "n = {n}, {msg}");
        }
    }
}

/// `a` squared `n` times with `Ring::square`.
fn repeated_squares(ring: &Ring, a: &[u64], n: usize) -> Vec<u64> {
    let mut x = clean(ring, a);
    let mut t = vec![0u64; ring.words()];
    for _ in 0..n {
        ring.square(&mut t, &x).unwrap();
        x.copy_from_slice(&t);
    }
    x
}

/// `square_n` takes the gather path for odd `r` and the scatter path for
/// even `r`. Check both against the oracle and repeated squaring for every
/// `r` up to 300, with dirty padding and exponents at the edges.
#[test]
fn square_n_for_every_small_length() {
    let mut state = 0x5eed_0004;
    for r in 1..=300 {
        let ring = Ring::new(r).unwrap();
        let a = dirty(&ring, &mut state);
        for n in [0, 1, 2, 3, 7, 8, 63, 64, r - 1, r, r + 1] {
            let got = square_n(&ring, &a, n);
            assert_eq!(got, repeated_squares(&ring, &a, n), "r = {r}, n = {n}");
            assert_eq!(got, square_n_oracle(r, &a, n), "oracle, r = {r}, n = {n}");
        }
        for n in [usize::MAX / 2 + 1, usize::MAX - 1, usize::MAX] {
            let got = square_n(&ring, &a, n);
            assert_eq!(got, square_n_oracle(r, &a, n), "r = {r}, n = {n}");
        }
    }
}

/// At r = 1 and r = 2 a random element can be 0 or 1, which every power
/// leaves fixed. Check 1 at r = 1 and x at r = 2, with dirty padding.
#[test]
fn square_n_of_nonzero_elements_at_r_1_and_2() {
    let one = Ring::new(1).unwrap();
    let two = Ring::new(2).unwrap();
    for n in [0, 1, 2, 3, usize::MAX] {
        assert_eq!(square_n(&one, &[u64::MAX], n), [1], "r = 1, n = {n}");
        // x^(2^n) is x for n = 0 and x^2 = 1 for n >= 1.
        let want = if n == 0 { 0b10 } else { 1 };
        assert_eq!(square_n(&two, &[!1], n), [want], "r = 2, n = {n}");
    }
}

/// The BIKE lengths, including the exponents of the `invert` chain for
/// r = 12323 and the threshold where it stops squaring repeatedly.
#[test]
fn square_n_at_bike_lengths() {
    let mut state = 0x5eed_0005;
    for r in [12323, 24659, 40973] {
        let ring = Ring::new(r).unwrap();
        let a = dirty(&ring, &mut state);
        for n in 0..=10 {
            let got = square_n(&ring, &a, n);
            assert_eq!(got, repeated_squares(&ring, &a, n), "r = {r}, n = {n}");
        }
        for n in [6160, r - 2, r - 1, r, usize::MAX] {
            let got = square_n(&ring, &a, n);
            assert_eq!(got, square_n_oracle(r, &a, n), "r = {r}, n = {n}");
        }
    }
}

#[test]
fn bytes_round_trip_with_padding() {
    let mut state = 0x5eed_0003;
    for r in lengths(&mut state) {
        let seed = next(&mut state);
        let mut s = seed;
        let ring = Ring::new(r).unwrap();
        let a = dirty(&ring, &mut s);
        let msg = format!("r = {r}, seed = {seed:#x}");

        let mut bytes = vec![0xa5u8; ring.bytes()];
        ring.store_bytes(&mut bytes, &a).unwrap();
        for i in 0..8 * bytes.len() {
            let want = i < r && bit(&a, i);
            assert_eq!((bytes[i / 8] >> (i % 8)) & 1 == 1, want, "bit {i}, {msg}");
        }
        let mut back = vec![u64::MAX; ring.words()];
        ring.load_bytes(&mut back, &bytes).unwrap();
        assert_eq!(back, clean(&ring, &a), "{msg}");

        // Random bytes, high bits of the last byte included, load to the
        // same element as their clean copy.
        let noise: Vec<u8> = (0..ring.bytes())
            .map(|_| next(&mut s).to_le_bytes()[0])
            .collect();
        let mut tidy = noise.clone();
        if r % 8 != 0 {
            tidy[r / 8] &= (1 << (r % 8)) - 1;
        }
        let (mut x, mut y) = (vec![0u64; ring.words()], vec![u64::MAX; ring.words()]);
        ring.load_bytes(&mut x, &noise).unwrap();
        ring.load_bytes(&mut y, &tidy).unwrap();
        assert_eq!(x, y, "{msg}");
        ring.store_bytes(&mut bytes, &x).unwrap();
        assert_eq!(bytes, tidy, "{msg}");
    }
}

/// Whether `r` is prime and 2 generates the multiplicative group mod `r`.
fn bike_style(r: usize) -> bool {
    if r < 3 || (2..r).take_while(|d| d * d <= r).any(|d| r % d == 0) {
        return false;
    }
    let mut x = 2 % r;
    let mut order = 1;
    while x != 1 {
        x = 2 * x % r;
        order += 1;
    }
    order == r - 1
}

#[test]
fn inverses_at_every_supported_length_up_to_400() {
    let mut state = 0x5eed_0004;
    let supported: Vec<usize> = (1..=400).filter(|&r| bike_style(r)).collect();
    // 3, 5, 11, ..., 389: guards against the filter going empty.
    assert_eq!(supported.len(), 32);
    for r in supported {
        let seed = next(&mut state);
        let mut s = seed;
        let ring = Ring::new(r).unwrap();
        let msg = format!("r = {r}, seed = {seed:#x}");
        let mut scratch = vec![u64::MAX; ring.invert_scratch_words()];
        let mut a = dirty(&ring, &mut s);
        let weight = |v: &[u64]| clean(&ring, v).iter().map(|w| w.count_ones()).sum::<u32>();

        // Odd weight: a unit unless it is the all-ones element, the only
        // nonzero multiple of (x^r - 1) / (x - 1).
        if weight(&a) % 2 == 0 {
            a[0] ^= 1;
        }
        let all_ones = weight(&a) == u32::try_from(r).unwrap();
        let mut inv = vec![u64::MAX; ring.words()];
        assert_eq!(
            ring.invert(&mut inv, &a, &mut scratch),
            Ok(!all_ones),
            "{msg}"
        );
        assert!(scratch.iter().all(|&w| w == 0), "scratch wiped, {msg}");
        if !all_ones {
            let mut one = vec![0u64; ring.words()];
            one[0] = 1;
            assert_eq!(mul(&ring, &a, &inv), one, "{msg}");
        }

        // Even weight is never a unit; `out` comes back zero.
        a[0] ^= 1;
        let mut out = vec![u64::MAX; ring.words()];
        assert_eq!(ring.invert(&mut out, &a, &mut scratch), Ok(false), "{msg}");
        assert!(out.iter().all(|&w| w == 0), "{msg}");

        // The all-ones element has odd weight r but is not a unit; random
        // inputs almost never hit it, so it is checked on its own.
        let ones = clean(&ring, &vec![u64::MAX; ring.words()]);
        let mut out = vec![u64::MAX; ring.words()];
        assert_eq!(
            ring.invert(&mut out, &ones, &mut scratch),
            Ok(false),
            "all ones, {msg}"
        );
        assert!(out.iter().all(|&w| w == 0), "all ones, {msg}");
        assert!(
            scratch.iter().all(|&w| w == 0),
            "scratch wiped, all ones, {msg}"
        );
    }
}
