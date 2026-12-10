//! Public-contract tests for `Ring::mul` against a naive bitwise reference.

#![allow(
    clippy::integer_division_remainder_used,
    reason = "test code indexes bits of public test data"
)]

use qc_ring::{Buffer, Error, Ring};

/// xorshift64*, deterministic test data only.
fn next(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn random(words: usize, state: &mut u64) -> Vec<u64> {
    (0..words).map(|_| next(state)).collect()
}

fn bit(v: &[u64], i: usize) -> bool {
    (v[i / 64] >> (i % 64)) & 1 == 1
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

fn mul(ring: &Ring, a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; ring.words()];
    let mut scratch = vec![0u64; ring.scratch_words()];
    ring.mul(&mut out, a, b, &mut scratch).unwrap();
    assert!(scratch.iter().all(|&w| w == 0), "scratch must be wiped");
    out
}

fn monomial(r: usize, k: usize) -> Vec<u64> {
    let mut v = vec![0u64; r.div_ceil(64)];
    v[k / 64] = 1 << (k % 64);
    v
}

fn padding_mask(r: usize) -> u64 {
    if r % 64 == 0 {
        0
    } else {
        !((1u64 << (r % 64)) - 1)
    }
}

#[test]
fn matches_naive_for_every_r_up_to_300() {
    let mut state = 0x0123_4567_89ab_cdef;
    for r in 1..=300 {
        let ring = Ring::new(r).unwrap();
        let mask = !padding_mask(r);
        for _ in 0..3 {
            let mut a = random(ring.words(), &mut state);
            let mut b = random(ring.words(), &mut state);
            let words = ring.words();
            a[words - 1] &= mask;
            b[words - 1] &= mask;
            assert_eq!(mul(&ring, &a, &b), naive(r, &a, &b), "r = {r}");
        }
    }
}

#[test]
fn matches_naive_past_the_karatsuba_threshold() {
    // 8 words is the schoolbook cutoff; these r give 9 to 40 words.
    let mut state = 0xfeed_face_dead_beef;
    for &r in &[513, 575, 576, 577, 1000, 1024, 1025, 2501] {
        let ring = Ring::new(r).unwrap();
        let words = ring.words();
        let mut a = random(words, &mut state);
        let mut b = random(words, &mut state);
        a[words - 1] &= !padding_mask(r);
        b[words - 1] &= !padding_mask(r);
        assert_eq!(mul(&ring, &a, &b), naive(r, &a, &b), "r = {r}");
    }
}

#[test]
fn wraparound_identity_at_word_boundaries() {
    // x^(r-1) * x = x^r = 1; catches fold errors at word boundaries and the
    // HQC sizes. For r = 1, x is 1.
    for &r in &[1usize, 2, 63, 64, 65, 127, 128, 129, 17669, 35851, 57637] {
        let ring = Ring::new(r).unwrap();
        let x = monomial(r, 1 % r);
        let top = monomial(r, r - 1);
        assert_eq!(mul(&ring, &top, &x), monomial(r, 0), "r = {r}");
    }
}

#[test]
fn shifts_rotate_cyclically() {
    // x^k * x^j = x^((k + j) mod r) for chosen k, j around word edges.
    for &r in &[64usize, 65, 129, 17669] {
        let ring = Ring::new(r).unwrap();
        for &(k, j) in &[
            (0, 0),
            (63, 1),
            (64, r - 1),
            (r - 1, r - 1),
            (r / 2, r / 2 + 1),
        ] {
            let (k, j) = (k % r, j % r);
            let got = mul(&ring, &monomial(r, k), &monomial(r, j));
            assert_eq!(got, monomial(r, (k + j) % r), "r = {r}, k = {k}, j = {j}");
        }
    }
}

#[test]
fn ring_laws_at_hqc_sizes() {
    let mut state = 0x1357_9bdf_2468_ace0;
    for &r in &[17669usize, 35851, 57637] {
        let ring = Ring::new(r).unwrap();
        let words = ring.words();
        let clean = |mut v: Vec<u64>| {
            v[words - 1] &= !padding_mask(r);
            v
        };
        let a = clean(random(words, &mut state));
        let b = clean(random(words, &mut state));
        let c = clean(random(words, &mut state));
        let one = monomial(r, 0);

        assert_eq!(mul(&ring, &a, &one), a, "identity, r = {r}");
        assert_eq!(
            mul(&ring, &a, &b),
            mul(&ring, &b, &a),
            "commutative, r = {r}"
        );
        let b_plus_c: Vec<u64> = b.iter().zip(&c).map(|(x, y)| x ^ y).collect();
        let lhs = mul(&ring, &a, &b_plus_c);
        let rhs: Vec<u64> = mul(&ring, &a, &b)
            .iter()
            .zip(mul(&ring, &a, &c))
            .map(|(x, y)| x ^ y)
            .collect();
        assert_eq!(lhs, rhs, "distributive, r = {r}");
        let ab_c = mul(&ring, &mul(&ring, &a, &b), &c);
        let a_bc = mul(&ring, &a, &mul(&ring, &b, &c));
        assert_eq!(ab_c, a_bc, "associative, r = {r}");
    }
}

#[test]
fn input_padding_is_ignored_and_output_padding_cleared() {
    let mut state = 0xaaaa_5555_aaaa_5555;
    for &r in &[1usize, 63, 65, 100, 17669] {
        let ring = Ring::new(r).unwrap();
        let words = ring.words();
        let pad = padding_mask(r);
        let mut a = random(words, &mut state);
        let mut b = random(words, &mut state);
        a[words - 1] &= !pad;
        b[words - 1] &= !pad;
        let clean = mul(&ring, &a, &b);
        a[words - 1] |= pad;
        b[words - 1] |= pad;
        let dirty = mul(&ring, &a, &b);
        assert_eq!(dirty, clean, "r = {r}");
        assert_eq!(dirty[words - 1] & pad, 0, "r = {r}");
    }
}

#[test]
fn dirty_output_and_oversized_scratch() {
    let ring = Ring::new(1000).unwrap();
    let mut state = 7;
    let a = random(ring.words(), &mut state);
    let b = random(ring.words(), &mut state);
    let expected = mul(&ring, &a, &b);

    let mut out = vec![u64::MAX; ring.words()];
    let mut scratch = vec![0x1234u64; ring.scratch_words() + 5];
    ring.mul(&mut out, &a, &b, &mut scratch).unwrap();
    assert_eq!(out, expected);
    let n = ring.scratch_words();
    assert!(
        scratch[..n].iter().all(|&w| w == 0),
        "used scratch is wiped"
    );
    assert!(
        scratch[n..].iter().all(|&w| w == 0x1234),
        "tail is untouched"
    );
}

#[test]
fn matches_naive_around_every_threshold_with_dirty_buffers() {
    // Word counts at and around the base cases (3 and 8 words, and 20 with
    // the carry-less multiply), the Toom-3 threshold (28 words), the second
    // Toom-3 level (from 79 words), and the second Karatsuba level above the
    // carry-less base case (from 41 words), each with a partial and a whole
    // last word.
    let mut state = 0x0f1e_2d3c_4b5a_6978;
    for w in [
        2, 3, 4, 7, 8, 9, 16, 17, 19, 20, 21, 27, 28, 29, 30, 40, 41, 42, 55, 56, 78, 79, 80, 81,
        82, 83, 85,
    ] {
        for r in [64 * (w - 1) + 1, 64 * w - 7, 64 * w] {
            let ring = Ring::new(r).unwrap();
            assert_eq!(ring.words(), w);
            let pad = padding_mask(r);
            let a = random(w, &mut state);
            let b = random(w, &mut state);
            let c = random(w, &mut state);
            let clean = |v: &[u64]| {
                let mut v = v.to_vec();
                v[w - 1] &= !pad;
                v
            };
            let want = naive(r, &clean(&a), &clean(&b));
            let n = ring.scratch_words();

            // Dirty input padding, output and scratch, and a scratch tail
            // that must stay untouched.
            let mut out = vec![u64::MAX; w];
            let mut scratch = vec![0xa5a5_a5a5_a5a5_a5a5u64; n + 3];
            ring.mul(&mut out, &a, &b, &mut scratch).unwrap();
            assert_eq!(out, want, "mul, r = {r}");
            assert!(scratch[..n].iter().all(|&x| x == 0), "wiped, r = {r}");
            assert!(scratch[n..].iter().all(|&x| x == 0xa5a5_a5a5_a5a5_a5a5));

            let mut acc = c.clone();
            scratch.fill(u64::MAX);
            ring.mul_acc(&mut acc, &a, &b, &mut scratch).unwrap();
            let sum: Vec<u64> = clean(&c).iter().zip(&want).map(|(x, y)| x ^ y).collect();
            assert_eq!(acc, sum, "mul_acc, r = {r}");
            assert!(scratch[..n].iter().all(|&x| x == 0), "wiped, r = {r}");
        }
    }
}

#[test]
fn scratch_is_about_four_words_per_word() {
    // The documented bound of `Ring::scratch_words`.
    for r in (1..20_000)
        .step_by(61)
        .chain([12323, 17669, 24659, 35851, 40973, 57637])
    {
        let ring = Ring::new(r).unwrap();
        assert!(
            10 * ring.scratch_words() <= 41 * ring.words(),
            "r = {r}: {} words",
            ring.scratch_words()
        );
    }
}

/// With the smaller scratch, `Ring::new` accepts `r` whose `r - 2` has bit
/// 31 set on 32-bit targets, such as this prime with 2 primitive.
#[cfg(target_pointer_width = "32")]
#[test]
fn accepts_r_with_the_top_bit_set_on_32_bit() {
    assert!(Ring::new(2_147_483_659).is_ok());
}

#[test]
fn rejects_zero_degree_and_overflow() {
    assert_eq!(Ring::new(0), Err(Error::InvalidDegree));
    assert_eq!(Ring::new(usize::MAX), Err(Error::InvalidDegree));
}

#[test]
fn wrong_lengths_are_refused_without_writing() {
    let ring = Ring::new(130).unwrap(); // 3 words
    let a = vec![1u64; 3];
    let short = vec![1u64; 2];
    let mut out = vec![9u64; 3];
    let mut scratch = vec![9u64; ring.scratch_words()];

    struct Case<'a> {
        a: &'a [u64],
        b: &'a [u64],
        out_len: usize,
        scratch_len: usize,
        buffer: Buffer,
        actual: usize,
    }
    let s = ring.scratch_words();
    let cases = [
        Case {
            a: &short,
            b: &a,
            out_len: 3,
            scratch_len: s,
            buffer: Buffer::A,
            actual: 2,
        },
        Case {
            a: &a,
            b: &short,
            out_len: 3,
            scratch_len: s,
            buffer: Buffer::B,
            actual: 2,
        },
        Case {
            a: &a,
            b: &a,
            out_len: 4,
            scratch_len: s,
            buffer: Buffer::Out,
            actual: 4,
        },
        Case {
            a: &a,
            b: &a,
            out_len: 3,
            scratch_len: s - 1,
            buffer: Buffer::Scratch,
            actual: s - 1,
        },
    ];
    for Case {
        a: x,
        b: y,
        out_len,
        scratch_len,
        buffer,
        actual,
    } in cases
    {
        let mut o = vec![9u64; out_len];
        let mut s = vec![9u64; scratch_len];
        let err = ring.mul(&mut o, x, y, &mut s).unwrap_err();
        assert!(
            matches!(err, Error::BufferLength { buffer: b, actual: n, .. } if b == buffer && n == actual),
            "{err:?}"
        );
        assert!(
            o.iter().all(|&w| w == 9) && s.iter().all(|&w| w == 9),
            "no writes on error"
        );
    }
    // The same ring accepts correct lengths, so the errors above come from
    // the lengths alone.
    ring.mul(&mut out, &a, &a, &mut scratch).unwrap();
}
