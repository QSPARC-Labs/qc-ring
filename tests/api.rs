//! Tests of `mul_acc`, `square`, `square_n`, `invert` and the byte
//! conversions against naive references written from the definitions.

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

/// A random element with clear padding bits.
fn random(ring: &Ring, state: &mut u64) -> Vec<u64> {
    let mut v: Vec<u64> = (0..ring.words()).map(|_| next(state)).collect();
    clear_padding(ring, &mut v);
    v
}

fn clear_padding(ring: &Ring, v: &mut [u64]) {
    let r = ring.r();
    for i in r..64 * v.len() {
        v[i / 64] &= !(1 << (i % 64));
    }
}

fn bit(v: &[u64], i: usize) -> u64 {
    (v[i / 64] >> (i % 64)) & 1
}

/// Cyclic convolution bit by bit.
fn naive_mul(r: usize, a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; r.div_ceil(64)];
    for i in 0..r {
        for j in 0..r {
            if bit(a, i) & bit(b, j) == 1 {
                let k = (i + j) % r;
                out[k / 64] ^= 1 << (k % 64);
            }
        }
    }
    out
}

fn scratch(ring: &Ring) -> Vec<u64> {
    vec![0u64; ring.invert_scratch_words()]
}

/// Ring lengths covering one word, partial and whole last words, several
/// Karatsuba levels, and an even `r`.
const LENGTHS: [usize; 9] = [1, 2, 3, 63, 64, 65, 128, 200, 521];

#[test]
fn mul_acc_adds_the_product() {
    let mut state = 1;
    for r in LENGTHS {
        let ring = Ring::new(r).unwrap();
        let mut s = scratch(&ring);
        let (a, b, c) = (
            random(&ring, &mut state),
            random(&ring, &mut state),
            random(&ring, &mut state),
        );
        let mut out = c.clone();
        // Dirty padding in `out` must come back clear.
        if r % 64 != 0 {
            *out.last_mut().unwrap() |= !0 << (r % 64);
        }
        ring.mul_acc(&mut out, &a, &b, &mut s).unwrap();
        let mut expected = naive_mul(r, &a, &b);
        for (e, x) in expected.iter_mut().zip(&c) {
            *e ^= x;
        }
        assert_eq!(out, expected, "r = {r}");
        assert!(s.iter().all(|&x| x == 0), "scratch wiped, r = {r}");
    }
}

#[test]
fn square_matches_mul() {
    let mut state = 2;
    for r in LENGTHS.into_iter().chain([12323, 17669]) {
        let ring = Ring::new(r).unwrap();
        let mut s = scratch(&ring);
        let mut a = random(&ring, &mut state);
        let mut expected = vec![0u64; ring.words()];
        ring.mul(&mut expected, &a, &a, &mut s).unwrap();
        // Padding bits of the input are ignored.
        *a.last_mut().unwrap() |= if r % 64 == 0 { 0 } else { !0 << (r % 64) };
        let mut out = vec![u64::MAX; ring.words()];
        ring.square(&mut out, &a).unwrap();
        assert_eq!(out, expected, "r = {r}");
    }
}

#[test]
fn square_n_matches_repeated_squaring() {
    let mut state = 3;
    for r in LENGTHS.into_iter().chain([83, 12323]) {
        let ring = Ring::new(r).unwrap();
        let a = random(&ring, &mut state);
        let mut expected = a.clone();
        let mut t = vec![0u64; ring.words()];
        for n in 0..=(2 * r + 3).min(300) {
            let mut out = vec![u64::MAX; ring.words()];
            ring.square_n(&mut out, &a, n).unwrap();
            assert_eq!(out, expected, "r = {r}, n = {n}");
            ring.square(&mut t, &expected).unwrap();
            expected.copy_from_slice(&t);
        }
    }
}

#[test]
fn square_n_composes_for_large_n() {
    let mut state = 4;
    for r in [3, 64, 83, 521] {
        let ring = Ring::new(r).unwrap();
        let a = random(&ring, &mut state);
        let (mut x, mut y, mut z) = (
            vec![0; ring.words()],
            vec![0; ring.words()],
            vec![0; ring.words()],
        );
        let (n1, n2) = (usize::MAX / 2, usize::MAX / 2);
        ring.square_n(&mut x, &a, n1).unwrap();
        ring.square_n(&mut y, &x, n2).unwrap();
        ring.square_n(&mut z, &a, n1 + n2).unwrap();
        assert_eq!(y, z, "r = {r}");
    }
}

/// Polynomials over GF(2) of degree below 128, for a naive inverse.
fn deg(x: u128) -> i32 {
    127 - i32::try_from(x.leading_zeros()).unwrap()
}

fn poly_mod(mut a: u128, m: u128) -> u128 {
    while a != 0 && deg(a) >= deg(m) {
        a ^= m << (deg(a) - deg(m));
    }
    a
}

fn mul_mod_poly(a: u128, b: u128, m: u128) -> u128 {
    let mut out = 0u128;
    let mut a = poly_mod(a, m);
    let mut b = b;
    while b != 0 {
        if b & 1 == 1 {
            out ^= a;
        }
        b >>= 1;
        a = poly_mod(a << 1, m);
    }
    out
}

/// Inverse of `a` modulo `m` by the extended Euclidean algorithm, if any.
fn naive_inverse(a: u128, m: u128) -> Option<u128> {
    let (mut r0, mut r1) = (m, poly_mod(a, m));
    let (mut s0, mut s1) = (0u128, 1u128);
    while r1 != 0 {
        let (mut q, mut r) = (0u128, r0);
        while r != 0 && deg(r) >= deg(r1) {
            let shift = deg(r) - deg(r1);
            q ^= 1 << shift;
            r ^= r1 << shift;
        }
        (r0, r1) = (r1, r);
        let s = s0 ^ mul_mod_poly(q, s1, m);
        (s0, s1) = (s1, s);
    }
    (r0 == 1).then_some(s0)
}

#[test]
fn invert_matches_euclid() {
    let mut state = 5;
    // Primes below 127 for which 2 is primitive.
    for r in [3, 5, 11, 13, 19, 29, 37, 53, 59, 61, 67, 83, 101, 107] {
        let ring = Ring::new(r).unwrap();
        let mut s = scratch(&ring);
        let m = (1u128 << r) | 1;
        for trial in 0..40 {
            let mut a = random(&ring, &mut state);
            if trial == 0 {
                a.fill(0);
            }
            // a = (x^r - 1) / (x - 1), all ones: a non-unit of odd weight.
            if trial == 1 {
                for i in 0..r {
                    a[i / 64] |= 1 << (i % 64);
                }
            }
            let a128 = u128::from(a[0]) | (a.get(1).map_or(0, |&x| u128::from(x)) << 64);
            let mut out = vec![u64::MAX; ring.words()];
            match (ring.invert(&mut out, &a, &mut s), naive_inverse(a128, m)) {
                (Ok(true), Some(inv)) => {
                    let got = u128::from(out[0]) | (out.get(1).map_or(0, |&x| u128::from(x)) << 64);
                    assert_eq!(got, inv, "r = {r}");
                }
                (Ok(false), None) => assert!(out.iter().all(|&x| x == 0)),
                (got, want) => panic!("r = {r}: got {got:?}, want {want:?}"),
            }
            assert!(s.iter().all(|&x| x == 0), "scratch wiped, r = {r}");
        }
    }
}

#[test]
fn invert_at_bike_lengths() {
    let mut state = 6;
    for r in [12323, 24659] {
        let ring = Ring::new(r).unwrap();
        let mut s = scratch(&ring);
        let mut a = random(&ring, &mut state);
        // Odd weight, so a is a unit unless it is a multiple of Phi_r.
        if a.iter().map(|x| x.count_ones()).sum::<u32>() % 2 == 0 {
            a[0] ^= 1;
        }
        let mut inv = vec![0u64; ring.words()];
        assert_eq!(ring.invert(&mut inv, &a, &mut s), Ok(true));
        let mut one = vec![0u64; ring.words()];
        ring.mul(&mut one, &a, &inv, &mut s).unwrap();
        assert_eq!(one[0], 1, "r = {r}");
        assert!(one[1..].iter().all(|&x| x == 0), "r = {r}");
        // The inverse of the inverse is a.
        let mut back = vec![0u64; ring.words()];
        assert_eq!(ring.invert(&mut back, &inv, &mut s), Ok(true));
        assert_eq!(back, a, "r = {r}");
        // Even weight is never invertible.
        a[0] ^= 1;
        assert_eq!(ring.invert(&mut inv, &a, &mut s), Ok(false));
        assert!(inv.iter().all(|&x| x == 0), "r = {r}");
    }
}

#[test]
fn invert_rejects_other_lengths() {
    for r in [1, 2, 7, 17, 64, 65, 17669 + 1] {
        let ring = Ring::new(r).unwrap();
        let mut s = scratch(&ring);
        let a = vec![1u64; ring.words()];
        let mut out = vec![7u64; ring.words()];
        assert_eq!(
            ring.invert(&mut out, &a, &mut s),
            Err(Error::InversionUnsupported),
            "r = {r}"
        );
        assert!(out.iter().all(|&x| x == 7), "out unchanged, r = {r}");
    }
}

#[test]
fn bytes_round_trip() {
    let mut state = 7;
    for r in LENGTHS.into_iter().chain([12323, 17669]) {
        let ring = Ring::new(r).unwrap();
        assert_eq!(ring.bytes(), r.div_ceil(8));
        let a = random(&ring, &mut state);
        let mut bytes = vec![0xffu8; ring.bytes()];
        ring.store_bytes(&mut bytes, &a).unwrap();
        // Layout: coefficient i is bit i % 8 of byte i / 8.
        for i in 0..r {
            assert_eq!(
                u64::from((bytes[i / 8] >> (i % 8)) & 1),
                bit(&a, i),
                "r = {r}, i = {i}"
            );
        }
        // Unused high bits of the last byte are zero.
        if r % 8 != 0 {
            assert_eq!(bytes[r / 8] >> (r % 8), 0, "r = {r}");
        }
        let mut back = vec![u64::MAX; ring.words()];
        ring.load_bytes(&mut back, &bytes).unwrap();
        assert_eq!(back, a, "r = {r}");
        // High bits of the last byte are ignored when loading.
        if r % 8 != 0 {
            bytes[r / 8] |= 0xff << (r % 8);
            ring.load_bytes(&mut back, &bytes).unwrap();
            assert_eq!(back, a, "r = {r}");
        }
    }
}

#[test]
fn new_operations_check_lengths() {
    let ring = Ring::new(100).unwrap();
    let w = ring.words();
    let (a, mut out, mut s) = (vec![0u64; w], vec![0u64; w], scratch(&ring));
    let short = |buffer, expected, actual| {
        Err(Error::BufferLength {
            buffer,
            expected,
            actual,
        })
    };
    assert_eq!(ring.square(&mut out[..1], &a), short(Buffer::Out, w, 1));
    assert_eq!(ring.square_n(&mut out, &a[..1], 3), short(Buffer::A, w, 1));
    assert_eq!(
        ring.mul_acc(&mut out, &a, &a[..1], &mut s),
        short(Buffer::B, w, 1)
    );
    let r83 = Ring::new(83).unwrap();
    let mut s83 = vec![0u64; r83.invert_scratch_words() - 1];
    assert_eq!(
        r83.invert(&mut out, &a, &mut s83).map(drop),
        short(Buffer::Scratch, r83.invert_scratch_words(), s83.len())
    );
    let mut bytes = vec![0u8; ring.bytes() + 1];
    assert_eq!(
        ring.store_bytes(&mut bytes, &a),
        short(Buffer::Bytes, ring.bytes(), ring.bytes() + 1)
    );
    assert_eq!(
        ring.load_bytes(&mut out, &bytes),
        short(Buffer::Bytes, ring.bytes(), ring.bytes() + 1)
    );
    let message = Error::BufferLength {
        buffer: Buffer::Bytes,
        expected: 13,
        actual: 14,
    }
    .to_string();
    assert_eq!(message, "byte buffer has 14 bytes, expected 13");
}

/// Every length check of every operation besides `mul` (see
/// `tests/ring.rs`): the error names the buffer and both lengths, and
/// nothing is written.
#[test]
fn every_buffer_length_is_checked_before_writing() {
    let ring = Ring::new(83).unwrap(); // 2 words, 11 bytes, invertible
    let (w, n) = (ring.words(), ring.bytes());
    let (s, si) = (ring.scratch_words(), ring.invert_scratch_words());
    let err = |buffer, expected, actual| {
        Err(Error::BufferLength {
            buffer,
            expected,
            actual,
        })
    };
    let a = vec![1u64; w];
    let short = vec![1u64; w - 1];
    let long = vec![1u64; w + 1];
    // Output and scratch start as 9 and must stay 9.
    let nines = |len| vec![9u64; len];
    let unchanged = |v: &[u64]| v.iter().all(|&x| x == 9);

    for (out_len, x, y, scratch_len, want) in [
        (w - 1, &a, &a, s, err(Buffer::Out, w, w - 1)),
        (w + 1, &a, &a, s, err(Buffer::Out, w, w + 1)),
        (w, &short, &a, s, err(Buffer::A, w, w - 1)),
        (w, &long, &a, s, err(Buffer::A, w, w + 1)),
        (w, &a, &short, s, err(Buffer::B, w, w - 1)),
        (w, &a, &long, s, err(Buffer::B, w, w + 1)),
        (w, &a, &a, s - 1, err(Buffer::Scratch, s, s - 1)),
    ] {
        let (mut out, mut scratch) = (nines(out_len), nines(scratch_len));
        assert_eq!(ring.mul_acc(&mut out, x, y, &mut scratch), want);
        assert!(unchanged(&out) && unchanged(&scratch), "mul_acc {want:?}");
    }

    for (out_len, x, want) in [
        (w - 1, &a, err(Buffer::Out, w, w - 1)),
        (w + 1, &a, err(Buffer::Out, w, w + 1)),
        (w, &short, err(Buffer::A, w, w - 1)),
        (w, &long, err(Buffer::A, w, w + 1)),
    ] {
        let mut out = nines(out_len);
        assert_eq!(ring.square(&mut out, x), want);
        assert!(unchanged(&out), "square {want:?}");
        assert_eq!(ring.square_n(&mut out, x, 5), want);
        assert!(unchanged(&out), "square_n {want:?}");
        let mut scratch = nines(si);
        assert_eq!(ring.invert(&mut out, x, &mut scratch).map(drop), want);
        assert!(unchanged(&out) && unchanged(&scratch), "invert {want:?}");
    }
    let (mut out, mut scratch) = (nines(w), nines(si - 1));
    assert_eq!(
        ring.invert(&mut out, &a, &mut scratch).map(drop),
        err(Buffer::Scratch, si, si - 1)
    );
    assert!(unchanged(&out) && unchanged(&scratch));

    let bytes = vec![0xffu8; n];
    for out_len in [w - 1, w + 1] {
        let mut out = nines(out_len);
        assert_eq!(
            ring.load_bytes(&mut out, &bytes),
            err(Buffer::Out, w, out_len)
        );
        assert!(unchanged(&out));
    }
    for len in [n - 1, n + 1] {
        let mut out = nines(w);
        let bytes = vec![0xffu8; len];
        assert_eq!(
            ring.load_bytes(&mut out, &bytes),
            err(Buffer::Bytes, n, len)
        );
        assert!(unchanged(&out));
    }
    for x in [&short, &long] {
        let mut out = vec![7u8; n];
        assert_eq!(ring.store_bytes(&mut out, x), err(Buffer::A, w, x.len()));
        assert!(out.iter().all(|&b| b == 7));
    }
    for len in [n - 1, n + 1] {
        let mut out = vec![7u8; len];
        assert_eq!(ring.store_bytes(&mut out, &a), err(Buffer::Bytes, n, len));
        assert!(out.iter().all(|&b| b == 7));
    }
}

#[test]
fn invert_scratch_is_two_elements_more_and_its_tail_is_untouched() {
    for r in [83, 12323] {
        let ring = Ring::new(r).unwrap();
        let needed = ring.invert_scratch_words();
        assert_eq!(needed, ring.scratch_words() + 2 * ring.words(), "r = {r}");
        let mut a = vec![0u64; ring.words()];
        a[0] = 0b111;
        let mut out = vec![0u64; ring.words()];
        let mut scratch = vec![0x1234u64; needed + 3];
        assert_eq!(ring.invert(&mut out, &a, &mut scratch), Ok(true));
        assert!(scratch[..needed].iter().all(|&x| x == 0), "r = {r}");
        assert!(scratch[needed..].iter().all(|&x| x == 0x1234), "r = {r}");
    }
}

#[test]
fn error_messages() {
    let length = |buffer, expected, actual| {
        Error::BufferLength {
            buffer,
            expected,
            actual,
        }
        .to_string()
    };
    assert_eq!(
        length(Buffer::Out, 2, 3),
        "output buffer has 3 words, expected 2"
    );
    assert_eq!(
        length(Buffer::A, 2, 1),
        "left operand buffer has 1 words, expected 2"
    );
    assert_eq!(
        length(Buffer::B, 2, 1),
        "right operand buffer has 1 words, expected 2"
    );
    assert_eq!(
        length(Buffer::Scratch, 40, 39),
        "scratch buffer has 39 words, expected at least 40"
    );
    assert_eq!(
        Error::InvalidDegree.to_string(),
        "ring degree r must be positive and fit buffer sizes"
    );
    assert_eq!(
        Error::InversionUnsupported.to_string(),
        "inversion needs a prime r for which 2 generates the group mod r"
    );
}

#[test]
fn equal_values_hash_equally() {
    use std::collections::HashSet;

    let rings: HashSet<Ring> = [17, 17, 12323]
        .into_iter()
        .map(|r| Ring::new(r).unwrap())
        .collect();
    assert_eq!(rings.len(), 2);

    let errors: HashSet<Error> = [
        Error::InvalidDegree,
        Error::InvalidDegree,
        Error::InversionUnsupported,
        Error::BufferLength {
            buffer: Buffer::Scratch,
            expected: 40,
            actual: 39,
        },
    ]
    .into_iter()
    .collect();
    assert_eq!(errors.len(), 3);

    let buffers: HashSet<Buffer> = [Buffer::A, Buffer::A, Buffer::B].into_iter().collect();
    assert_eq!(buffers.len(), 2);
}
