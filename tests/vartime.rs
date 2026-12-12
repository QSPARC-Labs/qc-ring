//! `Ring::mul_vartime` and `Ring::mul_acc_vartime` against `Ring::mul`.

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

/// Random words, padding bits included.
fn random(ring: &Ring, state: &mut u64) -> Vec<u64> {
    (0..ring.words()).map(|_| next(state)).collect()
}

/// `a * b` by `Ring::mul`.
fn mul(ring: &Ring, a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; ring.words()];
    let mut scratch = vec![0u64; ring.scratch_words()];
    ring.mul(&mut out, a, b, &mut scratch).unwrap();
    out
}

/// `a * b` by `Ring::mul_vartime`, from a dirty output and a scratch one
/// word longer than needed. Checks that the scratch prefix is zero on
/// return and the word past it untouched.
fn mul_vartime(ring: &Ring, a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![u64::MAX; ring.words()];
    let needed = ring.scratch_words();
    let mut scratch = vec![0x5555_5555_5555_5555u64; needed + 1];
    ring.mul_vartime(&mut out, a, b, &mut scratch).unwrap();
    assert!(scratch[..needed].iter().all(|&w| w == 0), "scratch wiped");
    assert_eq!(scratch[needed], 0x5555_5555_5555_5555, "tail untouched");
    out
}

/// Operands that stress the edges: zero, one, all ones (padding included),
/// the top coefficient, a sparse vector, and random words.
fn edge_operands(ring: &Ring, state: &mut u64) -> Vec<Vec<u64>> {
    let (r, w) = (ring.r(), ring.words());
    let mut one = vec![0u64; w];
    one[0] = 1;
    let mut top = vec![0u64; w];
    top[(r - 1) / 64] = 1 << ((r - 1) % 64);
    let mut sparse = vec![0u64; w];
    for _ in 0..8 {
        let i = usize::try_from(next(state) % u64::try_from(r).unwrap()).unwrap();
        sparse[i / 64] |= 1 << (i % 64);
    }
    vec![
        vec![0; w],
        one,
        vec![u64::MAX; w],
        top,
        sparse,
        random(ring, state),
    ]
}

#[test]
fn matches_mul_for_every_r_up_to_300() {
    let mut state = 0x0123_4567_89ab_cdef;
    for r in 1..=300 {
        let ring = Ring::new(r).unwrap();
        for _ in 0..3 {
            // Padding bits are random: both must ignore them.
            let a = random(&ring, &mut state);
            let b = random(&ring, &mut state);
            assert_eq!(mul_vartime(&ring, &a, &b), mul(&ring, &a, &b), "r = {r}");
        }
    }
}

#[test]
fn matches_mul_on_edge_operands() {
    let mut state = 0xfeed_face_dead_beef;
    for r in [
        1, 2, 63, 64, 65, 127, 128, 129, 511, 512, 513, 1791, 1793, 4099,
    ] {
        let ring = Ring::new(r).unwrap();
        let ops = edge_operands(&ring, &mut state);
        for a in &ops {
            for b in &ops {
                assert_eq!(mul_vartime(&ring, a, b), mul(&ring, a, b), "r = {r}");
            }
        }
    }
}

#[test]
fn matches_mul_at_hqc_and_bike_lengths() {
    let mut state = 0x9e37_79b9_7f4a_7c15;
    for r in [12323, 17669, 24659, 35851, 40973, 57637] {
        let ring = Ring::new(r).unwrap();
        let ops = edge_operands(&ring, &mut state);
        // Each operand on each side, against a random one.
        let other = random(&ring, &mut state);
        for x in &ops {
            assert_eq!(
                mul_vartime(&ring, x, &other),
                mul(&ring, x, &other),
                "r = {r}"
            );
            assert_eq!(
                mul_vartime(&ring, &other, x),
                mul(&ring, &other, x),
                "r = {r}"
            );
        }
    }
}

#[test]
fn mul_acc_vartime_adds_the_product() {
    let mut state = 0x3c6e_f372_fe94_f82b;
    for r in [1, 65, 300, 1793, 17669] {
        let ring = Ring::new(r).unwrap();
        let (a, b, c) = (
            random(&ring, &mut state),
            random(&ring, &mut state),
            random(&ring, &mut state),
        );
        // out starts as c, padding bits set; they come out cleared.
        let mut out = c.clone();
        let mut scratch = vec![0u64; ring.scratch_words()];
        ring.mul_acc_vartime(&mut out, &a, &b, &mut scratch)
            .unwrap();
        let mut want = mul(&ring, &a, &b);
        let mut c_clean = vec![0u64; ring.words()];
        let mut one = vec![0u64; ring.words()];
        one[0] = 1;
        c_clean.copy_from_slice(&mul(&ring, &c, &one));
        for (w, x) in want.iter_mut().zip(&c_clean) {
            *w ^= x;
        }
        assert_eq!(out, want, "r = {r}");
        assert!(scratch.iter().all(|&w| w == 0), "scratch wiped, r = {r}");
    }
}

#[test]
fn every_buffer_length_is_checked_before_writing() {
    let ring = Ring::new(130).unwrap();
    let (w, s) = (ring.words(), ring.scratch_words());
    let short = |buffer, expected, actual| {
        Err(Error::BufferLength {
            buffer,
            expected,
            actual,
        })
    };
    let nines = |len| vec![9u64; len];
    let unchanged = |v: &[u64]| v.iter().all(|&x| x == 9);
    let (good, long) = (vec![1u64; w], vec![1u64; w + 1]);
    for (out_len, x, y, scratch_len, want) in [
        (w + 1, &good, &good, s, short(Buffer::Out, w, w + 1)),
        (w, &long, &good, s, short(Buffer::A, w, w + 1)),
        (w, &good, &long, s, short(Buffer::B, w, w + 1)),
        (w, &good, &good, s - 1, short(Buffer::Scratch, s, s - 1)),
    ] {
        let (mut out, mut scratch) = (nines(out_len), nines(scratch_len));
        assert_eq!(ring.mul_vartime(&mut out, x, y, &mut scratch), want);
        assert!(
            unchanged(&out) && unchanged(&scratch),
            "mul_vartime {want:?}"
        );
        let (mut out, mut scratch) = (nines(out_len), nines(scratch_len));
        assert_eq!(ring.mul_acc_vartime(&mut out, x, y, &mut scratch), want);
        assert!(
            unchanged(&out) && unchanged(&scratch),
            "mul_acc_vartime {want:?}"
        );
    }
}
