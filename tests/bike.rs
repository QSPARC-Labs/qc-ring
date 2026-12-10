//! BIKE key generation: the public key is h = h1 * h0^-1. Checked on
//! known-answer keys from the BIKE Round 4 submission; see the header of
//! `tests/vectors/bike.txt` for the source.

#![allow(
    clippy::integer_division_remainder_used,
    reason = "test code indexes bits of public test vectors"
)]

use qc_ring::Ring;

const VECTORS: &str = include_str!("vectors/bike.txt");

/// Bytes of an element with the bits at comma-separated `indices` set.
fn from_indices(ring: &Ring, indices: &str) -> Vec<u8> {
    let mut out = vec![0u8; ring.bytes()];
    for i in indices.split(',') {
        let i: usize = i.parse().unwrap();
        assert!(i < ring.r());
        out[i / 8] |= 1 << (i % 8);
    }
    out
}

fn from_hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex byte"))
        .collect()
}

#[test]
fn reproduces_bike_public_keys() {
    let mut count = 0;
    for line in VECTORS
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let f: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(f.len(), 5, "malformed line: {line}");
        let r: usize = f[0].parse().unwrap();
        let ring = Ring::new(r).unwrap();
        let w = ring.words();
        let (h0_bytes, h1_bytes) = (from_indices(&ring, f[2]), from_indices(&ring, f[3]));
        let (mut h0, mut h1) = (vec![0u64; w], vec![0u64; w]);
        ring.load_bytes(&mut h0, &h0_bytes).unwrap();
        ring.load_bytes(&mut h1, &h1_bytes).unwrap();
        let pk = from_hex(f[4]);
        assert_eq!(pk.len(), ring.bytes(), "r = {r}, count = {}", f[1]);

        let mut scratch = vec![0u64; ring.invert_scratch_words()];
        let mut h0_inv = vec![0u64; w];
        assert_eq!(ring.invert(&mut h0_inv, &h0, &mut scratch), Ok(true));
        let mut h = vec![0u64; w];
        ring.mul(&mut h, &h1, &h0_inv, &mut scratch).unwrap();
        let mut bytes = vec![0u8; ring.bytes()];
        ring.store_bytes(&mut bytes, &h).unwrap();
        assert_eq!(bytes, pk, "r = {r}, count = {}", f[1]);
        count += 1;
    }
    // 3 levels, 3 keys each: guards against an empty or truncated file.
    assert_eq!(count, 3 * 3);
}
