//! Agreement with SageMath's GF(2)[x] arithmetic on frozen vectors.
//!
//! Regenerate with `sage sage/gen_vectors.sage > tests/vectors/sage.txt`.

#![allow(
    clippy::integer_division_remainder_used,
    reason = "test code indexes digits of public test vectors"
)]

use qc_ring::Ring;

const VECTORS: &str = include_str!("vectors/sage.txt");

/// Parses a big-endian hex integer into `words` little-endian words.
fn from_hex(s: &str, words: usize) -> Vec<u64> {
    let mut out = vec![0u64; words];
    let digits: Vec<u64> = s
        .bytes()
        .rev()
        .map(|c| u64::from(char::from(c).to_digit(16).expect("hex digit")))
        .collect();
    for (i, d) in digits.iter().enumerate() {
        out[i / 16] |= d << (4 * (i % 16));
    }
    out
}

#[test]
fn agrees_with_sage() {
    let mut count = 0;
    for line in VECTORS
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let f: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(f.len(), 4, "malformed line: {line}");
        let r: usize = f[0].parse().unwrap();
        let ring = Ring::new(r).unwrap();
        let w = ring.words();
        let (a, b, c) = (from_hex(f[1], w), from_hex(f[2], w), from_hex(f[3], w));
        let mut out = vec![0u64; w];
        let mut scratch = vec![0u64; ring.scratch_words()];
        ring.mul(&mut out, &a, &b, &mut scratch).unwrap();
        assert_eq!(out, c, "r = {r}");
        count += 1;
    }
    // 21 values of r, 6 vectors each: guards against an empty or truncated file.
    assert_eq!(count, 24 * 6);
}
