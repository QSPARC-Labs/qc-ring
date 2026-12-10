//! Agreement with SageMath's GF(2)[x] arithmetic on frozen vectors.
//!
//! Regenerate with `sage sage/gen_vectors.sage > tests/vectors/sage.txt` and
//! `sage sage/gen_power_vectors.sage > tests/vectors/sage_power.txt`.

#![allow(
    clippy::integer_division_remainder_used,
    reason = "test code indexes digits of public test vectors"
)]

use qc_ring::Ring;

const VECTORS: &str = include_str!("vectors/sage.txt");
const POWER_VECTORS: &str = include_str!("vectors/sage_power.txt");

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

#[test]
fn powers_agree_with_sage() {
    let (mut squares, mut powers, mut inverses) = (0, 0, 0);
    for line in POWER_VECTORS
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let f: Vec<&str> = line.split_whitespace().collect();
        let r: usize = f[1].parse().unwrap();
        let ring = Ring::new(r).unwrap();
        let w = ring.words();
        let mut out = vec![u64::MAX; w];
        match (f[0], f.len()) {
            ("sq", 4) => {
                ring.square(&mut out, &from_hex(f[2], w)).unwrap();
                assert_eq!(out, from_hex(f[3], w), "square, r = {r}");
                squares += 1;
            }
            ("sqn", 5) => {
                let n: usize = f[2].parse().unwrap();
                ring.square_n(&mut out, &from_hex(f[3], w), n).unwrap();
                assert_eq!(out, from_hex(f[4], w), "square_n, r = {r}, n = {n}");
                powers += 1;
            }
            ("inv", 4) => {
                let mut scratch = vec![u64::MAX; ring.invert_scratch_words()];
                let ok = ring
                    .invert(&mut out, &from_hex(f[2], w), &mut scratch)
                    .unwrap();
                if f[3] == "none" {
                    assert!(!ok, "r = {r}: Sage finds no inverse");
                    assert_eq!(out, vec![0; w], "r = {r}: output not cleared");
                } else {
                    assert!(ok, "r = {r}: Sage finds an inverse");
                    assert_eq!(out, from_hex(f[3], w), "invert, r = {r}");
                }
                inverses += 1;
            }
            _ => panic!("malformed line: {line}"),
        }
    }
    // Guards against an empty or truncated file.
    assert_eq!((squares, powers, inverses), (10, 73, 75));
}
