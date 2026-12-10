//! Valgrind Memcheck harness for `Ring::mul`.
//!
//! Both operands are marked undefined before each product. Memcheck then
//! reports every conditional branch, conditional move it cannot prove
//! harmless, and memory address that depends on them. The output is marked
//! defined again before it is compared with a reference, so the comparison
//! itself is not reported. Run through `ct/check-memcheck.sh`.

use core::ffi::c_void;
use qc_ring::Ring;

unsafe extern "C" {
    fn qc_ring_secret(p: *mut c_void, len: usize);
    fn qc_ring_public(p: *mut c_void, len: usize);
}

fn secret(words: &mut [u64]) {
    // SAFETY: the pointer and length describe a live, writable slice; the
    // client request only changes Memcheck's shadow state.
    unsafe { qc_ring_secret(words.as_mut_ptr().cast(), size_of_val(words)) }
}

fn public(words: &mut [u64]) {
    // SAFETY: as in `secret`.
    unsafe { qc_ring_public(words.as_mut_ptr().cast(), size_of_val(words)) }
}

/// Bit-by-bit product mod `x^r - 1` with ordinary branches, on public data.
fn reference(r: usize, a: &[u64], b: &[u64]) -> Vec<u64> {
    let bit = |v: &[u64], i: usize| (v[i / 64] >> (i % 64)) & 1 == 1;
    let mut out = vec![0u64; a.len()];
    for i in (0..r).filter(|&i| bit(a, i)) {
        for j in (0..r).filter(|&j| bit(b, j)) {
            let k = (i + j) % r;
            out[k / 64] ^= 1 << (k % 64);
        }
    }
    out
}

fn main() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    // Single word, a partial last word, an exact multiple of 64, several
    // Karatsuba levels, and the HQC-128 length.
    for r in [1, 63, 64, 65, 127, 1000, 4096, 17669] {
        let ring = Ring::new(r).expect("valid r");
        let w = ring.words();
        let mut scratch = vec![0u64; ring.scratch_words()];
        // Dense, all-zero, and sparse second operands.
        let dense: Vec<u64> = (0..w).map(|_| next()).collect();
        let mut sparse = vec![0u64; w];
        for _ in 0..r.min(66) {
            let i = (next() % r as u64) as usize;
            sparse[i / 64] |= 1 << (i % 64);
        }
        for b in [dense, vec![0u64; w], sparse] {
            let mut a: Vec<u64> = (0..w).map(|_| next()).collect();
            let mut b = b;
            let expected = (r <= 4096).then(|| reference(r, &a, &b));
            let mut out = vec![0u64; w];
            secret(&mut a);
            secret(&mut b);
            ring.mul(&mut out, &a, &b, &mut scratch).expect("lengths");
            public(&mut out);
            public(&mut a);
            public(&mut b);
            if let Some(expected) = expected {
                assert_eq!(out, expected, "r = {r}");
            }
        }
        println!("r = {r}: done");
    }
}
