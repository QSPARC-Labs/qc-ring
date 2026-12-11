//! `invert`: on supported ring lengths, `a * a^-1 = 1` by the naive product
//! when the result is `Ok(true)`, and `out` is zero when it is `Ok(false)`,
//! which must happen exactly when `a` has even weight or is the all-ones
//! element. On other ring lengths, `InversionUnsupported` and nothing
//! written.

#![no_main]

use std::sync::OnceLock;

use libfuzzer_sys::fuzz_target;
use qc_ring::{Error, Ring};
use qc_ring_fuzz::{
    Input, MAX_R, SENTINEL, assert_scratch, invert_supported, masked, naive_mul, one, padding,
};

/// Supported ring lengths up to `MAX_R`.
fn supported() -> &'static [usize] {
    static LIST: OnceLock<Vec<usize>> = OnceLock::new();
    LIST.get_or_init(|| (1..=MAX_R).filter(|&r| invert_supported(r)).collect())
}

fuzz_target!(|data: &[u8]| {
    let mut input = Input::new(data);
    let choice = input.byte();
    // Mostly supported ring lengths, which take the full path.
    let ring = if choice & 1 == 0 {
        let list = supported();
        Ring::new(list[usize::from(input.u16()) % list.len()]).expect("r is in range")
    } else {
        input.ring()
    };
    let mut a = input.element(&ring);
    match (choice >> 1) & 3 {
        // The all-ones element, which is never invertible.
        1 => a.fill(u64::MAX),
        // x^k, always invertible.
        2 => {
            let k = usize::from(input.u16()) % ring.r();
            a.fill(0);
            a[k / 64] = 1 << (k % 64);
            a[ring.words() - 1] |= input.u64() & padding(&ring);
        }
        _ => {}
    }
    let a_masked = masked(&ring, &a);
    let out_before = input.element(&ring);
    let mut out = out_before.clone();
    let used = ring.invert_scratch_words();
    let mut scratch = vec![SENTINEL; used + usize::from(input.byte() % 4)];

    let result = ring.invert(&mut out, &a, &mut scratch);
    if !invert_supported(ring.r()) {
        assert_eq!(result, Err(Error::InversionUnsupported), "r = {}", ring.r());
        assert_eq!(out, out_before, "out written, r = {}", ring.r());
        assert_scratch(&scratch, 0);
        return;
    }
    let weight: u32 = a_masked.iter().map(|w| w.count_ones()).sum();
    let all_ones = usize::try_from(weight).expect("fits") == ring.r();
    let invertible = weight % 2 == 1 && !all_ones;
    assert_eq!(result, Ok(invertible), "r = {}", ring.r());
    assert_scratch(&scratch, used);
    if invertible {
        assert_eq!(out, masked(&ring, &out), "padding not cleared");
        assert_eq!(
            naive_mul(&ring, &a, &out),
            one(&ring),
            "a * a^-1 != 1, r = {}",
            ring.r()
        );
    } else {
        assert!(
            out.iter().all(|&w| w == 0),
            "out not zero, r = {}",
            ring.r()
        );
    }
});
