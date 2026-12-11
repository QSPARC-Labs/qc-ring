//! `load_bytes` and `store_bytes` against the bit layout (coefficient `i` is
//! bit `i % 8` of byte `i / 8`), and the round trip both ways.

#![no_main]

use libfuzzer_sys::fuzz_target;
use qc_ring_fuzz::{Input, bit, masked};

fuzz_target!(|data: &[u8]| {
    let mut input = Input::new(data);
    let ring = input.ring();
    let r = ring.r();

    // Bytes to element: the unused high bits of the last byte are ignored.
    let bytes: Vec<u8> = (0..ring.bytes()).map(|_| input.byte()).collect();
    let mut loaded = input.element(&ring);
    ring.load_bytes(&mut loaded, &bytes)
        .expect("lengths are right");
    for i in 0..ring.words() * 64 {
        let expected = i < r && (bytes[i / 8] >> (i % 8)) & 1 == 1;
        assert_eq!(bit(&loaded, i), expected, "load_bytes, r = {r}, bit {i}");
    }
    let mut stored = vec![0xA5u8; ring.bytes()];
    ring.store_bytes(&mut stored, &loaded)
        .expect("lengths are right");
    let mut expected = bytes.clone();
    if !r.is_multiple_of(8) {
        expected[ring.bytes() - 1] &= (1u8 << (r % 8)) - 1;
    }
    assert_eq!(stored, expected, "bytes round trip, r = {r}");

    // Element to bytes: padding bits are ignored.
    let a = input.element(&ring);
    ring.store_bytes(&mut stored, &a)
        .expect("lengths are right");
    ring.load_bytes(&mut loaded, &stored)
        .expect("lengths are right");
    assert_eq!(loaded, masked(&ring, &a), "element round trip, r = {r}");
});
