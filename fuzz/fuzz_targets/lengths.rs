//! Every call with a wrong buffer length returns `Error::BufferLength`
//! naming a wrong buffer, and writes nothing.

#![no_main]

use libfuzzer_sys::fuzz_target;
use qc_ring::{Buffer, Error};
use qc_ring_fuzz::{Input, SENTINEL};

/// A length for a buffer that needs `needed`: usually right, otherwise
/// anything from 0 to `needed + 3`.
fn length(input: &mut Input<'_>, needed: usize) -> usize {
    if input.byte() & 1 == 0 {
        needed
    } else {
        usize::from(input.u16()) % (needed + 4)
    }
}

/// A buffer: its name, length, required length, and whether that length is
/// a minimum (scratch) or exact.
type Arg = (Buffer, usize, usize, bool);

fn wrong(&(_, actual, needed, minimum): &Arg) -> bool {
    if minimum {
        actual < needed
    } else {
        actual != needed
    }
}

/// Checks that a call with a wrong length failed with an error that names
/// one of the wrong buffers.
fn check(result: Result<(), Error>, buffers: &[Arg]) {
    let Err(Error::BufferLength {
        buffer,
        expected,
        actual,
    }) = result
    else {
        panic!("expected a length error for {buffers:?}, got {result:?}");
    };
    assert!(
        buffers
            .iter()
            .any(|b| wrong(b) && *b == (buffer, actual, expected, b.3)),
        "error {buffer:?} {expected} {actual} does not match {buffers:?}"
    );
}

fuzz_target!(|data: &[u8]| {
    let mut input = Input::new(data);
    let ring = input.ring();
    let w = ring.words();
    let op = input.byte() % 7;
    let out_len = length(&mut input, if op == 6 { ring.bytes() } else { w });
    let a_len = length(&mut input, w);
    let b_len = length(&mut input, w);
    let bytes_len = length(&mut input, ring.bytes());
    let scratch_needed = if op == 4 {
        ring.invert_scratch_words()
    } else {
        ring.scratch_words()
    };
    let scratch_len = length(&mut input, scratch_needed);

    let mut out = vec![SENTINEL; out_len];
    let a = vec![SENTINEL; a_len];
    let b = vec![SENTINEL; b_len];
    let mut scratch = vec![SENTINEL; scratch_len];
    let mut out_bytes = vec![0xA5u8; out_len];
    let bytes = vec![0xA5u8; bytes_len];

    let (out_need, bytes_need) = (w, ring.bytes());
    let (result, buffers) = match op {
        0 | 1 => {
            let result = if op == 0 {
                ring.mul(&mut out, &a, &b, &mut scratch)
            } else {
                ring.mul_acc(&mut out, &a, &b, &mut scratch)
            };
            (
                result,
                vec![
                    (Buffer::Out, out_len, out_need, false),
                    (Buffer::A, a_len, w, false),
                    (Buffer::B, b_len, w, false),
                    (Buffer::Scratch, scratch_len, scratch_needed, true),
                ],
            )
        }
        2 | 3 => {
            let result = if op == 2 {
                ring.square(&mut out, &a)
            } else {
                ring.square_n(&mut out, &a, usize::from(input.byte()))
            };
            (
                result,
                vec![
                    (Buffer::Out, out_len, out_need, false),
                    (Buffer::A, a_len, w, false),
                ],
            )
        }
        4 => {
            // An unsupported ring length is also an error; it is not
            // checked here.
            let result = ring.invert(&mut out, &a, &mut scratch).map(|_| ());
            let result = if result == Err(Error::InversionUnsupported) {
                Ok(())
            } else {
                result
            };
            (
                result,
                vec![
                    (Buffer::Out, out_len, out_need, false),
                    (Buffer::A, a_len, w, false),
                    (Buffer::Scratch, scratch_len, scratch_needed, true),
                ],
            )
        }
        5 => (
            ring.load_bytes(&mut out, &bytes),
            vec![
                (Buffer::Out, out_len, out_need, false),
                (Buffer::Bytes, bytes_len, bytes_need, false),
            ],
        ),
        _ => (
            ring.store_bytes(&mut out_bytes, &a),
            vec![
                (Buffer::Bytes, out_len, bytes_need, false),
                (Buffer::A, a_len, w, false),
            ],
        ),
    };

    if buffers.iter().any(wrong) {
        check(result, &buffers);
        assert!(out.iter().all(|&x| x == SENTINEL), "out written on error");
        assert!(
            out_bytes.iter().all(|&x| x == 0xA5),
            "bytes written on error"
        );
        assert!(
            scratch.iter().all(|&x| x == SENTINEL),
            "scratch written on error"
        );
    } else {
        assert_eq!(result, Ok(()), "op {op} failed with right lengths");
    }
});
