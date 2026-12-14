//! Buffer lengths of every operation, through the public API.
//!
//! Each operation takes buffers of exact lengths, except scratch, which has
//! a minimum. For every operation and every buffer, representative wrong
//! lengths (empty, one short and, except for scratch, one long), the others
//! being right, must give `Error::BufferLength` naming that buffer and both
//! lengths, and leave every buffer the operation writes unchanged. A
//! scratch one word longer than needed is accepted.

use qc_ring::{Buffer, Error, Ring};

/// The operations that check buffer lengths.
#[derive(Clone, Copy, Debug)]
enum Op {
    Mul,
    MulAcc,
    MulVartime,
    MulAccVartime,
    Square,
    /// `square_n` with this `n`.
    SquareN(usize),
    Invert,
    LoadBytes,
    StoreBytes,
}

const OPS: [Op; 10] = [
    Op::Mul,
    Op::MulAcc,
    Op::MulVartime,
    Op::MulAccVartime,
    Op::Square,
    Op::SquareN(3),
    Op::SquareN(5),
    Op::Invert,
    Op::LoadBytes,
    Op::StoreBytes,
];

/// The fills of the inputs, so that a copy of an input into an output shows.
const A_FILL: u64 = 1;
const B_FILL: u64 = 2;
const BYTES_IN_FILL: u8 = 1;
/// The fills of the buffers an operation writes, so that a write shows.
const OUT_FILL: u64 = 7;
const SCRATCH_FILL: u64 = 9;
const BYTES_OUT_FILL: u8 = 7;

impl Op {
    /// The buffers `self` takes, each with the length it needs (for
    /// scratch, the minimum).
    fn buffers(self, ring: &Ring) -> Vec<(Buffer, usize)> {
        let w = ring.words();
        match self {
            Op::Mul | Op::MulAcc | Op::MulVartime | Op::MulAccVartime => vec![
                (Buffer::Out, w),
                (Buffer::A, w),
                (Buffer::B, w),
                (Buffer::Scratch, ring.scratch_words()),
            ],
            Op::Square | Op::SquareN(_) => vec![(Buffer::Out, w), (Buffer::A, w)],
            Op::Invert => vec![
                (Buffer::Out, w),
                (Buffer::A, w),
                (Buffer::Scratch, ring.invert_scratch_words()),
            ],
            Op::LoadBytes => vec![(Buffer::Out, w), (Buffer::Bytes, ring.bytes())],
            Op::StoreBytes => vec![(Buffer::Bytes, ring.bytes()), (Buffer::A, w)],
        }
    }

    /// Runs `self` on `ring` with buffers of the right lengths, except for
    /// the buffer in `wrong`, if any, which gets the length given there.
    /// Returns the result and whether every buffer the operation writes
    /// still holds its fill.
    fn run(self, ring: &Ring, wrong: Option<(Buffer, usize)>) -> (Result<(), Error>, bool) {
        let len = |buffer: Buffer| match wrong {
            Some((b, len)) if b == buffer => len,
            _ => self
                .buffers(ring)
                .into_iter()
                .find(|&(b, _)| b == buffer)
                .map_or(0, |(_, len)| len),
        };
        let words = |buffer, fill| vec![fill; len(buffer)];
        let mut out = words(Buffer::Out, OUT_FILL);
        let a = words(Buffer::A, A_FILL);
        let b = words(Buffer::B, B_FILL);
        let mut scratch = words(Buffer::Scratch, SCRATCH_FILL);
        // The byte string is the input of `load_bytes` and the output of
        // `store_bytes`.
        let bytes_fill = match self {
            Op::StoreBytes => BYTES_OUT_FILL,
            _ => BYTES_IN_FILL,
        };
        let mut bytes = vec![bytes_fill; len(Buffer::Bytes)];
        let result = match self {
            Op::Mul => ring.mul(&mut out, &a, &b, &mut scratch),
            Op::MulAcc => ring.mul_acc(&mut out, &a, &b, &mut scratch),
            Op::MulVartime => ring.mul_vartime(&mut out, &a, &b, &mut scratch),
            Op::MulAccVartime => ring.mul_acc_vartime(&mut out, &a, &b, &mut scratch),
            Op::Square => ring.square(&mut out, &a),
            Op::SquareN(n) => ring.square_n(&mut out, &a, n),
            Op::Invert => ring.invert(&mut out, &a, &mut scratch).map(drop),
            Op::LoadBytes => ring.load_bytes(&mut out, &bytes),
            Op::StoreBytes => ring.store_bytes(&mut bytes, &a),
        };
        let unchanged = out.iter().all(|&x| x == OUT_FILL)
            && scratch.iter().all(|&x| x == SCRATCH_FILL)
            && bytes.iter().all(|&x| x == bytes_fill);
        (result, unchanged)
    }

    /// Whether `self` is defined on `ring`: inversion needs an `r` for
    /// which it is supported, here 83.
    fn runs_on(self, ring: &Ring) -> bool {
        !matches!(self, Op::Invert) || ring.r() == 83
    }
}

/// Ring lengths of one, two and three words, with and without padding.
/// `r = 83` supports inversion.
const LENGTHS: [usize; 5] = [1, 64, 83, 100, 130];

#[test]
fn every_wrong_length_is_refused_without_writing() {
    for r in LENGTHS {
        let ring = Ring::new(r).unwrap();
        for op in OPS.into_iter().filter(|op| op.runs_on(&ring)) {
            for (buffer, needed) in op.buffers(&ring) {
                let mut wrong = vec![0, needed - 1];
                if buffer != Buffer::Scratch {
                    wrong.push(needed + 1);
                }
                // At r = 1 the short buffer is the empty one.
                wrong.dedup();
                for actual in wrong {
                    let (result, unchanged) = op.run(&ring, Some((buffer, actual)));
                    let want = Err(Error::BufferLength {
                        buffer,
                        expected: needed,
                        actual,
                    });
                    assert_eq!(result, want, "r = {r}, {op:?}");
                    assert!(unchanged, "r = {r}, {op:?}, {buffer:?} of {actual}");
                }
            }
        }
    }
}

/// The right lengths and a scratch longer than needed are accepted, so the
/// errors above come from the wrong length alone.
#[test]
fn right_lengths_and_longer_scratch_are_accepted() {
    for r in LENGTHS {
        let ring = Ring::new(r).unwrap();
        for op in OPS.into_iter().filter(|op| op.runs_on(&ring)) {
            assert_eq!(op.run(&ring, None).0, Ok(()), "r = {r}, {op:?}");
            for (buffer, needed) in op.buffers(&ring) {
                if buffer == Buffer::Scratch {
                    let longer = Some((buffer, needed + 1));
                    assert_eq!(op.run(&ring, longer).0, Ok(()), "r = {r}, {op:?}");
                }
            }
        }
    }
}
