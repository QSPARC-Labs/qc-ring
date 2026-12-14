//! The generator of deterministic test data for the unit tests. The
//! integration tests have the same one in `tests/common/mod.rs`.

/// Advances `state` by xorshift64* and returns the next output. For test
/// data only, never key material.
pub(crate) fn next(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_f491_4f6c_dd1d)
}
