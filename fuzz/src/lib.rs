//! Helpers shared by the fuzz targets: reading ring lengths and operands
//! from the fuzzer's input, and references written from the definitions.

use qc_ring::Ring;

/// Largest ring length the targets use: 64 words, past the 28 words where
/// `mul` switches from Karatsuba to Toom-3, and small enough for the
/// reference to keep the fuzzer fast.
pub const MAX_R: usize = 4096;

/// Fill value for buffers that a call must not write.
pub const SENTINEL: u64 = 0xA5A5_A5A5_A5A5_A5A5;

/// Reads values from the fuzzer's input. Past its end, bytes come from a
/// generator seeded by the input, so short inputs still give dense operands.
pub struct Input<'a> {
    data: &'a [u8],
    state: u64,
}

impl<'a> Input<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let state = data.iter().fold(0x9E37_79B9_7F4A_7C15, |s: u64, &b| {
            (s ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3)
        });
        Self { data, state }
    }

    pub fn byte(&mut self) -> u8 {
        if let Some((&b, rest)) = self.data.split_first() {
            self.data = rest;
            b
        } else {
            // xorshift64
            self.state ^= self.state << 13;
            self.state ^= self.state >> 7;
            self.state ^= self.state << 17;
            self.state.to_le_bytes()[0]
        }
    }

    pub fn u16(&mut self) -> u16 {
        u16::from_le_bytes([self.byte(), self.byte()])
    }

    pub fn u64(&mut self) -> u64 {
        u64::from_le_bytes(core::array::from_fn(|_| self.byte()))
    }

    /// A ring with `1 <= r <= MAX_R`.
    pub fn ring(&mut self) -> Ring {
        let r = 1 + usize::from(self.u16()) % MAX_R;
        Ring::new(r).expect("r is in range")
    }

    /// An element of `ring`, padding bits included, so they are usually
    /// set: every function must ignore them.
    pub fn element(&mut self, ring: &Ring) -> Vec<u64> {
        (0..ring.words()).map(|_| self.u64()).collect()
    }
}

/// The padding bits of the last word: those above `x^(r-1)`.
pub fn padding(ring: &Ring) -> u64 {
    match ring.r() % 64 {
        0 => 0,
        bits => !0 << bits,
    }
}

/// `a` with its padding bits cleared.
pub fn masked(ring: &Ring, a: &[u64]) -> Vec<u64> {
    let mut a = a.to_vec();
    a[ring.words() - 1] &= !padding(ring);
    a
}

pub fn bit(a: &[u64], i: usize) -> bool {
    (a[i / 64] >> (i % 64)) & 1 == 1
}

/// `a * b mod (x^r - 1)` from the definition: the schoolbook product, `b`
/// shifted by `i` for every coefficient `i` of `a`, then `x^k = x^(k - r)`
/// for every `k >= r`.
pub fn naive_mul(ring: &Ring, a: &[u64], b: &[u64]) -> Vec<u64> {
    let (r, w) = (ring.r(), ring.words());
    let b = masked(ring, b);
    let mut product = vec![0u64; 2 * w + 1];
    for i in (0..r).filter(|&i| bit(a, i)) {
        let (offset, shift) = (i / 64, i % 64);
        for (k, &word) in b.iter().enumerate() {
            product[offset + k] ^= word << shift;
            if shift != 0 {
                product[offset + k + 1] ^= word >> (64 - shift);
            }
        }
    }
    let mut out = vec![0u64; w];
    for k in (0..2 * r).filter(|&k| bit(&product, k)) {
        let k = if k >= r { k - r } else { k };
        out[k / 64] ^= 1 << (k % 64);
    }
    out
}

/// `a^(2^n) mod (x^r - 1)`: in characteristic 2, squaring `n` times sends
/// coefficient `i` to `i 2^n mod r`. `2^n mod r` comes from
/// square-and-multiply in `u128`, so any `n` works.
pub fn naive_square_n(ring: &Ring, a: &[u64], n: usize) -> Vec<u64> {
    let r = ring.r() as u128;
    let (mut step, mut base, mut e) = (1 % r, 2 % r, n);
    while e > 0 {
        if e & 1 == 1 {
            step = step * base % r;
        }
        base = base * base % r;
        e >>= 1;
    }
    let mut out = vec![0u64; ring.words()];
    for i in (0..ring.r()).filter(|&i| bit(a, i)) {
        let k = usize::try_from(i as u128 * step % r).expect("k < r");
        out[k / 64] ^= 1 << (k % 64);
    }
    out
}

/// The element 1.
pub fn one(ring: &Ring) -> Vec<u64> {
    let mut one = vec![0u64; ring.words()];
    one[0] = 1;
    one
}

/// Whether `r` is a prime for which 2 generates the multiplicative group
/// mod `r`: the ring lengths `Ring::invert` supports.
pub fn invert_supported(r: usize) -> bool {
    if r < 3
        || (2..r)
            .take_while(|d| d * d <= r)
            .any(|d| r.is_multiple_of(d))
    {
        return false;
    }
    let mut x = 1;
    for k in 1..r {
        x = x * 2 % r;
        if x == 1 {
            return k == r - 1;
        }
    }
    false
}

/// Checks that `scratch` holds zeros in its first `used` words and the
/// sentinel after them.
pub fn assert_scratch(scratch: &[u64], used: usize) {
    assert!(scratch[..used].iter().all(|&w| w == 0), "scratch not wiped");
    assert!(
        scratch[used..].iter().all(|&w| w == SENTINEL),
        "scratch written past the prefix"
    );
}
