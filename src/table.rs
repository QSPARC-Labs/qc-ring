//! Base case of the product when the right operand is public: the base case
//! of `Ring::mul_vartime` and `Ring::mul_acc_vartime` wherever the portable
//! base case would run, that is, in builds and on CPUs without the
//! carry-less multiply.
//!
//! The left operand `a` may be secret; the right operand `b` must be public.
//! The base case builds a table of the 16 products `i(x) a` for the
//! polynomials `i` of degree below 4, then reads `b` four bits at a time
//! and adds the row those bits select (the comb method with a window of 4
//! bits). Memory addresses depend on the bits of `b`, which is why `b` must
//! be public. `a` only flows through XOR and shifts by public amounts into
//! the table rows and the product, so no branch or address depends on it.
//!
//! The recursion above keeps the roles apart: every level splits and sums
//! each operand on its own, so the pieces of `b` that reach this base case
//! are sums of words of `b`, and public, and those of `a` are secret.
//!
//! On 32-bit targets the limbs are 32-bit words, so that no 64-bit shift has
//! to be emulated, as in the portable base case.

use crate::karatsuba::{BASE_WORDS, BaseCase, Portable};
use core::cell::Cell;
use zeroize::Zeroize;

/// The word the base case computes on, the target's native word, and the
/// number of them in a 64-bit word.
#[cfg(target_pointer_width = "64")]
type Limb = u64;
#[cfg(target_pointer_width = "64")]
const PER_WORD: usize = 1;
#[cfg(not(target_pointer_width = "64"))]
type Limb = u32;
#[cfg(not(target_pointer_width = "64"))]
const PER_WORD: usize = 2;
const _: () = assert!(PER_WORD * size_of::<Limb>() == size_of::<u64>());

/// Bits per limb.
const LIMB_BITS: u32 = Limb::BITS;

/// Windows of 4 bits per limb.
const WINDOWS: u32 = LIMB_BITS >> 2;

/// The limbs of a word, least significant first.
#[cfg(target_pointer_width = "64")]
fn limbs(x: u64) -> [Limb; PER_WORD] {
    [x]
}

/// The limbs of a word, least significant first.
#[cfg(not(target_pointer_width = "64"))]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "truncation splits a 64-bit word into its two halves"
)]
fn limbs(x: u64) -> [Limb; PER_WORD] {
    [x as u32, (x >> 32) as u32]
}

/// The word made of `PER_WORD` limbs, least significant first.
#[cfg(target_pointer_width = "64")]
fn word(l: &[Limb]) -> u64 {
    l[0]
}

/// The word made of `PER_WORD` limbs, least significant first.
#[cfg(not(target_pointer_width = "64"))]
fn word(l: &[Limb]) -> u64 {
    u64::from(l[0]) | (u64::from(l[1]) << 32)
}

/// Limbs in an operand of [`BASE_WORDS`] words.
const LIMBS: usize = BASE_WORDS * PER_WORD;

/// Limbs in a row of the table: a product `i(x) a` has up to three bits more
/// than `a`.
const ROW: usize = LIMBS + 1;

/// The table of the base case with a public right operand, shared by every
/// base-case call of one product.
///
/// Row `i` holds `i(x) a` for the current piece `a` of the secret operand,
/// where bit `k` of `i` is the coefficient of `x^k`; each call overwrites
/// the rows it uses. The limbs are [`Cell`]s so that the base case can be
/// a shared reference, which is `Copy` like the other base cases, and the
/// recursion passes it by value as it does [`Portable`]. The rows hold products
/// of the secret operand, so dropping the table wipes it, on every path out
/// of its owner's frame, a panic that unwinds included.
#[derive(Debug)]
pub(crate) struct PublicTable {
    rows: [[Cell<Limb>; ROW]; 16],
}

impl PublicTable {
    /// An all-zero table.
    pub(crate) fn new() -> Self {
        Self {
            rows: core::array::from_fn(|_| core::array::from_fn(|_| Cell::new(0))),
        }
    }

    /// Writes `a * b` into `out` for operands of exactly `N` words.
    #[inline(never)]
    fn mul_n<const N: usize>(&self, out: &mut [u64], a: &[u64], b: &[u64], last: u64) {
        debug_assert!(N <= BASE_WORDS && a.len() == N && b.len() == N && out.len() == 2 * N);
        #[cfg(test)]
        tests::TABLE_CALLS.set(tests::TABLE_CALLS.get() + 1);
        let m = N * PER_WORD;
        // The limbs of `a`, with a zero limb above them, and of `b`.
        let mut al: [Limb; ROW] = [0; ROW];
        let mut bl: [Limb; LIMBS] = [0; LIMBS];
        for i in 0..N {
            let mask = if i == N - 1 { last } else { u64::MAX };
            al[i * PER_WORD..][..PER_WORD].copy_from_slice(&limbs(a[i] & mask));
            bl[i * PER_WORD..][..PER_WORD].copy_from_slice(&limbs(b[i] & mask));
        }

        // Row 0 stays zero. Row 2i is row i times x, and row 2i + 1 adds a.
        let rows = &self.rows;
        for w in 0..=m {
            rows[1][w].set(al[w]);
        }
        for i in 1..8 {
            let mut carry = 0;
            for w in 0..=m {
                let x = rows[i][w].get();
                let even = (x << 1) | carry;
                carry = x >> (LIMB_BITS - 1);
                rows[2 * i][w].set(even);
                rows[2 * i + 1][w].set(even ^ al[w]);
            }
        }

        // Horner's rule over the windows, from the top: multiply the sum by
        // x^4, then add the row picked by window k of each limb of b at that
        // limb's position. The product has fewer than 2m limbs of bits, so
        // nothing is shifted out of the top limb.
        let mut acc: [Limb; 2 * LIMBS] = [0; 2 * LIMBS];
        for k in (0..WINDOWS).rev() {
            if k + 1 < WINDOWS {
                for t in (1..2 * m).rev() {
                    acc[t] = (acc[t] << 4) | (acc[t - 1] >> (LIMB_BITS - 4));
                }
                acc[0] <<= 4;
            }
            // The row index, and so the address, depends only on b, which
            // is public.
            #[allow(clippy::as_conversions, reason = "a 4-bit value")]
            let pick = |j: usize| &rows[((bl[j] >> (4 * k)) & 15) as usize];
            // Two rows at a time, added at an even limb: one row at a time,
            // the compiler vectorized the additions at odd offsets too, and
            // each load overlapped two earlier stores, which made the 8-word
            // base case several times slower on x86-64 in an earlier
            // measurement (not repeated on this code).
            let mut j = 0;
            while j + 1 < m {
                let (r0, r1) = (pick(j), pick(j + 1));
                acc[j] ^= r0[0].get();
                for w in 1..=m {
                    acc[j + w] ^= r0[w].get() ^ r1[w - 1].get();
                }
                acc[j + m + 1] ^= r1[m].get();
                j += 2;
            }
            // The last row when m is odd. A loop of at most one pass
            // rather than an `if`, so that the instantiation with odd m
            // runs every line of this function and the coverage check of
            // CI, which counts each generic function by its best
            // instantiation, sees them all.
            for j in j..m {
                let r0 = pick(j);
                for w in 0..=m {
                    acc[j + w] ^= r0[w].get();
                }
            }
        }
        for i in 0..2 * N {
            out[i] = word(&acc[i * PER_WORD..][..PER_WORD]);
        }
        // The limbs of a and the product are derived from a, which may be
        // secret; b is public. The table is wiped when it is dropped. Copies the
        // compiler spills to the stack are not wiped.
        al.zeroize();
        acc.zeroize();
    }
}

impl PublicTable {
    /// Zeroes the table. The loop and its stores do not depend on the
    /// contents.
    fn wipe(&mut self) {
        #[cfg(test)]
        tests::WIPES.set(tests::WIPES.get() + 1);
        for limb in self.rows.as_flattened_mut() {
            limb.get_mut().zeroize();
        }
    }
}

impl Drop for PublicTable {
    fn drop(&mut self) {
        self.wipe();
    }
}

// The scratch sizes of the product are computed for the portable base
// case, so this one must stop the recursion at the same length.
const _: () = assert!(<&PublicTable as BaseCase>::WORDS == <Portable as BaseCase>::WORDS);

impl BaseCase for &PublicTable {
    const WORDS: usize = BASE_WORDS;

    #[inline(always)]
    fn mul(self, out: &mut [u64], a: &[u64], b: &[u64], last: u64) {
        // The guards keep sizes above `BASE_WORDS` from being compiled.
        match a.len() {
            1 => self.mul_n::<1>(out, a, b, last),
            2 => self.mul_n::<2>(out, a, b, last),
            3 => self.mul_n::<3>(out, a, b, last),
            4 if BASE_WORDS >= 4 => self.mul_n::<4>(out, a, b, last),
            5 if BASE_WORDS >= 5 => self.mul_n::<5>(out, a, b, last),
            6 if BASE_WORDS >= 6 => self.mul_n::<6>(out, a, b, last),
            7 if BASE_WORDS >= 7 => self.mul_n::<7>(out, a, b, last),
            8 if BASE_WORDS >= 8 => self.mul_n::<8>(out, a, b, last),
            _ => unreachable!("PublicTable: operands longer than BASE_WORDS"),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    extern crate alloc;
    extern crate std;
    use super::PublicTable;
    use crate::karatsuba::{BASE_WORDS, BaseCase, tests as karatsuba_tests};
    use crate::toom;
    use alloc::{vec, vec::Vec};
    use core::cell::Cell;

    std::thread_local! {
        /// Calls of the table base case on this thread, counted in test
        /// builds.
        pub(crate) static TABLE_CALLS: Cell<usize> = const { Cell::new(0) };
        /// Wipes of a table on this thread, counted in test builds.
        pub(crate) static WIPES: Cell<usize> = const { Cell::new(0) };
    }

    fn next(state: &mut u64) -> u64 {
        // xorshift64*, deterministic test data only.
        let mut x = *state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Bit-by-bit product with ordinary branches, for testing only.
    #[allow(
        clippy::integer_division_remainder_used,
        reason = "bit indices in a test oracle are public"
    )]
    fn reference(a: &[u64], b: &[u64]) -> Vec<u64> {
        let mut out = vec![0u64; a.len() + b.len()];
        for i in 0..64 * a.len() {
            if (a[i / 64] >> (i % 64)) & 1 == 1 {
                for j in 0..64 * b.len() {
                    let bit = (b[j / 64] >> (j % 64)) & 1;
                    out[(i + j) / 64] ^= bit << ((i + j) % 64);
                }
            }
        }
        out
    }

    fn masked(x: &[u64], last: u64) -> Vec<u64> {
        let mut x = x.to_vec();
        let n = x.len();
        x[n - 1] &= last;
        x
    }

    #[test]
    fn base_case_matches_reference() {
        let mut state = 0x0123_4567_89ab_cdef;
        let mut edges = vec![0, 1, 1 << 63, u64::MAX, 0x8000_0000_0000_0001];
        edges.extend((0..3).map(|_| next(&mut state)));
        // One table for every call, so that each call starts from the rows
        // of the one before, as in a product, and longer calls come both
        // before and after shorter ones.
        let mut table = PublicTable::new();
        for n in (1..=BASE_WORDS).chain((1..=BASE_WORDS).rev()) {
            for &e in &edges {
                for pos in 0..n {
                    let mut a: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
                    let mut b: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
                    a[pos] = e;
                    b[n - 1 - pos] = e;
                    for last in [u64::MAX, 0, (1 << 37) - 1] {
                        let mut got = vec![u64::MAX; 2 * n];
                        (&table).mul(&mut got, &a, &b, last);
                        let want = reference(&masked(&a, last), &masked(&b, last));
                        assert_eq!(got, want, "n = {n}, last = {last:#x}");
                    }
                }
            }
            let ones = vec![u64::MAX; n];
            let mut got = vec![0; 2 * n];
            (&table).mul(&mut got, &ones, &ones, u64::MAX);
            assert_eq!(got, reference(&ones, &ones), "all ones, n = {n}");
        }
        table.wipe();
        assert!(table.rows.as_flattened().iter().all(|c| c.get() == 0));
    }

    /// The recursion never passes more than `BASE_WORDS` words, and the
    /// dispatch refuses them rather than reading past its arrays.
    #[test]
    #[should_panic(expected = "PublicTable: operands longer than BASE_WORDS")]
    fn longer_operands_are_refused() {
        let n = BASE_WORDS + 1;
        let mut out = vec![0u64; 2 * n];
        (&PublicTable::new()).mul(&mut out, &vec![1; n], &vec![1; n], u64::MAX);
    }

    /// Karatsuba over this base case matches the reference, as over the
    /// others, with the scratch sizes of the portable base case.
    #[test]
    fn karatsuba_over_table_matches_reference() {
        let table = PublicTable::new();
        karatsuba_tests::check_mul(&table);
        karatsuba_tests::check_pieces(&table);
        karatsuba_tests::check_scratch_sizes::<&PublicTable>();
    }

    /// Toom-3 over this base case, as `mul_vartime` runs it where the
    /// portable base case would run, gives the same pieces as over the
    /// portable base case, and runs this base case and not the other.
    #[test]
    fn toom_over_table_matches_portable() {
        let mut state = 0x9e37_79b9_7f4a_7c15;
        for n in [1, 8, 9, 16, 17, 27, 28, 29, 83, 85, 193, 277, 386, 561] {
            let a: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
            let b: Vec<u64> = (0..n).map(|_| next(&mut state)).collect();
            for last in [u64::MAX, (1 << 37) - 1] {
                let mut want = vec![0u64; 2 * n];
                let mut got = vec![0u64; 2 * n];
                let mut scratch = vec![u64::MAX; toom::pieces_scratch_words(n).unwrap()];
                fn add(sum: &mut [u64], offset: usize, piece: &[u64]) {
                    for (g, p) in sum[offset..].iter_mut().zip(piece) {
                        *g ^= p;
                    }
                }
                let before = TABLE_CALLS.get();
                toom::mul_pieces(&a, &b, last, &mut scratch, |o, p| add(&mut want, o, p));
                assert_eq!(TABLE_CALLS.get(), before, "mul_pieces ran the table");
                toom::mul_pieces_vartime(&a, &b, last, &mut scratch, |o, p| add(&mut got, o, p));
                assert!(
                    TABLE_CALLS.get() > before,
                    "mul_pieces_vartime skipped the table"
                );
                assert_eq!(got, want, "n = {n}, last = {last:#x}");
            }
        }
    }

    /// The table is wiped when it goes out of scope, also when a panic
    /// unwinds through the product that owns it.
    #[test]
    fn table_is_wiped_on_return_and_on_unwind() {
        let (a, b) = (
            [0x0123_4567_89ab_cdef_u64; 9],
            [0xfedc_ba98_7654_3210_u64; 9],
        );
        let mut scratch = vec![0u64; toom::pieces_scratch_words(9).unwrap()];
        let before = WIPES.get();
        toom::mul_pieces_vartime(&a, &b, u64::MAX, &mut scratch, |_, _| {});
        assert_eq!(WIPES.get(), before + 1, "no wipe on return");

        let unwound = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
            toom::mul_pieces_vartime(&a, &b, u64::MAX, &mut scratch, |_, _| {
                panic!("unwinding out of the product")
            });
        }));
        assert!(unwound.is_err());
        assert_eq!(WIPES.get(), before + 2, "no wipe on unwind");
    }
}
