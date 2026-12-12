//! dudect-style timing test for the operations of `Ring` (statistical
//! evidence, not proof).
//!
//! Each sample runs one operation on a secret input `x`: class 0 on a fixed
//! `x`, class 1 on a fresh random `x`. The operation is the first part of
//! the mode argument, `op:mode`, or `mul` if there is none:
//!
//! - `mul`: `a x` for a fixed public `a`.
//! - `mul_acc`: `out + a x`, with `out` reset to the same public value
//!   before every call.
//! - `mul_vartime` and `mul_acc_vartime`: as `mul` and `mul_acc`, with `x`
//!   as the left operand, which may be secret, and the fixed `a` as the
//!   public right operand.
//! - `square`: `x^2`.
//! - `square_n`: `x^(2^n)` with [`SQUARE_N`] as the public exponent.
//! - `invert`: `x^-1`. Needs an `r` where `invert` is supported, such as the
//!   BIKE length 12323. Its random inputs have odd weight, so that they are
//!   invertible (almost surely); the all-zero input is not invertible.
//!
//! The mode picks the vectors:
//!
//! - `zero` (the default): fixed all-zero `x`, random dense `x`. For
//!   `invert` this also compares a non-invertible input with invertible
//!   ones, so it checks that the flag `invert` returns does not show in
//!   its timing.
//! - `dense`: fixed random dense `x`, random dense `x`.
//! - `sparse`: fixed random `x` of the given weight (default 66, the HQC-128
//!   secret weight), random `x` of the same weight. This is the case that
//!   matters for HQC and BIKE secrets. `invert` needs an odd weight, such
//!   as 71 (BIKE level 1).
//!
//! Two controls check the harness itself, for each operation:
//!
//! - `null`: both classes use the same fixed random `x`, so only the class
//!   label differs. Any leak reported here comes from the harness or the
//!   machine, not from the operation.
//! - `leak`: the `zero` inputs, but an all-zero `x` skips the operation, as
//!   a naive implementation would. The harness must report a leak here; if
//!   it does not, a pass in the other modes means little.
//!
//! Before each timed call the harness can write [`SCRUB_BYTES`] of memory
//! (`scrub` as the fifth argument) to evict as much of the caches as that
//! can, the same way for both classes.
//!
//! On AArch64 CPUs with DIT (Data Independent Timing), the harness sets
//! the DIT bit of the measuring thread explicitly and reads it back: on with
//! `dit` as the sixth argument, off otherwise, so a run without `dit` does
//! not inherit DIT from its parent. With `dit` on a CPU without DIT the run
//! prints [`NO_DIT`] and exits with status 2. Pass `-` as the fifth argument
//! to keep the caches as they are.
//!
//! Classes are interleaved at random. Inputs are prepared in batches of
//! [`BATCH`] before timing, each written into its own table slot in the same
//! way whatever its class, so that both classes reach the timed call through
//! the same memory accesses. Welch's t statistic is computed on all samples and
//! below several percentile cut-offs.
//!
//! |t| > 4.5, the threshold common in leakage assessment, counts as a leak. A
//! cut-off with fewer than [`MIN_PER_CLASS`] samples in either class, or an
//! undefined statistic, is skipped; if every cut-off is skipped the run is
//! inconclusive. A pass shows only that this machine, compiler and sample count
//! detected no leak.
//!
//! Run on an idle machine:
//! `cargo run --release --example ct_timing -- [r] [samples] [[op:]mode] [weight] [scrub|-] [dit]`,
//! for example `ct_timing 12323 20000 invert:sparse 71`.
//! Defaults: `r = 1000`, 200,000 samples, `mul:zero`, weight 66, no scrub,
//! DIT off where the CPU has it.
//! Exit status: 0 no leak detected, 1 leak suspected, 2 inconclusive.

#![allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::integer_division_remainder_used,
    reason = "statistics on timings and sample counts, which are public"
)]

use core::hint::black_box;
use core::time::Duration;
use qc_ring::Ring;
use std::process::ExitCode;
use std::time::Instant;

/// Samples each class needs below a cut-off for its statistic to count.
const MIN_PER_CLASS: usize = 1000;

/// dudect's threshold on |t|.
const THRESHOLD: f64 = 4.5;

/// Percentile cut-offs, a short version of dudect's cropping of slow outliers.
const CROPS: [f64; 5] = [100.0, 99.0, 90.0, 75.0, 50.0];

/// Inputs prepared ahead of timing at a time. Preparing them in the timed
/// loop let the fixed and the fresh input reach the call in different cache
/// states, which a run with `scrub` reported as a leak in a fast operation.
const BATCH: usize = 1000;

/// Bytes written before each timed call in `scrub` runs: larger than the L2
/// cache of most current cores.
const SCRUB_BYTES: usize = 4 << 20;

/// Time spent running the operation before measuring: about 1000 products
/// at `r = 17669` on a current laptop core.
const WARM_UP: Duration = Duration::from_millis(500);

/// The public exponent `n` of `square_n`.
const SQUARE_N: usize = 77;

#[derive(Clone, Copy, PartialEq)]
enum Op {
    Mul,
    MulAcc,
    MulVartime,
    MulAccVartime,
    Square,
    SquareN,
    Invert,
}

impl Op {
    fn parse(name: &str) -> Op {
        match name {
            "mul" => Op::Mul,
            "mul_acc" => Op::MulAcc,
            "mul_vartime" => Op::MulVartime,
            "mul_acc_vartime" => Op::MulAccVartime,
            "square" => Op::Square,
            "square_n" => Op::SquareN,
            "invert" => Op::Invert,
            other => {
                panic!(
                    "unknown operation {other}; use mul, mul_acc, mul_vartime, \
                     mul_acc_vartime, square, square_n or invert"
                )
            }
        }
    }

    /// Runs the operation on the secret input `x`; `a` is the public factor
    /// of the products.
    fn run(self, ring: &Ring, out: &mut [u64], a: &[u64], x: &[u64], scratch: &mut [u64]) {
        match self {
            Op::Mul => ring.mul(out, a, x, scratch),
            Op::MulAcc => ring.mul_acc(out, a, x, scratch),
            Op::MulVartime => ring.mul_vartime(out, x, a, scratch),
            Op::MulAccVartime => ring.mul_acc_vartime(out, x, a, scratch),
            Op::Square => ring.square(out, x),
            Op::SquareN => ring.square_n(out, x, SQUARE_N),
            Op::Invert => ring.invert(out, x, scratch).map(|ok| {
                black_box(ok);
            }),
        }
        .expect("lengths");
    }

    /// The `leak` control: [`Op::run`], but an all-zero `x` skips the work,
    /// as a naive implementation would. The result is still correct (the
    /// all-zero input of `invert` has no inverse and gives zero).
    fn run_leaky(self, ring: &Ring, out: &mut [u64], a: &[u64], x: &[u64], scratch: &mut [u64]) {
        if x.iter().all(|&w| w == 0) {
            if !matches!(self, Op::MulAcc | Op::MulAccVartime) {
                out.fill(0);
            }
            return;
        }
        self.run(ring, out, a, x, scratch);
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64; test data only, never key material.
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// A random vector of `r` bits, of odd weight if `odd`.
fn dense(r: usize, odd: bool, rng: &mut Rng) -> Vec<u64> {
    let mut v: Vec<u64> = (0..r.div_ceil(64)).map(|_| rng.next()).collect();
    if r % 64 != 0 {
        v[r / 64] &= (1 << (r % 64)) - 1;
    }
    if odd && v.iter().map(|x| x.count_ones()).sum::<u32>() % 2 == 0 {
        v[0] ^= 1;
    }
    v
}

/// A random vector of `r` bits with exactly `weight` of them set.
fn sparse(r: usize, weight: usize, rng: &mut Rng) -> Vec<u64> {
    assert!(weight <= r, "weight must be at most r");
    let mut v = vec![0u64; r.div_ceil(64)];
    let mut set = 0;
    while set < weight {
        let i = (rng.next() % r as u64) as usize;
        let bit = 1u64 << (i % 64);
        if v[i / 64] & bit == 0 {
            v[i / 64] |= bit;
            set += 1;
        }
    }
    v
}

#[derive(Debug, PartialEq)]
enum Verdict {
    NoLeakDetected,
    LeakSuspected,
    Inconclusive,
}

/// Welch's t, or `None` if either class is too small or the value is not
/// finite.
fn welch_t(x: &[f64], y: &[f64]) -> Option<f64> {
    if x.len() < MIN_PER_CLASS || y.len() < MIN_PER_CLASS {
        return None;
    }
    let stats = |v: &[f64]| {
        let n = v.len() as f64;
        let mean = v.iter().sum::<f64>() / n;
        let var = v.iter().map(|t| (t - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (mean, var, n)
    };
    let (mx, vx, nx) = stats(x);
    let (my, vy, ny) = stats(y);
    let se = (vx / nx + vy / ny).sqrt();
    if se == 0.0 {
        // Two constant classes: separated if their values differ, else
        // there is nothing to test.
        return (mx != my).then_some(f64::INFINITY.copysign(mx - my));
    }
    let t = (mx - my) / se;
    t.is_finite().then_some(t)
}

/// The t statistic at each cut-off (`None` where skipped) and the verdict.
fn analyze(class0: &[f64], class1: &[f64]) -> (Vec<(f64, Option<f64>)>, Verdict) {
    let mut all: Vec<f64> = class0.iter().chain(class1).copied().collect();
    all.sort_by(f64::total_cmp);
    let mut rows = Vec::new();
    for pct in CROPS {
        let t = if all.is_empty() {
            None
        } else {
            let idx = ((all.len() as f64 * pct / 100.0) as usize).min(all.len() - 1);
            let cut = all[idx];
            let x: Vec<f64> = class0.iter().copied().filter(|&v| v <= cut).collect();
            let y: Vec<f64> = class1.iter().copied().filter(|&v| v <= cut).collect();
            welch_t(&x, &y)
        };
        rows.push((pct, t));
    }
    let usable: Vec<f64> = rows.iter().filter_map(|&(_, t)| t).collect();
    let verdict = if usable.is_empty() {
        Verdict::Inconclusive
    } else if usable.iter().any(|t| t.abs() > THRESHOLD) {
        Verdict::LeakSuspected
    } else {
        Verdict::NoLeakDetected
    };
    (rows, verdict)
}

/// The whole output of a run that asks for DIT on a CPU without it.
const NO_DIT: &str = "inconclusive: DIT requested but not available on this CPU";

/// Sets the DIT bit of this thread to `on` and returns the value read back,
/// or `None` if the CPU lacks DIT.
#[cfg(target_arch = "aarch64")]
#[allow(
    unsafe_code,
    reason = "MSR and MRS of DIT, the only way to set and read it"
)]
fn set_dit(on: bool) -> Option<bool> {
    use core::arch::asm;
    if !std::arch::is_aarch64_feature_detected!("dit") {
        return None;
    }
    let state: u64;
    // SAFETY: `msr DIT, #1` and `msr DIT, #0` only change this thread's
    // timing mode, and `mrs x0, DIT` only reads it into x0; the CPU supports
    // them (checked above). They are written as their encodings so that
    // they assemble for targets whose baseline lacks DIT.
    unsafe {
        if on {
            asm!(".inst 0xd503415f", options(nomem, nostack, preserves_flags));
        } else {
            asm!(".inst 0xd503405f", options(nomem, nostack, preserves_flags));
        }
        asm!(".inst 0xd53b42a0", out("x0") state, options(nomem, nostack, preserves_flags));
    }
    // DIT is bit 24 of the value read.
    Some((state >> 24) & 1 == 1)
}

#[cfg(not(target_arch = "aarch64"))]
fn set_dit(_on: bool) -> Option<bool> {
    None
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let r: usize = args.next().map_or(1000, |s| s.parse().expect("r"));
    let samples: usize = args.next().map_or(200_000, |s| s.parse().expect("samples"));
    let mode_arg = args.next().unwrap_or_else(|| "zero".into());
    let (op_name, mode) = mode_arg.split_once(':').unwrap_or(("mul", &mode_arg));
    let op = Op::parse(op_name);
    let weight: usize = args.next().map_or(66, |s| s.parse().expect("weight"));

    let ring = Ring::new(r).expect("valid r");
    let w = ring.words();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let a: Vec<u64> = (0..w).map(|_| rng.next()).collect();
    // The value `out` holds before each call; only the accumulating
    // products read it.
    let out_init: Vec<u64> = (0..w).map(|_| rng.next()).collect();
    let scrub = args.next().is_some_and(|s| s == "scrub");
    let dit = args.next().is_some_and(|s| s == "dit");
    let dit_state = match set_dit(dit) {
        Some(state) if state == dit => {
            if dit {
                "on"
            } else {
                "off"
            }
        }
        Some(state) => {
            println!("inconclusive: DIT read back as {state} after setting it to {dit}");
            return ExitCode::from(2);
        }
        None if dit => {
            println!("{NO_DIT}");
            return ExitCode::from(2);
        }
        None => "not available",
    };
    let odd = op == Op::Invert;
    assert!(
        !(odd && mode == "sparse" && weight % 2 == 0),
        "invert needs an odd weight, such as 71"
    );
    let fixed: Vec<u64> = match mode {
        "zero" | "leak" => vec![0u64; w],
        "dense" | "null" => dense(r, odd, &mut rng),
        "sparse" => sparse(r, weight, &mut rng),
        other => panic!("unknown mode {other}; use zero, dense, sparse, null or leak"),
    };
    let mut evict = vec![0u8; if scrub { SCRUB_BYTES } else { 0 }];
    let mut x = vec![0u64; w];
    let mut out = vec![0u64; w];
    let mut scratch = vec![0u64; ring.invert_scratch_words()];

    if op == Op::Invert {
        let mut probe = vec![0u64; w];
        let invertible = ring
            .invert(&mut probe, &fixed, &mut scratch)
            .expect("invert needs a supported r, such as 12323");
        // Only the all-zero input of the zero and leak modes may fail.
        assert!(
            invertible || fixed.iter().all(|&v| v == 0),
            "fixed input not invertible"
        );
    }

    // Warm up caches and frequency scaling before measuring.
    let warm_up = Instant::now();
    while warm_up.elapsed() < WARM_UP {
        out.copy_from_slice(&out_init);
        op.run(&ring, &mut out, &a, &fixed, &mut scratch);
    }

    // Classes come from their own generator, so that a class label says
    // nothing about the random input drawn after it.
    let mut class_rng = Rng(0x2545_f491_4f6c_dd1d);
    // Timings are stored in sample order and split by class afterwards, so
    // the measuring loop writes the same memory whatever the class.
    let mut timings = Vec::with_capacity(samples);
    let mut labels = Vec::with_capacity(samples);
    // Inputs are prepared in batches before any of them is timed, as dudect
    // does: every input of a batch, fixed or random, is written into its own
    // slot of one table in the same way, so the classes reach the timed call
    // through the same memory accesses.
    let mut classes = vec![0usize; BATCH];
    let mut table = vec![0u64; BATCH * w];
    let mut done = 0;
    while done < samples {
        let batch = BATCH.min(samples - done);
        for (class, slot) in classes
            .iter_mut()
            .zip(table.chunks_exact_mut(w))
            .take(batch)
        {
            *class = (class_rng.next() & 1) as usize;
            // Both classes run the generator, so preparation costs the same.
            let fresh = if mode == "sparse" {
                sparse(r, weight, &mut rng)
            } else {
                dense(r, odd, &mut rng)
            };
            // In the null control both classes use the fixed input.
            let use_fixed = *class == 0 || mode == "null";
            slot.copy_from_slice(if use_fixed { &fixed } else { &fresh });
        }
        for input in table.chunks_exact(w).take(batch) {
            x.copy_from_slice(input);
            out.copy_from_slice(&out_init);
            if scrub {
                for (i, byte) in evict.iter_mut().enumerate() {
                    *byte = byte.wrapping_add(i as u8);
                }
                black_box(&evict);
            }
            let start = Instant::now();
            if mode == "leak" {
                op.run_leaky(&ring, &mut out, &a, &x, &mut scratch);
            } else {
                op.run(&ring, &mut out, &a, &x, &mut scratch);
            }
            let t = start.elapsed().as_nanos() as f64;
            black_box(&out);
            timings.push(t);
        }
        labels.extend_from_slice(&classes[..batch]);
        done += batch;
    }
    let mut times: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    for (&class, &t) in labels.iter().zip(&timings) {
        times[class].push(t);
    }

    println!(
        "r = {r}, op = {op_name}, mode = {mode}, scrub = {scrub}, dit = {dit_state}, samples = {samples} (class 0: {}, class 1: {})",
        times[0].len(),
        times[1].len()
    );
    let (rows, verdict) = analyze(&times[0], &times[1]);
    for (pct, t) in &rows {
        match t {
            Some(t) => println!("  crop <= p{pct:>3}: t = {t:>7.2}"),
            None => println!("  crop <= p{pct:>3}: skipped (too few samples or undefined)"),
        }
    }
    let worst = rows
        .iter()
        .filter_map(|&(_, t)| t)
        .fold(0.0f64, |m, t| m.max(t.abs()));
    match verdict {
        Verdict::NoLeakDetected => {
            println!("max |t| = {worst:.2}: no leak detected");
            ExitCode::SUCCESS
        }
        Verdict::LeakSuspected => {
            println!("max |t| = {worst:.2}: LEAK SUSPECTED");
            ExitCode::from(1)
        }
        Verdict::Inconclusive => {
            println!(
                "inconclusive: no cut-off gave a usable t (each needs {MIN_PER_CLASS} samples per class, and timings that are not all equal)"
            );
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{MIN_PER_CLASS, Verdict, analyze};

    #[test]
    fn one_sample_is_inconclusive_not_a_pass() {
        // Regression: `ct_timing 65 1` printed NaN for every cut-off and then
        // "no leak detected".
        let (rows, verdict) = analyze(&[100.0], &[]);
        assert!(rows.iter().all(|(_, t)| t.is_none()));
        assert_eq!(verdict, Verdict::Inconclusive);
        assert_eq!(analyze(&[], &[]).1, Verdict::Inconclusive);
    }

    #[test]
    fn constant_timings_are_inconclusive() {
        // Zero variance in both classes makes t undefined, not zero.
        let x = vec![5.0; MIN_PER_CLASS];
        assert_eq!(analyze(&x, &x).1, Verdict::Inconclusive);
    }

    #[test]
    fn distinct_constant_timings_are_flagged() {
        // Zero variance but different values is a complete separation.
        let x = vec![5.0; MIN_PER_CLASS];
        let y = vec![6.0; MIN_PER_CLASS];
        assert_eq!(analyze(&x, &y).1, Verdict::LeakSuspected);
    }

    #[test]
    fn separated_classes_are_flagged() {
        let x: Vec<f64> = (0..MIN_PER_CLASS).map(|i| 100.0 + (i % 7) as f64).collect();
        let y: Vec<f64> = (0..MIN_PER_CLASS).map(|i| 200.0 + (i % 7) as f64).collect();
        assert_eq!(analyze(&x, &y).1, Verdict::LeakSuspected);
    }

    #[test]
    fn identical_distributions_pass() {
        let x: Vec<f64> = (0..2 * MIN_PER_CLASS).map(|i| (i % 13) as f64).collect();
        assert_eq!(analyze(&x, &x).1, Verdict::NoLeakDetected);
    }
}
