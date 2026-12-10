//! dudect-style timing test for `Ring::mul` (statistical evidence, not proof).
//!
//! Two input classes share the same public `a`. Class 0 multiplies by a
//! fixed `b`, class 1 by a fresh random `b`. The mode picks the vectors:
//!
//! - `zero` (the default): fixed all-zero `b`, random dense `b`.
//! - `dense`: fixed random dense `b`, random dense `b`.
//! - `sparse`: fixed random `b` of the given weight (default 66, the HQC-128
//!   secret weight), random `b` of the same weight. This is the case that
//!   matters for HQC and BIKE secrets.
//!
//! Classes are interleaved at random, both prepare their input the same way,
//! and Welch's t statistic is computed on all samples and below several
//! percentile cut-offs.
//!
//! |t| > 4.5 is the dudect threshold for a leak. A cut-off with fewer than
//! [`MIN_PER_CLASS`] samples in either class, or an undefined statistic, is
//! skipped; if every cut-off is skipped the run is inconclusive. A pass shows
//! only that this machine, compiler and sample count detected no leak.
//!
//! Run on an idle machine:
//! `cargo run --release --example ct_timing -- [r] [samples] [mode] [weight]`.
//! Defaults: `r = 1000`, 200,000 samples, `zero`.
//! Exit status: 0 no leak detected, 1 leak suspected, 2 inconclusive.

#![allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::integer_division_remainder_used,
    reason = "statistics on timings and sample counts, which are public"
)]

use qc_ring::Ring;
use std::process::ExitCode;
use std::time::Instant;

/// Samples each class needs below a cut-off for its statistic to count.
const MIN_PER_CLASS: usize = 1000;

/// dudect's threshold on |t|.
const THRESHOLD: f64 = 4.5;

/// Percentile cut-offs, a short version of dudect's cropping of slow outliers.
const CROPS: [f64; 5] = [100.0, 99.0, 90.0, 75.0, 50.0];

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

/// Welch's t, or `None` if either class is too small or the value is not finite.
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
    let t = (mx - my) / (vx / nx + vy / ny).sqrt();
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

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let r: usize = args.next().map_or(1000, |s| s.parse().expect("r"));
    let samples: usize = args.next().map_or(200_000, |s| s.parse().expect("samples"));
    let mode = args.next().unwrap_or_else(|| "zero".into());
    let weight: usize = args.next().map_or(66, |s| s.parse().expect("weight"));

    let ring = Ring::new(r).expect("valid r");
    let w = ring.words();
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let a: Vec<u64> = (0..w).map(|_| rng.next()).collect();
    let fixed: Vec<u64> = match mode.as_str() {
        "zero" => vec![0u64; w],
        "dense" => (0..w).map(|_| rng.next()).collect(),
        "sparse" => sparse(r, weight, &mut rng),
        other => panic!("unknown mode {other}; use zero, dense or sparse"),
    };
    let mut b = vec![0u64; w];
    let mut out = vec![0u64; w];
    let mut scratch = vec![0u64; ring.scratch_words()];

    // Warm up caches and frequency scaling before measuring.
    for _ in 0..1000 {
        ring.mul(&mut out, &a, &fixed, &mut scratch)
            .expect("lengths");
    }

    let mut times: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    for _ in 0..samples {
        let class = (rng.next() & 1) as usize;
        // Both classes run the generator, so input preparation costs the same.
        let fresh: Vec<u64> = if mode == "sparse" {
            sparse(r, weight, &mut rng)
        } else {
            (0..w).map(|_| rng.next()).collect()
        };
        b.copy_from_slice(if class == 0 { &fixed } else { &fresh });
        let start = Instant::now();
        ring.mul(&mut out, &a, &b, &mut scratch).expect("lengths");
        let t = start.elapsed().as_nanos() as f64;
        core::hint::black_box(&out);
        times[class].push(t);
    }

    println!(
        "r = {r}, mode = {mode}, samples = {samples} (class 0: {}, class 1: {})",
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
                "inconclusive: no cut-off gave a usable t (each needs {MIN_PER_CLASS} samples per class and nonzero variance)"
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
