# qc-ring

[![crate][crate-image]][crate-link]
[![Docs][docs-image]][docs-link]
[![Coverage][coverage-image]][coverage-link]
[![OpenSSF Scorecard][scorecard-image]][scorecard-link]
![Rust Version][rustc-image]
![Status][status-image]
![Apache2/MIT licensed][license-image]

Constant-time, allocation-free arithmetic in GF(2)[x]/(x^r - 1), the ring
behind quasi-cyclic code-based cryptography such as HQC and BIKE.

## About

- Multiply (`mul`, `mul_acc`, and `mul_vartime`, `mul_acc_vartime` for a
  public right operand), square and convert to and from bytes for any
  `r >= 1` whose buffers fit in memory; invert for prime `r` with 2
  primitive mod `r`, as in BIKE.
- `no_std`, no allocation. Uses the CPU's carry-less multiply (PCLMULQDQ
  on x86-64, PMULL on AArch64) when the build enables it or run-time
  detection finds it on supported targets, otherwise a portable base
  case. In the library, only the hardware base case uses `unsafe`.
- Tested against a naive reference, SageMath and the BIKE known-answer
  keys.

```rust
use qc_ring::Ring;

const RING: Ring = match Ring::new(65) {
    Ok(ring) => ring,
    Err(_) => panic!("r = 65 is valid"),
};
let mut out = [0u64; RING.words()];
let mut scratch = [0u64; RING.scratch_words()];
// x^64 * x = x^65 = 1 in this ring.
RING.mul(&mut out, &[0, 1], &[2, 0], &mut scratch).expect("lengths match");
assert_eq!(out, [1, 0]);
```

The [crate documentation][docs-link] covers the bit layout, the backends,
and HQC and BIKE examples.

## ⚠️ Security Warning

This crate has not been independently audited. **USE AT YOUR OWN RISK!**

It is designed to run in time independent of operand values, except for
the right operand of `mul_vartime` and `mul_acc_vartime`, which must be
public. Timing tests found two differences for all-zero inputs: `invert`
in the portable build on one x86-64 CPU at its normal clock, likely from
frequency scaling, which constant-time code does not prevent, and
version 0.1.0 on one AArch64 CPU. The [constant-time record][ct-link]
lists what has and has not been checked; read it before using the crate
on secret data. See [SECURITY.md](SECURITY.md) to report a vulnerability.

## Minimum Supported Rust Version

Rust **1.85** or higher.

## License

Licensed under either of

- [Apache License, Version 2.0](LICENSE-APACHE)
- [MIT license](LICENSE-MIT)

at your option.

## Contribution

See [CONTRIBUTING.md] for how to report problems and what a pull request
needs.

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in the work by you, as defined in the Apache-2.0
license, shall be dual licensed as above, without any additional terms or
conditions.

[CONTRIBUTING.md]: https://github.com/QSPARC-Labs/qc-ring/blob/main/CONTRIBUTING.md

[//]: # (badges)

[crate-image]: https://img.shields.io/crates/v/qc-ring.svg
[crate-link]: https://crates.io/crates/qc-ring
[docs-image]: https://docs.rs/qc-ring/badge.svg
[docs-link]: https://docs.rs/qc-ring/
[ct-link]: https://github.com/QSPARC-Labs/qc-ring/blob/main/docs/constant-time.md
[coverage-image]: https://codecov.io/gh/QSPARC-Labs/qc-ring/graph/badge.svg
[coverage-link]: https://codecov.io/gh/QSPARC-Labs/qc-ring
[scorecard-image]: https://api.scorecard.dev/projects/github.com/QSPARC-Labs/qc-ring/badge
[scorecard-link]: https://scorecard.dev/viewer/?uri=github.com/QSPARC-Labs/qc-ring
[rustc-image]: https://img.shields.io/badge/rustc-1.85+-blue.svg
[status-image]: https://img.shields.io/badge/status-prototype-orange.svg
[license-image]: https://img.shields.io/badge/license-Apache2.0/MIT-blue.svg
