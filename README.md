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

- Multiply (`mul`, `mul_acc`, and `mul_vartime`, `mul_acc_vartime`, whose
  right operand `public_b` must be public), square (`square`, `square_n`),
  invert (`invert`, for BIKE-style `r`), and convert to and from bytes, for
  any `r >= 1` whose buffers fit in memory.
- `no_std`, no allocation. Uses the CPU's carry-less multiply (PCLMULQDQ on
  x86-64, PMULL on AArch64):
  - with no check, in builds that enable it (`-C target-feature=+pclmulqdq`,
    or `aes` on AArch64, the default on Apple targets);
  - detected at run time and cached, in default builds for x86-64 with an
    operating system (not SGX or UEFI) and for 64-bit AArch64 Linux and
    Android, where detection calls `getauxval` and so links the C library.

  Other targets, and `--cfg qc_ring_backend="portable"` on any target, use
  a portable base case. No `unsafe` outside the hardware base case.
- Coefficient `x^i` is bit `i % 64` of word `i / 64`. Padding bits above
  `x^(r-1)` are ignored on input and cleared on output.
- Checked against a naive reference for every `r` up to 300, against
  SageMath (products at 24 ring lengths including those of HQC, squares and
  inverses), and against the BIKE known-answer keys. The crates.io package
  includes the BIKE vectors; the SageMath vectors and their test stay in
  the repository (`cargo test --test sage` in a clone).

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

The [crate documentation][docs-link] shows HQC encryption and BIKE key
generation.

## ⚠️ Security Warning

This crate has not been independently audited. **USE AT YOUR OWN RISK!**

It is designed to run in time independent of operand values, with no
integer multiply or divide instructions. The exception is the right
operand of `mul_vartime` and `mul_acc_vartime`, which must be public.
On the current code (2026-12-11), Valgrind Memcheck finds no operand-dependent
branch or memory address on x86-64 and i686 in the arithmetic operations and the
byte conversions, and BINSEC finds none in the compiled code for Cortex-M3,
RV32I and x86-64 in `mul`, `mul_acc`, `mul_vartime`, `mul_acc_vartime`,
`square`, `square_n` and `invert`, in both cases with the right operand of
`mul_vartime` and `mul_acc_vartime` public. Under QEMU on Cortex-M3 and RV32I,
the products are checked at six ring lengths and `mul_vartime` must take at most
2/3 of the instructions of `mul`. Timing tests on one x86-64 CPU (2026-12-11 and
2026-12-12) detect no leak, with one exception: in the portable build, `invert`
timed an all-zero input differently from random ones at the CPU's normal clock,
and not with turbo off and the P-state limits set to base speed. The likely
cause is the CPU's frequency scaling (the Hertzbleed effect), which
constant-time code does not prevent. Version 0.1.0 timed an all-zero operand
differently from a random one on one AArch64 CPU. On 2026-12-11, 12 CI runs on
shared Apple virtual machines, with a harness that prepares both classes the
same way and on revisions before `mul_vartime`, found no leak in that case,
which is weak evidence. See the crate documentation for what has and has not
been checked before using it on secret data, and [SECURITY.md](SECURITY.md) for
how to report a vulnerability.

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
[coverage-image]: https://codecov.io/gh/QSPARC-Labs/qc-ring/graph/badge.svg
[coverage-link]: https://codecov.io/gh/QSPARC-Labs/qc-ring
[scorecard-image]: https://api.scorecard.dev/projects/github.com/QSPARC-Labs/qc-ring/badge
[scorecard-link]: https://scorecard.dev/viewer/?uri=github.com/QSPARC-Labs/qc-ring
[rustc-image]: https://img.shields.io/badge/rustc-1.85+-blue.svg
[status-image]: https://img.shields.io/badge/status-prototype-orange.svg
[license-image]: https://img.shields.io/badge/license-Apache2.0/MIT-blue.svg
