# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## 0.1.3 (2026-12-15)
### Added
- A dot product example for `Ring::mul_acc` that reuses one scratch
  buffer for every call.
- A table in the crate documentation for choosing between
  `mul`, `mul_acc`, `mul_vartime` and `mul_acc_vartime`.

### Changed
- The crates.io package omits the SageMath test harness and its two
  vector files. The full test suite runs from the repository, as
  CONTRIBUTING.md says.
- The crate docs and README say that the library, rather than the crate,
  has no `unsafe` code outside the hardware base case: the AArch64 timing
  example has one `unsafe` block. The crate docs add that the library has
  none at all with `--cfg qc_ring_backend="portable"`.
- `Error` and `Buffer` are defined in a private `error` module and
  re-exported from the crate root, so import paths are unchanged.
  `core::any::type_name` now reports `qc_ring::error::Error` and
  `qc_ring::error::Buffer`.
- The front page of the crate documentation is shorter. The full
  constant-time record and the implementation notes moved to
  `docs/constant-time.md` and `docs/implementation.md`, which the package
  includes, and the HQC and BIKE examples to `Ring::mul_acc_vartime` and
  `Ring::invert`. The README is shorter too.
- The docs of the carry-less multiply base case state that it takes 1 to
  20 words per operand, and that it needs an environment that allows
  SIMD instructions and saves their registers, which in a kernel or other
  bare-metal code is up to the caller.

## 0.1.2 (2026-12-12)
### Added
- Run-time selection of the carry-less multiply base case, through the
  `cpufeatures` crate, so that default builds use it on CPUs that have it:
  on x86-64 with an operating system and on 64-bit AArch64 Linux and
  Android. Builds that enable the target feature keep the compile-time
  selection, with no check. `--cfg qc_ring_backend="portable"` forces the
  portable base case on every CPU ([#31]).
- A base case on the carry-less multiply instruction, used when the build
  enables it: PCLMULQDQ on x86-64 (`-C target-feature=+pclmulqdq` or a
  `-C target-cpu` that has it) and PMULL on AArch64 (the `aes` target
  feature, on by default for `aarch64-apple-darwin`). On x86-64, `mul` is
  about 31 to 39 times faster and `invert` 16 to 21 times. This base case
  is the crate's only `unsafe` code ([#22]).
- HQC and BIKE examples in the crate docs ([#22]).
- `Hash` for `Ring`, `Error` and `Buffer` ([#32]).
- `Ring::mul_vartime` and `Ring::mul_acc_vartime`, for products whose right
  operand is public, as every product in HQC has. Where the portable base
  case would run, their base case reads a table at addresses that depend on
  that operand: about 5 times faster than `mul` on x86-64. Where the
  carry-less multiply runs, they are `mul` and `mul_acc`. The right operand
  must not be secret ([#23], [#34]).
- A release workflow: a version tag builds, tests and attests the crate
  with SLSA provenance, then publishes it through crates.io Trusted
  Publishing after an approval ([#29]).
- A contributing guide ([#33]).

### Changed
- `Ring::square_n` gathers each output word from its source bits for odd
  `r`, instead of moving bits one at a time. At the BIKE lengths with
  `n = r / 2` it is 1.9 to 2.3 times faster on x86-64 and takes 1.6 to 1.9
  times fewer instructions on RV32I and Cortex-M3. `Ring::invert` squares
  repeatedly for exponents below 8. In paired runs of the old and new code
  on one x86-64 CPU with PCLMULQDQ, the median of `invert` went from 230,
  585 and 1150 us to 172, 466 and 931 us at the BIKE lengths, 19% to 25%
  less. On RV32I and Cortex-M3 it takes 2% to 5% fewer instructions, and
  on x86-64 without the carry-less multiply the change is within noise
  ([#24], [#30]).
- `Ring::mul` and `Ring::mul_acc` need about 55% less scratch: 26.7 KB
  instead of 58.1 KB at r = 57637 on 32-bit targets ([#8], [#22]).
  `Ring::invert_scratch_words` shrinks by the same amount.
- With the carry-less multiply selected at compile time, scratch is about
  `3 * words()`. With run-time selection, scratch covers both base cases.
- The library functions linked into the QEMU harness, which now also
  calls `mul_vartime`, total 27.9 KB on Cortex-M3 and 30.2 KB on RV32I, up
  from 13.6 KB and 12.7 KB with 0.1.1.
- `Ring::new` checks that the scratch of `Ring::invert`, now the largest
  buffer, fits in a slice.

### Security
- Require 100% line coverage of `src/` in CI, for the portable and
  PCLMULQDQ builds separately ([#28]).
- Fuzz five targets with ClusterFuzzLite: four check the arithmetic and
  byte conversions against independent references, and one checks the
  errors and buffer handling. Run CodeQL and Dependabot ([#29]).
- ct/check-qemu.sh fails when it cannot report the code size ([#27]).
- Check the x86-64 PCLMULQDQ base case with Memcheck and BINSEC, and check
  that the x86-64 library uses only instructions on Intel's data operand
  independent timing list (`ct/check-doit.sh`).
- Time every operation for the portable and PCLMULQDQ builds on x86-64, with and
  without cache eviction. Every control behaved as expected, and no leak was
  detected apart from `invert` on an all-zero input in the portable build. That
  case was detected at the CPU's normal clock and not with turbo off and the
  P-state limits set to base speed, which points to the CPU's frequency scaling
  (the Hertzbleed effect). See the crate documentation.
- Check the new `square_n` and `invert` with Memcheck, BINSEC and timing
  tests, including a planted branch in the gather, which both tools
  reported.
- Check `mul_vartime` and `mul_acc_vartime` with Memcheck, with the left
  operand secret and the right one public, and time them on x86-64 (no
  leak detected). A control that passes a secret right operand must be
  reported in the table base case wherever it runs, and not where the
  carry-less multiply runs. ct/check-checkct.sh checks the same with
  BINSEC.
- Where the table base case runs, Callgrind (after Memcheck) and BINSEC must
  each see every `mul_vartime` and `mul_acc_vartime` call they check run it, and
  no other checked entry that must be secure run it (the secret-exponent control
  only up to its first leak), so that a build that sends them to the masked base
  case fails. The QEMU harness requires each measured `mul_vartime` to take at
  most 2/3 of the instructions of `mul`.
- The Memcheck and BINSEC controls must now be reported for the intended
  reason and in the intended function, and every BINSEC entry point that
  must be secure must also return normally, rather than end in the panic
  handler, in a second BINSEC run that must exit with success.
- The timing harness stages inputs the same way for both classes and sets
  DIT explicitly on AArch64. The Memcheck, BINSEC and CI timing checks
  fail when the expected base case, entry points or controls are missing.

[#22]: https://github.com/QSPARC-Labs/qc-ring/pull/22
[#23]: https://github.com/QSPARC-Labs/qc-ring/issues/23
[#24]: https://github.com/QSPARC-Labs/qc-ring/issues/24
[#27]: https://github.com/QSPARC-Labs/qc-ring/issues/27
[#28]: https://github.com/QSPARC-Labs/qc-ring/pull/28
[#29]: https://github.com/QSPARC-Labs/qc-ring/pull/29
[#30]: https://github.com/QSPARC-Labs/qc-ring/pull/30
[#31]: https://github.com/QSPARC-Labs/qc-ring/pull/31
[#32]: https://github.com/QSPARC-Labs/qc-ring/pull/32
[#33]: https://github.com/QSPARC-Labs/qc-ring/pull/33
[#34]: https://github.com/QSPARC-Labs/qc-ring/pull/34

## 0.1.1 (2026-12-10)
### Added
- `Ring::mul_acc`, `Ring::square`, `Ring::square_n` and `Ring::invert`, with
  `Ring::invert_scratch_words` ([#3]).
- `Ring::bytes`, `Ring::load_bytes` and `Ring::store_bytes` ([#3]).
- `Error::InversionUnsupported` and `Buffer::Bytes` ([#3]).

### Changed
- Use Toom-3 above 28 words, with Karatsuba below it ([#16]).
- Use a comb base case on 32-bit targets and a faster masked base case on
  64-bit targets ([#1], [#2], [#20]).
- `Ring::mul` uses less stack on 32-bit targets ([#16], [#20]).

### Security
- Check the compiled Cortex-M3 and RV32I code with BINSEC ([#17]).
- Add timing tests for every operation ([#15]).
- Check against SageMath and the BIKE known-answer keys ([#14], [#19]).
- Add a security policy ([#13], [#18]).

[#1]: https://github.com/QSPARC-Labs/qc-ring/pull/1
[#2]: https://github.com/QSPARC-Labs/qc-ring/pull/2
[#3]: https://github.com/QSPARC-Labs/qc-ring/pull/3
[#8]: https://github.com/QSPARC-Labs/qc-ring/issues/8
[#13]: https://github.com/QSPARC-Labs/qc-ring/pull/13
[#14]: https://github.com/QSPARC-Labs/qc-ring/pull/14
[#15]: https://github.com/QSPARC-Labs/qc-ring/pull/15
[#16]: https://github.com/QSPARC-Labs/qc-ring/pull/16
[#17]: https://github.com/QSPARC-Labs/qc-ring/pull/17
[#18]: https://github.com/QSPARC-Labs/qc-ring/pull/18
[#19]: https://github.com/QSPARC-Labs/qc-ring/pull/19
[#20]: https://github.com/QSPARC-Labs/qc-ring/pull/20

## 0.1.0 (2026-12-09)
- Initial release
