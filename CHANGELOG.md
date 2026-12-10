# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Unreleased
### Added
- HQC and BIKE examples in the crate docs.

### Changed
- `Ring::mul` and `Ring::mul_acc` need about 55% less scratch: 26.7 KB
  instead of 58.1 KB at r = 57637 on 32-bit targets ([#8]).
  `Ring::invert_scratch_words` shrinks by the same amount.
- `Ring::new` checks that the scratch of `Ring::invert`, now the largest
  buffer, fits in a slice.

### Security
- The timing harness stages inputs the same way for both classes and sets
  DIT explicitly on AArch64. The CI timing check fails when a leak control
  is not flagged or another run does not pass.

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
