# Contributing

## Issues

Report bugs and request features in the
[issue tracker](https://github.com/QSPARC-Labs/qc-ring/issues).

Report security vulnerabilities privately, as described in
[SECURITY.md](SECURITY.md).

## Pull requests

Pull requests go against `main` and must pass CI. Before opening one, run:

```sh
cargo fmt --all -- --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

The SageMath vectors are in the repository but not in the crates.io
package. `cargo test` in a checkout runs them; `cargo test --test sage`
runs them alone.

A pull request should:

- add tests for new behavior, and a regression test for a bug fix (CI
  requires 100% line coverage);
- keep the code constant time: no branch, memory index, or integer multiply
  or divide that depends on secret data, and the checks in [ct/](ct/) still
  passing;
- build with Rust 1.85 and without `std`;
- add an entry to [CHANGELOG.md](CHANGELOG.md) for any user-visible change.

## License

Unless you explicitly state otherwise, any contribution intentionally
submitted for inclusion in the work by you, as defined in the Apache-2.0
license, shall be dual licensed as in the [README](README.md#license),
without any additional terms or conditions.
