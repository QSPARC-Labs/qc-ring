# ClusterFuzzLite build image: https://google.github.io/clusterfuzzlite/build-integration/rust-lang/
# It sets RUSTUP_TOOLCHAIN to its own nightly, which overrides
# rust-toolchain.toml, and ships cargo-fuzz. Pinned by digest (tag v1).
FROM gcr.io/oss-fuzz-base/base-builder-rust@sha256:5c525c956402dbbef44910f1c8a48e44927ef949048fc03070bc8346e76e3e0c
COPY . $SRC/qc-ring
WORKDIR $SRC/qc-ring
COPY .clusterfuzzlite/build.sh $SRC/
