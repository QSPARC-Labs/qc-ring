# Releasing

1. In a pull request, set `version` in `Cargo.toml`, rename
   `## Unreleased` in `CHANGELOG.md` to `## X.Y.Z (YYYY-MM-DD)`, and update
   every lock file that records the crate's version:

   ```sh
   cargo update --offline -p qc-ring
   cargo update --offline -p qc-ring --manifest-path ct/checkct/Cargo.toml
   cargo update --offline -p qc-ring --manifest-path ct/memcheck/Cargo.toml
   cargo update --offline -p qc-ring --manifest-path ct/qemu/Cargo.toml
   cargo update --offline -p qc-ring --manifest-path fuzz/Cargo.toml
   ```

   Merge it once CI passes.
2. Tag the merge commit on `main` and push the tag:

   ```sh
   git tag -a vX.Y.Z -m vX.Y.Z
   git push origin vX.Y.Z
   ```

3. Approve the `publish` job in the `release` environment.

The [release workflow](.github/workflows/release.yml) then:

- checks that the tagged commit is on `main`, that the tag matches the
  version in `Cargo.toml`, and that `CHANGELOG.md` has exactly one section
  for it;
- runs `cargo test --locked --release` and builds the `.crate` with
  `cargo package --locked`;
- signs [SLSA](https://slsa.dev/spec/v1.0/levels) build provenance for the
  `.crate` with a
  [GitHub artifact attestation](https://docs.github.com/en/actions/how-tos/secure-your-work/use-artifact-attestations/increase-security-rating),
  in the reusable workflow [package.yml](.github/workflows/package.yml),
  in a job separate from the build;
- checks, without any credential, whether the version is on crates.io:
  with the attested checksum it skips publishing, with another checksum
  it fails; otherwise it packages the tagged tree again without building
  it and requires the result to be byte for byte the attested `.crate`;
- publishes to crates.io with
  [Trusted Publishing](https://crates.io/docs/trusted-publishing), then
  checks the checksum crates.io lists. cargo cannot upload a prebuilt
  `.crate`, so `cargo publish` packages the tree once more after the check
  above. The guarantee rests on the tagged tree (reviewed, on `main`,
  under a protected tag) not carrying Cargo configuration that changes
  packaging between the two runs; the checksum check after publishing
  catches it if it did;
- creates the GitHub release with the changelog section as notes and the
  `.crate`, its Sigstore bundle (`.sigstore.json`) and the signed in-toto
  statement from that bundle (`.intoto.jsonl`) attached.

## Repository settings

The workflow trusts whoever can push a `v*` tag, since the tagged commit
supplies the workflow itself. These settings limit that:

- A tag ruleset (Settings, Rules, Rulesets, New tag ruleset) targeting
  `v*`, with "Restrict creations", "Restrict updates" and "Restrict
  deletions", and only the owner on the bypass list.
- An environment named `release` (Settings, Environments) with the owner
  as required reviewer, and deployments limited to tags matching `v*`.
- On crates.io, qc-ring Settings, Trusted Publishing, Add, GitHub:
  repository owner `QSPARC-Labs`, repository name `qc-ring`, workflow
  filename `release.yml`, environment `release`.

## When a release fails

GitHub allows rerunning a workflow run only within 30 days of the
original run; its artifacts are kept as long. A tag whose release was
published is never reused: GitHub forbids reusing the tag of a deleted
immutable release, and users may already have fetched it.

- Before `publish` uploads anything, nothing is released. If the tag or
  the commit is wrong, delete the tag (the owner bypasses the ruleset),
  fix `main` through a pull request, and tag again.
- If only `release` failed, use "Re-run failed jobs".
- If `publish` failed after the upload, use "Re-run all jobs", so that
  the preflight runs again. It finds the version on crates.io with the
  attested checksum and skips publishing; a different checksum fails the
  run, and the version must then not be released from it. A version on
  crates.io cannot be replaced; release a new patch version instead.
- If `release` reports an existing draft for the tag, for example one
  left by a cancelled run, open it (Releases), check that nothing else
  depends on it, delete the draft, and rerun the job.
- If `release` reports an existing published release, do not delete it.
  Check it as below: download its three assets
  (`gh release download vX.Y.Z --repo QSPARC-Labs/qc-ring`), compare the
  `.crate`'s SHA-256 with the checksum crates.io lists, and run
  `gh attestation verify` on it, with and without `--bundle`. Also check
  that the `.intoto.jsonl` asset is the verified bundle's envelope:
  `jq -c .dsseEnvelope qc-ring-X.Y.Z.crate.sigstore.json` must print
  exactly its contents. If all pass, there is nothing to do. If anything is wrong, release a new patch
  version.
- After 30 days, if crates.io has the version but no GitHub release was
  ever published for the tag, delete the tag and push it again on the
  same commit. The new run rebuilds the `.crate`, which is reproducible,
  so the preflight skips publishing and the release is created.

## Verifying a release

With the [GitHub CLI](https://cli.github.com/manual/gh_attestation_verify),
version 2.68.0 or later (`--source-ref` arrived in 2.68.0; 2.67.0 fixed a
verify that could exit 0 without a matching attestation), on the `.crate`
from crates.io or from the GitHub release:

```sh
curl -sSfLO https://static.crates.io/crates/qc-ring/qc-ring-X.Y.Z.crate
gh attestation verify qc-ring-X.Y.Z.crate \
  --repo QSPARC-Labs/qc-ring \
  --signer-workflow QSPARC-Labs/qc-ring/.github/workflows/package.yml \
  --source-ref refs/tags/vX.Y.Z
```

This fetches the attestation from GitHub. To use the release's bundle
instead, download `qc-ring-X.Y.Z.crate.sigstore.json` and add
`--bundle qc-ring-X.Y.Z.crate.sigstore.json`. gh still fetches the Sigstore
trusted root (the keys and certificate authorities that signatures chain
to) over the network. To verify with no network at all, save the trusted
root beforehand with `gh attestation trusted-root > trusted_root.jsonl` and
add `--custom-trusted-root trusted_root.jsonl`; the check is then only as
current as that file.
