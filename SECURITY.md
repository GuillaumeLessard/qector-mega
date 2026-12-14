# Security

## Reporting

Report a suspected vulnerability by email to admin@qector.store. Please do not open a public issue for it.
Include the output of `qector_mega.build_info()` and the steps that show the problem.

## Supported versions

| Version | Supported |
|---|---|
| Latest 5.x (5.0.x) | yes |

## Authenticity of releases

Release checksum lists are signed with an Ed25519 key in the OpenSSH signature format (namespace `file`, identity
`admin@qector.store`). Fingerprint of the key: `SHA256:BMPcvUKLEveRLmbAur6bWN+rp5awEuzPDwHiIaYtuDM`. The public key
and the verification commands are in the provenance record, doi:10.5281/zenodo.25180612.

## What this repository never contains

Source files of the library (`*.rs`, `*.cu`, `Cargo.toml`, `Cargo.lock`, `build.rs`, `native/`, `kernels/`),
licence keys, and signing keys. A workflow fails the build if a crate file is ever tracked.
