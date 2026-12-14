# QECTOR Mega

Decoders for quantum error correction: minimum-weight matching, Union-Find, belief propagation with OSD and LSD
post-processing, Relay-BP, belief matching, tensor-network and search decoders, erasure-aware and windowed decoding,
and GPU batch kernels, behind one decoding protocol. The core is written in Rust and is used from Python
(`import qector_mega`).

`qector_mega` is proprietary software. **This repository contains no source code of the library.** It holds the
public material of the releases: verification scripts, checksums, the pointer to the exact core commit a release
is built from, and, when a release is published here, its wheel files.

## Status

Release 5.0.0. The wheels and their `SHA256SUMS` are the assets of
[GitHub Release v5.0.0](https://github.com/GuillaumeLessard/qector-mega/releases/tag/v5.0.0).

| Platform | Wheels | Feature set | Built from |
|---|---|---|---|
| Linux x86_64, glibc 2.35 or later | five, one per CPython 3.9 to 3.13 (`manylinux_2_35_x86_64`) | full | library commit `e409dda` (release build r6) |
| Windows x64 | one, `cp39-abi3-win_amd64` (CPython 3.9 or later) | portable | core commit `3f8ae81` |
| macOS 11 or later, Apple silicon | one, `cp39-abi3-macosx_11_0_arm64` (CPython 3.9 or later) | portable | core commit `3f8ae81` |

The portable feature set is the CPU library (`python`, `cascade`, `gnn`, `fusion`, `ultra_beam`, `cram_tier`,
`online`, `rl`, `mcp`, `grpc`): it has no CUDA, OpenCL, FPGA or MLIR back end. Core commit `3f8ae81` is the 5.0.0
source plus packaging and portability changes (two feature aggregates, the redaction of build paths, and edits to
tests); `core.lock` names it. The Windows and macOS wheels were built and checked on this repository's runners
after the provenance record below was published, so that record and its signed checksum list cover the five Linux
wheels only.

## Documents

| Document | DOI |
|---|---|
| Technical white paper: mathematics, architecture, measured performance | [10.5281/zenodo.25178874](https://doi.org/10.5281/zenodo.25178874) |
| Release test results, version 3 | [10.5281/zenodo.25176184](https://doi.org/10.5281/zenodo.25176184) |
| User manual and reference | [10.5281/zenodo.25175013](https://doi.org/10.5281/zenodo.25175013) |
| Release provenance, SBOM and signatures | [10.5281/zenodo.25180612](https://doi.org/10.5281/zenodo.25180612) |
| Frozen source archive (files restricted) | [10.5281/zenodo.25180511](https://doi.org/10.5281/zenodo.25180511) |

## Checking a wheel you hold

1. Compare its SHA-256 with the published list (`SHA256SUMS` of the release lists the seven wheels;
   `verify/SHA256SUMS-5.0.0-r6.txt` lists the five Linux wheels):

       sha256sum -c --ignore-missing SHA256SUMS

2. Ask the library what it is:

       python -c "import qector_mega as qm; print(qm.__version__, qm.build_info()['git_commit'][:7])"

   The Linux wheels report commit `e409dda`; the Windows and macOS wheels report `3f8ae81`.

3. The checksum list of the five Linux wheels is also in the provenance record above, signed with the release key
   (Ed25519, fingerprint `SHA256:BMPcvUKLEveRLmbAur6bWN+rp5awEuzPDwHiIaYtuDM`). `VERIFY.md` in that record gives the
   commands.

The scripts in `verify/` reproduce measurements of the release test report through the public Python API of the
wheel. See `verify/README.md`.

## What a correct answer means here

A decoder of this library returns a correction only when it reproduces the syndrome (`H c = s` over GF(2)). Every
other outcome is a typed error. The white paper proves this contract and states, decoder by decoder, what is
proved beyond it and what is only measured.

## Licence

The library is proprietary: see `LICENSE.md`. The files under `verify/` are released under CC BY 4.0.

## Contact

Guillaume Lessard, iD01t Productions. admin@qector.store, <https://qector.store>.
Security reports: see `SECURITY.md`.
