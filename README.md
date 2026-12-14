# QECTOR Mega

Decoders for quantum error correction: minimum-weight matching, Union-Find, belief propagation with OSD and LSD
post-processing, Relay-BP, belief matching, tensor-network and search decoders, erasure-aware and windowed decoding,
and GPU batch kernels, behind one decoding protocol. The core is written in Rust and is used from Python
(`import qector_mega`).

`qector_mega` is proprietary software. **This repository contains no source code of the library.** It holds the
public material of the releases: verification scripts, checksums, the pointer to the exact core commit a release
is built from, and, when a release is published here, its wheel files.

## Status

| Version | Platforms | Where |
|---|---|---|
| 5.0.0 (release build r6) | Linux x86_64, glibc 2.35 or later, CPython 3.9 to 3.13 | Wheels are distributed by the author. |

No release asset is published in this repository yet.

## Documents

| Document | DOI |
|---|---|
| Technical white paper: mathematics, architecture, measured performance | [10.5281/zenodo.25178874](https://doi.org/10.5281/zenodo.25178874) |
| Release test results, version 3 | [10.5281/zenodo.25176184](https://doi.org/10.5281/zenodo.25176184) |
| User manual and reference | [10.5281/zenodo.25175013](https://doi.org/10.5281/zenodo.25175013) |
| Release provenance, SBOM and signatures | [10.5281/zenodo.25180612](https://doi.org/10.5281/zenodo.25180612) |
| Frozen source archive (files restricted) | [10.5281/zenodo.25180511](https://doi.org/10.5281/zenodo.25180511) |

## Checking a wheel you hold

1. Compare its SHA-256 with the published list:

       sha256sum -c --ignore-missing verify/SHA256SUMS-5.0.0-r6.txt

2. Ask the library what it is:

       python -c "import qector_mega as qm; print(qm.__version__, qm.build_info()['git_commit'][:7])"

   Release 5.0.0 reports commit `e409dda`.

3. The checksum list is also in the provenance record above, signed with the release key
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
