# Changelog

Public entries only. The measured results of each release are in its test report.

## 5.0.0 (release build r6), 13 December 2026

- Wheels for Linux x86_64 (glibc 2.35 or later), CPython 3.9 to 3.13, built from library commit `e409dda`.
- Documents: test report [10.5281/zenodo.25176184](https://doi.org/10.5281/zenodo.25176184), user manual
  [10.5281/zenodo.25175013](https://doi.org/10.5281/zenodo.25175013), white paper
  [10.5281/zenodo.25178874](https://doi.org/10.5281/zenodo.25178874).
- Provenance, software bill of materials and signatures:
  [10.5281/zenodo.25180612](https://doi.org/10.5281/zenodo.25180612).
- Checksums of the five wheels: `verify/SHA256SUMS-5.0.0-r6.txt`.

### GitHub Release v5.0.0, 14 December 2026

- The five Linux wheels above are published as assets of GitHub Release v5.0.0, unchanged.
- Added: one wheel for Windows x64 (`qector_mega-5.0.0-cp39-abi3-win_amd64.whl`) and one for macOS 11 or later on
  Apple silicon (`qector_mega-5.0.0-cp39-abi3-macosx_11_0_arm64.whl`), for CPython 3.9 or later, with the portable
  feature set (no CUDA, OpenCL, FPGA or MLIR back end). Both are built from core commit `3f8ae81`: the 5.0.0 source
  plus packaging and portability changes. Version 5.0.0 is unchanged.
- `SHA256SUMS` of the release lists the seven wheels. The provenance record 10.5281/zenodo.25180612 covers the five
  Linux wheels only.
