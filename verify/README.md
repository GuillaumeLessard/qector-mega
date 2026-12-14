# Verification scripts

These scripts drive `qector_mega` through its public Python API and compare it with PyMatching, ldpc or exact
oracles. They contain no code of the library. They are the scripts of the provenance record
(doi:10.5281/zenodo.25180612), where the raw result files they produced are also published. Each script documents its
own options in its first lines. The two lattice scripts read a dump that only a holder of the source can produce;
the dump of release 5.0.0 is in the provenance record.

| Script | What it does |
|---|---|
| `benchmark.py` | Reproducible benchmark of `qector_mega` against PyMatching and ldpc on identical Stim shots. One file, CPU only, no licence needed for the default decoders. |
| `leader_ler.py` | Same-shot logical-error-rate comparison against PyMatching and ldpc; every decoder of a row decodes the same sampled shots, and per-shot disagreements are reported. |
| `decoder_matrix.py` | Accuracy matrix of every public decoder against an external or exact reference, with the seed, the shots, the failures and the typed refusals of each row. |
| `threshold_sweep.py` | Sweep with sinter: the `qector_mega` sinter decoders against PyMatching on rotated surface-code memory circuits, over distances and noise strengths. |
| `verify_lattices.py` | Independent verification of the code lattices from a JSON-lines dump, with GF(2) algebra that shares no code with the library. |
| `certify_lattices.py` | Generates Coq certificates for the lattices of a dump. |

Requirements: a `qector_mega` wheel, NumPy, and for the comparisons Stim, sinter, PyMatching and ldpc. Some
decoders need a licence capability; without one the scripts report a typed refusal for those rows.

`SHA256SUMS-5.0.0-r6.txt` lists the five wheels of release 5.0.0.

Licence of this directory: CC BY 4.0.
