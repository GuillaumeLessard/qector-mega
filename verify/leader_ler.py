#!/usr/bin/env python3
"""Same-shot logical-error-rate comparison of qector_mega against PyMatching and ldpc.

Every decoder in a row decodes the SAME sampled shots, so the counts are directly comparable
and the per-shot disagreements are reported too. Two parts:

* ``code_capacity``: X errors at rate p on the qubits of a CSS code, decoded from the Z-check
  syndrome. A shot fails when the residual (error + correction) is a nontrivial logical, i.e.
  anticommutes with a Z logical. Codes: rotated surface code (d = 3..17 odd and 21) and the gross code
  [[144,12,12]]. Pairs: qector ``SparseBlossomDecoder`` vs ``pymatching.Matching``; qector
  ``BPOSDDecoder`` vs ``ldpc.BpOsdDecoder`` (product-sum BP, 80 iterations, OSD-0 and OSD-CS-4);
  qector ``BpLsdDecoder`` vs ``ldpc.BpLsdDecoder`` (LSD-0 and LSD-E-2).
* ``circuit``: Stim rotated surface-code memory circuits (d = 3..13 odd; d rounds; uniform circuit
  noise p), decoded from the detector error model. Pairs: qector ``DemDecoder`` sparse blossom
  vs PyMatching, and both with two-pass correlated matching (``enable_correlations``).

Usage::

    python3 scripts/leader_ler.py OUTDIR [--quick] [--seed N] [--part code_capacity|circuit|all]

Writes ``OUTDIR/leader_ler.json`` (every row, with versions and host facts) and
``OUTDIR/leader_ler.md`` (the tables). It needs an installed qector_mega wheel, numpy, stim,
pymatching and ldpc. Only community-tier decoders are used, so no licence is needed.

The difference test is paired, because both decoders see the same shots: McNemar's z on the
shots only one of them fails, (only_qector - only_leader) / sqrt(only_qector + only_leader), with
the exact two-sided binomial p-value on those discordant shots. |z| < 2 means the two decoders are
indistinguishable on these shots (it is not a claim that they are equal). The unpaired
two-proportion z on the totals is kept as ``z_unpaired``; it ignores the pairing and understates a
difference concentrated on few shots.
Exit status: 0 when the run completes (the counts are data, not a pass/fail gate), 2 on a
missing dependency or bad arguments.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time

try:
    import numpy as np
except ImportError:  # pragma: no cover - dependency check
    print("FAIL: numpy is required", file=sys.stderr)
    sys.exit(2)


# ---------------------------------------------------------------------------------------------
# GF(2) helpers
# ---------------------------------------------------------------------------------------------


def gf2_rref(m: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Reduced row echelon form over GF(2); returns (matrix, pivot columns)."""
    a = (m.copy() % 2).astype(np.uint8)
    rows, cols = a.shape
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        nz = np.nonzero(a[r:, c])[0]
        if nz.size == 0:
            continue
        p = r + int(nz[0])
        if p != r:
            a[[r, p]] = a[[p, r]]
        hits = np.nonzero(a[:, c])[0]
        hits = hits[hits != r]
        if hits.size:
            a[hits] ^= a[r]
        pivots.append(c)
        r += 1
    return a[:r], pivots


def gf2_rank(m: np.ndarray) -> int:
    return len(gf2_rref(m)[1]) if m.size else 0


def gf2_nullspace(m: np.ndarray) -> np.ndarray:
    """Basis (rows) of {x : m x = 0}."""
    n = m.shape[1]
    red, pivots = gf2_rref(m)
    free = [c for c in range(n) if c not in set(pivots)]
    basis = np.zeros((len(free), n), dtype=np.uint8)
    for i, f in enumerate(free):
        basis[i, f] = 1
        for row, pc in enumerate(pivots):
            if red[row, f]:
                basis[i, pc] = 1
    return basis


def z_logicals(hx: np.ndarray, hz: np.ndarray) -> np.ndarray:
    """Z logical operators: ker(Hx) modulo rowspace(Hz). X residual r fails iff L r != 0."""
    n = hx.shape[1]
    k = n - gf2_rank(hx) - gf2_rank(hz)
    basis, _ = gf2_rref(hz)
    rank = basis.shape[0]
    logicals = []
    for v in gf2_nullspace(hx):
        trial = np.vstack([basis, v[None, :]])
        if gf2_rank(trial) > rank:
            basis = gf2_rref(trial)[0]
            rank = basis.shape[0]
            logicals.append(v)
        if len(logicals) == k:
            break
    out = np.array(logicals, dtype=np.uint8)
    assert out.shape[0] == k, (out.shape, k)
    return out


# ---------------------------------------------------------------------------------------------
# Codes
# ---------------------------------------------------------------------------------------------


def rotated_surface(d: int) -> tuple[np.ndarray, np.ndarray]:
    """(Hx, Hz) of the distance-d rotated surface code on a d x d grid of data qubits."""
    def q(i: int, j: int) -> int:
        return i * d + j

    hx_rows, hz_rows = [], []
    for a in range(-1, d):
        for b in range(-1, d):
            qs = [q(a + da, b + db) for da in (0, 1) for db in (0, 1)
                  if 0 <= a + da < d and 0 <= b + db < d]
            x_type = (a + b) % 2 == 0
            if len(qs) == 4:
                pass
            elif len(qs) == 2:
                on_top_bottom = a in (-1, d - 1)
                on_left_right = b in (-1, d - 1)
                if x_type and not on_top_bottom:
                    continue
                if not x_type and not on_left_right:
                    continue
            else:
                continue
            row = np.zeros(d * d, dtype=np.uint8)
            row[qs] = 1
            (hx_rows if x_type else hz_rows).append(row)
    hx, hz = np.array(hx_rows), np.array(hz_rows)
    assert not ((hx.astype(int) @ hz.T.astype(int)) % 2).any()
    return hx, hz


def gross_code() -> tuple[np.ndarray, np.ndarray]:
    """Bivariate bicycle [[144,12,12]] (Bravyi et al. 2024): l=12, m=6,
    A = x^3 + y + y^2, B = y^3 + x + x^2; Hx = [A|B], Hz = [B^T|A^T]."""
    l_, m_ = 12, 6
    sl = np.roll(np.eye(l_, dtype=np.uint8), 1, axis=1)
    sm = np.roll(np.eye(m_, dtype=np.uint8), 1, axis=1)
    x = np.kron(sl, np.eye(m_, dtype=np.uint8))
    y = np.kron(np.eye(l_, dtype=np.uint8), sm)

    def mp(mat: np.ndarray, p: int) -> np.ndarray:
        return np.linalg.matrix_power(mat.astype(np.int64), p) % 2

    a = (mp(x, 3) + mp(y, 1) + mp(y, 2)) % 2
    b = (mp(y, 3) + mp(x, 1) + mp(x, 2)) % 2
    hx = np.hstack([a, b]).astype(np.uint8)
    hz = np.hstack([b.T, a.T]).astype(np.uint8)
    assert not ((hx.astype(int) @ hz.T.astype(int)) % 2).any()
    return hx, hz


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    phat = k / n
    den = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / den
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar(only_a: int, only_b: int) -> tuple[float, float]:
    """Paired McNemar z and the exact two-sided binomial p-value on the discordant shots."""
    m = only_a + only_b
    if m == 0:
        return 0.0, 1.0
    z = (only_a - only_b) / math.sqrt(m)
    k = min(only_a, only_b)
    # Integer numerator and denominator: `2.0 ** m` overflows a float past m = 1023 discordant shots.
    tail = sum(math.comb(m, i) for i in range(k + 1)) / (1 << m)
    return z, min(1.0, 2.0 * tail)


def z_score(k1: int, k2: int, n: int) -> float:
    p = (k1 + k2) / (2 * n)
    if p in (0.0, 1.0):
        return 0.0
    return (k1 - k2) / math.sqrt(2 * n * p * (1 - p))


# ---------------------------------------------------------------------------------------------
# Part 1: code capacity
# ---------------------------------------------------------------------------------------------


# Settings of every BP-family decoder as each library reports them (read back from the constructed objects,
# not from the arguments), recorded once per decoder name into the JSON metadata so a reader can check that a
# qector row and its ldpc row ran the same algorithm.
DECODER_CONFIGS: dict = {}

_QECTOR_FIELDS = ("bp_schedule", "ms_scaling_factor", "osd_method", "bp_iters", "lsd_order", "lsd_method")
_LDPC_FIELDS = ("bp_method", "schedule", "max_iter", "ms_scaling_factor", "osd_method", "osd_order",
                "lsd_method", "lsd_order", "input_vector_type")


def record_config(name: str, obj, fields, given: dict) -> None:
    if name in DECODER_CONFIGS:
        return
    seen = {}
    for f in fields:
        try:
            v = getattr(obj, f)
            v = v() if callable(v) else v
        except Exception:  # an attribute this library version does not expose
            continue
        seen[f] = v if isinstance(v, (int, float, str, bool)) or v is None else str(v)
    DECODER_CONFIGS[name] = {"constructed_with": given, "reported": seen}


def code_capacity(quick: bool, seed: int, gross_only: bool = False, gross_shots: int = 0,
                  gross_ps: tuple = (0.05, 0.07)) -> list[dict]:
    import qector_mega as qm
    import pymatching
    from ldpc import BpOsdDecoder, BpLsdDecoder

    rows = []
    cases = []
    for d in (3, 5, 7, 9, 11, 13, 15, 17, 21) if not gross_only else ():
        for p in (0.06, 0.09):
            cases.append((f"surface d={d}", rotated_surface(d), p, 1000 if quick else 5000, True))
    for p in gross_ps:
        cases.append(("gross [[144,12,12]]", gross_code(), p, gross_shots or (300 if quick else 2000), False))

    for code_name, (hx, hz), p, shots, graphlike in cases:
        n = hx.shape[1]
        logicals = z_logicals(hx, hz)
        c2q = [list(map(int, np.nonzero(r)[0])) for r in hz]
        rng = np.random.default_rng([seed, n, int(p * 1e6)])
        errors = (rng.random((shots, n)) < p).astype(np.uint8)
        synd = (errors.astype(np.int64) @ hz.T.astype(np.int64) % 2).astype(np.uint8)

        decoders: dict[str, object] = {}
        # (name, family, side, factory) - factory returns a per-shot decode callable.
        if graphlike:
            sb = qm.SparseBlossomDecoder(c2q, n)
            decoders["qector sparse_blossom"] = lambda s, sb=sb: np.asarray(sb.decode(s), dtype=np.uint8)
            pm = pymatching.Matching(hz)
            decoders["pymatching"] = lambda s, pm=pm: np.asarray(pm.decode(s), dtype=np.uint8)
        q0 = qm.BPOSDDecoder(c2q, n, p, bp_method="exact", osd_order=0)
        decoders["qector bp_osd0"] = lambda s, q=q0: np.asarray(q.decode(s), dtype=np.uint8)
        record_config("qector bp_osd0", q0, _QECTOR_FIELDS,
                      {"bp_method": "exact", "osd_order": 0, "bp_iterations": "80 (bp_osd::DEFAULT_BP_ITERATIONS)"})
        l0 = BpOsdDecoder(hz, error_rate=p, bp_method="product_sum", max_iter=80,
                          osd_method="osd0", osd_order=0)
        decoders["ldpc bp_osd0"] = lambda s, d_=l0: np.asarray(d_.decode(s), dtype=np.uint8)
        record_config("ldpc bp_osd0", l0, _LDPC_FIELDS,
                      {"bp_method": "product_sum", "max_iter": 80, "osd_method": "osd0", "osd_order": 0})
        if not graphlike:
            q4 = qm.BPOSDDecoder(c2q, n, p, bp_method="exact", osd_order=4)
            decoders["qector bp_osd_cs4"] = lambda s, q=q4: np.asarray(q.decode(s), dtype=np.uint8)
            record_config("qector bp_osd_cs4", q4, _QECTOR_FIELDS,
                          {"bp_method": "exact", "osd_order": 4, "bp_iterations": "80 (bp_osd::DEFAULT_BP_ITERATIONS)"})
            l4 = BpOsdDecoder(hz, error_rate=p, bp_method="product_sum", max_iter=80,
                              osd_method="osd_cs", osd_order=4)
            decoders["ldpc bp_osd_cs4"] = lambda s, d_=l4: np.asarray(d_.decode(s), dtype=np.uint8)
            record_config("ldpc bp_osd_cs4", l4, _LDPC_FIELDS,
                          {"bp_method": "product_sum", "max_iter": 80, "osd_method": "osd_cs", "osd_order": 4})
        ql = qm.BpLsdDecoder(c2q, n, p, bp_iters=80, lsd_order=0)
        decoders["qector bp_lsd0"] = lambda s, q=ql: np.asarray(q.decode(s), dtype=np.uint8)
        record_config("qector bp_lsd0", ql, _QECTOR_FIELDS, {"bp_iters": 80, "lsd_order": 0})
        ll = BpLsdDecoder(hz, error_rate=p, bp_method="product_sum", max_iter=80,
                          lsd_method="lsd_cs", lsd_order=0)
        decoders["ldpc bp_lsd0"] = lambda s, d_=ll: np.asarray(d_.decode(s), dtype=np.uint8)
        record_config("ldpc bp_lsd0", ll, _LDPC_FIELDS,
                      {"bp_method": "product_sum", "max_iter": 80, "lsd_method": "lsd_cs", "lsd_order": 0})
        if not graphlike:
            qe = qm.BpLsdDecoder(c2q, n, p, bp_iters=80, lsd_order=2, lsd_method="lsd_e")
            decoders["qector bp_lsd_e2"] = lambda s, q=qe: np.asarray(q.decode(s), dtype=np.uint8)
            record_config("qector bp_lsd_e2", qe, _QECTOR_FIELDS,
                          {"bp_iters": 80, "lsd_order": 2, "lsd_method": "lsd_e"})
            # lsd_e, not lsd_cs: ldpc issue #105 reports heap corruption for lsd_cs at order >= 2.
            le = BpLsdDecoder(hz, error_rate=p, bp_method="product_sum", max_iter=80,
                              lsd_method="lsd_e", lsd_order=2)
            decoders["ldpc bp_lsd_e2"] = lambda s, d_=le: np.asarray(d_.decode(s), dtype=np.uint8)
            record_config("ldpc bp_lsd_e2", le, _LDPC_FIELDS,
                          {"bp_method": "product_sum", "max_iter": 80, "lsd_method": "lsd_e", "lsd_order": 2})

        fails: dict[str, np.ndarray] = {}
        timing: dict[str, float] = {}
        errors_seen: dict[str, int] = {}
        for name, dec in decoders.items():
            f = np.zeros(shots, dtype=bool)
            bad = 0
            t0 = time.perf_counter()
            for i in range(shots):
                try:
                    c = dec(synd[i])
                except Exception:  # a typed refusal is counted as a failure, never hidden
                    bad += 1
                    f[i] = True
                    continue
                if ((hz.astype(np.int64) @ c.astype(np.int64)) % 2 != synd[i]).any():
                    bad += 1
                    f[i] = True
                    continue
                r = errors[i] ^ c
                f[i] = bool(((logicals.astype(np.int64) @ r.astype(np.int64)) % 2).any())
            timing[name] = (time.perf_counter() - t0) / shots * 1e6
            fails[name] = f
            errors_seen[name] = bad
        rows.append(summarise("code_capacity", code_name, p, shots, fails, timing, errors_seen))
        print(render_row(rows[-1]), flush=True)
    return rows


# ---------------------------------------------------------------------------------------------
# Part 2: circuit noise
# ---------------------------------------------------------------------------------------------


def circuit(quick: bool, seed: int) -> list[dict]:
    import qector_mega as qm
    import pymatching
    import stim

    rows = []
    for d in (3, 5, 7, 9, 11, 13):
        for p in (0.004, 0.007):
            shots = 4000 if quick else 20000
            c = stim.Circuit.generated(
                "surface_code:rotated_memory_z", distance=d, rounds=d,
                after_clifford_depolarization=p, before_round_data_depolarization=p,
                before_measure_flip_probability=p, after_reset_flip_probability=p)
            dem = c.detector_error_model(decompose_errors=True)
            sampler = c.compile_detector_sampler(seed=seed * 1000 + d * 10 + int(p * 1000))
            dets, obs = sampler.sample(shots, separate_observables=True, bit_packed=False)
            dets = dets.astype(np.uint8)
            obs = obs.astype(np.uint8)
            n_dets = dem.num_detectors
            packed = np.packbits(dets, axis=1, bitorder="little")

            preds: dict[str, np.ndarray] = {}
            timing: dict[str, float] = {}
            errors_seen: dict[str, int] = {}
            text = str(dem)
            for name, corr in (("qector sparse_blossom", False), ("qector correlated", True)):
                dd = qm.DemDecoder.from_dem_str(text, method="sparse_blossom", enable_correlations=corr)
                t0 = time.perf_counter()
                out = np.asarray(dd.decode_batch_packed_to_observables_packed(packed, n_dets))
                timing[name] = (time.perf_counter() - t0) / shots * 1e6
                preds[name] = np.unpackbits(out, axis=1, bitorder="little")[:, : obs.shape[1]]
                errors_seen[name] = 0
            m = pymatching.Matching.from_detector_error_model(dem)
            t0 = time.perf_counter()
            preds["pymatching"] = np.asarray(m.decode_batch(dets), dtype=np.uint8)
            timing["pymatching"] = (time.perf_counter() - t0) / shots * 1e6
            errors_seen["pymatching"] = 0
            try:
                mc = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)
                t0 = time.perf_counter()
                preds["pymatching correlated"] = np.asarray(
                    mc.decode_batch(dets, enable_correlations=True), dtype=np.uint8)
                timing["pymatching correlated"] = (time.perf_counter() - t0) / shots * 1e6
                errors_seen["pymatching correlated"] = 0
            except TypeError as exc:  # older PyMatching: say so instead of hiding the row
                print(f"NOTE: pymatching correlated unavailable: {exc}", flush=True)
            fails = {k: (v != obs).any(axis=1) for k, v in preds.items()}
            rows.append(summarise("circuit", f"rotated memory_z d={d} r={d}", p, shots, fails,
                                  timing, errors_seen))
            print(render_row(rows[-1]), flush=True)
    return rows


# ---------------------------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------------------------

PAIRS = [
    ("qector sparse_blossom", "pymatching"),
    ("qector correlated", "pymatching correlated"),
    ("qector bp_osd0", "ldpc bp_osd0"),
    ("qector bp_osd_cs4", "ldpc bp_osd_cs4"),
    ("qector bp_lsd0", "ldpc bp_lsd0"),
    ("qector bp_lsd_e2", "ldpc bp_lsd_e2"),
]


def summarise(part, code, p, shots, fails, timing, errors_seen) -> dict:
    dec = {}
    for name, f in fails.items():
        k = int(f.sum())
        lo, hi = wilson(k, shots)
        dec[name] = {"failures": k, "ler": k / shots, "ci95": [lo, hi],
                     "us_per_shot_incl_python": round(timing[name], 2),
                     "refused_or_unfaithful": errors_seen[name]}
    pairs = []
    for a, b in PAIRS:
        if a in fails and b in fails:
            fa, fb = fails[a], fails[b]
            only_a, only_b = int((fa & ~fb).sum()), int((fb & ~fa).sum())
            z, p_exact = mcnemar(only_a, only_b)
            pairs.append({"qector": a, "leader": b, "qector_failures": int(fa.sum()),
                          "leader_failures": int(fb.sum()),
                          "only_qector_fails": only_a, "only_leader_fails": only_b,
                          "z": round(z, 2), "mcnemar_exact_p": round(p_exact, 4),
                          "z_unpaired": round(z_score(int(fa.sum()), int(fb.sum()), shots), 2)})
    return {"part": part, "code": code, "p": p, "shots": shots, "decoders": dec, "pairs": pairs}


def render_row(row: dict) -> str:
    parts = [f"{row['code']} p={row['p']} shots={row['shots']}:"]
    for pr in row["pairs"]:
        parts.append(f"  {pr['qector']} {pr['qector_failures']} vs {pr['leader']} "
                     f"{pr['leader_failures']} (McNemar z={pr['z']}, exact p={pr['mcnemar_exact_p']}, only-qector {pr['only_qector_fails']}, "
                     f"only-leader {pr['only_leader_fails']})")
    return "\n".join(parts)


def markdown(rows: list[dict], meta: dict) -> str:
    out = ["# Same-shot logical-error-rate comparison", "",
           f"Generated by `scripts/leader_ler.py` at commit `{meta['commit']}` on {meta['date']}.",
           f"Host: {meta['host']}. Versions: " + ", ".join(f"{k} {v}" for k, v in meta['versions'].items()) + ".",
           "", "Every decoder in a row decodes the same shots, so the test is paired: z = McNemar z on "
           "the shots only one decoder fails, (only Q - only L) / sqrt(only Q + only L), and p = the exact "
           "two-sided binomial p-value on those shots (|z| < 2: indistinguishable on these shots). "
           "'only Q' / 'only L' = shots where only qector / only the leader fails.", ""]
    out.append("| Part | Code | p | Shots | qector decoder | Failures | Leader | Failures | McNemar z | exact p "
               "| only Q | only L |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        for pr in r["pairs"]:
            out.append(f"| {r['part']} | {r['code']} | {r['p']} | {r['shots']} | {pr['qector']} | "
                       f"{pr['qector_failures']} | {pr['leader']} | {pr['leader_failures']} | {pr['z']} | "
                       f"{pr['mcnemar_exact_p']} | {pr['only_qector_fails']} | {pr['only_leader_fails']} |")
    refused = [(r["code"], r["p"], n, d["refused_or_unfaithful"]) for r in rows
               for n, d in r["decoders"].items() if d["refused_or_unfaithful"]]
    out.append("")
    if refused:
        out.append("Refused or residual-unfaithful decodes (counted as failures above):")
        out += [f"- {c} p={p}: {n}: {k}" for c, p, n, k in refused]
    else:
        out.append("No decoder refused a shot or returned a correction with H c != s.")
    if meta.get("decoder_configs"):
        out.append("")
        out.append("BP-family decoder settings (as each library reports them; `constructed_with` = the arguments):")
        out.append("")
        for name, cfg in meta["decoder_configs"].items():
            out.append(f"- {name}: constructed with {cfg['constructed_with']}; reported {cfg['reported']}")
    out.append("")
    out.append("Per-shot times in the JSON include Python call overhead and are not a speed benchmark "
               "(see docs/BENCHMARKS.md for timings).")
    return "\n".join(out) + "\n"


def versions() -> dict:
    v = {"python": platform.python_version()}
    for mod in ("qector_mega", "pymatching", "ldpc", "stim", "numpy"):
        try:
            m = __import__(mod)
            v[mod] = getattr(m, "__version__", "?")
        except ImportError:
            v[mod] = "absent"
    try:
        import qector_mega as qm
        bi = qm.build_info()
        v["qector_build"] = f"{bi.get('git_commit')} ({len(bi.get('features', []))} features, {bi.get('profile')})"
    except Exception as exc:  # noqa: BLE001 - recorded, not hidden
        v["qector_build"] = f"unavailable: {exc}"
    return v


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("outdir")
    ap.add_argument("--quick", action="store_true", help="fewer shots (a smoke run)")
    ap.add_argument("--seed", type=int, default=20261106)
    ap.add_argument("--part", choices=("code_capacity", "circuit", "gross", "all"), default="all",
                    help="gross = only the gross-code rows of code_capacity (with --gross-shots / --gross-ps)")
    ap.add_argument("--gross-shots", type=int, default=0, help="shots per gross-code row (default 2000; quick 300)")
    ap.add_argument("--gross-ps", default="0.05,0.07", help="comma list of p for the gross-code rows")
    args = ap.parse_args()
    for mod in ("qector_mega", "pymatching", "ldpc", "stim"):
        try:
            __import__(mod)
        except ImportError:
            print(f"FAIL: {mod} is required", file=sys.stderr)
            return 2
    os.makedirs(args.outdir, exist_ok=True)
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, check=False).stdout.strip() or "unknown"
    except OSError:
        commit = "unknown"
    meta = {"commit": commit, "date": time.strftime("%Y-%m-%d %H:%M %Z"),
            "host": f"{platform.platform()}, {os.cpu_count()} cpu", "versions": versions(),
            "seed": args.seed, "quick": args.quick}
    rows: list[dict] = []
    gross_ps = tuple(float(x) for x in args.gross_ps.split(","))
    if args.part in ("code_capacity", "all"):
        rows += code_capacity(args.quick, args.seed, gross_shots=args.gross_shots, gross_ps=gross_ps)
    if args.part == "gross":
        rows += code_capacity(args.quick, args.seed, gross_only=True, gross_shots=args.gross_shots,
                              gross_ps=gross_ps)
    if args.part in ("circuit", "all"):
        rows += circuit(args.quick, args.seed)
    meta["decoder_configs"] = DECODER_CONFIGS
    with open(os.path.join(args.outdir, "leader_ler.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=1)
    with open(os.path.join(args.outdir, "leader_ler.md"), "w", encoding="utf-8") as f:
        f.write(markdown(rows, meta))
    print(f"wrote {args.outdir}/leader_ler.json and leader_ler.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
