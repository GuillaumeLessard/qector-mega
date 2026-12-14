#!/usr/bin/env python3
"""Accuracy matrix of every public qector_mega decoder against an external or exact reference.

Each part fixes a code, a noise model and a seed, samples the shots once, and runs every decoder
that applies on the same shots. Every row records, for one decoder at one point:

* ``seed`` (the numpy seed vector of the point), ``shots`` decoded, ``failures``, ``refused``
  (a typed error instead of a correction, counted as a failure), ``unfaithful`` (a returned
  correction with ``H c != s``; must be 0), the logical error rate with its 95% Wilson interval;
* the paired comparison with the row's reference on the common shots: ``only_self`` /
  ``only_ref`` failures, McNemar ``z`` and the exact two-sided binomial ``p``;
* per-call latency (p50 / p99, one Python call per shot, including the call overhead), and
* the settings: the arguments the decoder was built with, plus what the object reports
  (``reported``), and per-stage counters where the decoder exposes them (``stage_stats``).

Parts (``--parts``, default all):

``ionq``      IonQ Superion presets q70, q102 and the gross [[144,12,12]] code (CSS, ``[c_x|c_z]``
              layout), independent X and Z flips at rate p. References: ldpc BP-OSD-0, BP-OSD-CS4,
              BP-OSD-CS10 and BP-LSD-0, one decoder per CSS sector.
``erasure``   The same codes with qubit erasures (rate pe, an erased qubit takes a uniform Pauli)
              plus Pauli flips at p. Each erasure decoder runs blind (flat prior
              p_eff = (1-pe) p + pe/2, no erasure input) and informed (erasure positions given);
              references: ldpc BP-OSD-CS4 blind and informed (per-shot channel update, erased
              bits at 0.5 - 1e-6). Informed rows also carry the paired gain over the blind row.
``small``     Toric codes L = 3, 4, 5, bit flips: the minimum-weight lookup table (MAP oracle of
              the iid channel), the tensor network in MAP and in coset (MLD) mode, an exact
              brute-force MLD oracle at L = 3, beam searches and the matching family; reference
              PyMatching. ``target`` says what each decoder estimates (MAP / MLD / matching).
``surface``   Stim rotated surface-code memory, circuit noise: the DEM decoders, the graph
              decoders on the flattened DEM, BP family; references PyMatching (plain, correlated)
              and ldpc BP-OSD-0 on the flattened DEM.
``neutral``   The neutral-atom repetition memory of NeutralAtomNoiseModel (Raman, Rydberg CZ,
              heralded erasure, loss, readout noise) with its rates scaled by ``--na-scale``;
              DemDecoder, PasqalDecoder and ErasureBpOsd on the DEM; reference PyMatching.
``windowed``  Toric code, phenomenological noise (data and measurement at p), T = 3d and 5d
              rounds with a perfect final round: StreamingDecoder and SlidingWindowDecoder at
              window d and 2d against full-graph PyMatching on the same trajectories.

Outputs ``OUTDIR/decoder_matrix.jsonl`` (one row per line, streamed), ``decoder_matrix.json`` and
``decoder_matrix.md``. Run with the licence in ``QECTOR_LICENSE_FILE`` (vendor and advanced
surfaces are licence-gated). Exit status 0 when every row has ``unfaithful == 0``, 1 otherwise,
2 on a missing dependency.

    python3 scripts/decoder_matrix.py OUTDIR [--parts ionq,erasure,...] [--shots N]
        [--budget-s S] [--jobs J] [--seed SEED] [--quick]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leader_ler as LL  # noqa: E402  (GF(2) helpers, codes, Wilson, McNemar)

ERASED_PRIOR = 0.5 - 1e-6

# ---------------------------------------------------------------------------------------------
# Points: the shots and how to score a decoder output
# ---------------------------------------------------------------------------------------------


class CodeCapacityPoint:
    """H (m x N) over the error bits, errors E, syndromes S and the logical blocks."""

    kind = "code_capacity"

    def __init__(self, H, E, blocks):
        import scipy.sparse as sp

        self.H = H
        self.Hs = sp.csr_matrix(H.astype(np.int32))
        self.E = E
        self.S = (E.astype(np.int64) @ H.T.astype(np.int64) % 2).astype(np.uint8)
        self.blocks = blocks  # [(column slice, logical matrix)]
        self.shots = E.shape[0]

    def syndrome(self, i):
        return self.S[i]

    def score(self, i, out):
        kind, vec = out
        if kind == "fail":
            return bool(vec), False
        c = np.asarray(vec, dtype=np.uint8).reshape(-1)
        if c.shape[0] != self.H.shape[1]:
            raise ValueError(f"correction length {c.shape[0]} != {self.H.shape[1]}")
        unfaithful = not np.array_equal((self.Hs @ c.astype(np.int32)) % 2, self.S[i])
        r = self.E[i] ^ c
        fail = any(((L.astype(np.int64) @ r[sl].astype(np.int64)) % 2).any() for sl, L in self.blocks)
        return fail, unfaithful


class DemPoint:
    """Detector samples S and observables O; the flattened graphlike DEM (H, Lobs, priors)."""

    kind = "dem"

    def __init__(self, S, O, H, Lobs):
        import scipy.sparse as sp

        self.S = S
        self.O = O
        self.H = H
        self.Hs = sp.csr_matrix(H.astype(np.int32))
        self.Ls = sp.csr_matrix(Lobs.astype(np.int32))
        self.shots = S.shape[0]

    def syndrome(self, i):
        return self.S[i]

    def score(self, i, out):
        kind, vec = out
        if kind == "obs":
            pred = np.asarray(vec, dtype=np.uint8).reshape(-1)
            return bool((pred != self.O[i]).any()), False
        c = np.asarray(vec, dtype=np.uint8).reshape(-1)
        if c.shape[0] != self.Hs.shape[1]:
            raise ValueError(f"correction length {c.shape[0]} != {self.Hs.shape[1]} mechanisms")
        unfaithful = not np.array_equal((self.Hs @ c.astype(np.int32)) % 2, self.S[i])
        pred = (self.Ls @ c.astype(np.int32)) % 2
        return bool((pred != self.O[i]).any()), unfaithful


class WindowedPoint:
    """Toric code over T rounds: raw syndromes, detection events, final error, logicals."""

    kind = "windowed"

    def __init__(self, H, L, raw, det, Efinal):
        self.H = H
        self.L = L
        self.raw = raw  # (shots, T, m)
        self.det = det
        self.E = Efinal
        self.shots = raw.shape[0]

    def syndrome(self, i):
        return self.raw[i]

    def score(self, i, out):
        _, vec = out
        c = np.asarray(vec, dtype=np.uint8).reshape(-1)
        unfaithful = not np.array_equal((self.H.astype(np.int64) @ c) % 2, self.raw[i][-1])
        fail = bool(((self.L.astype(np.int64) @ (self.E[i] ^ c)) % 2).any())
        return fail, unfaithful


# ---------------------------------------------------------------------------------------------
# Running one decoder over a point
# ---------------------------------------------------------------------------------------------

REPORTED_FIELDS = ("backend", "tracking_backend", "bp_schedule", "ms_scaling_factor", "osd_method",
                   "osd_order", "bp_iters", "lsd_order", "lsd_method", "bp_method", "half_iters",
                   "prior_mode", "priority", "is_hyperedge", "method", "correlations_enabled",
                   "hyperedge_route", "window_size", "chi", "frontier_width", "n_logicals",
                   "is_space_time", "schedule", "max_iter", "input_vector_type", "code_name",
                   "preset", "is_joint", "backend_kind", "table_size", "engine", "damping")


def reported(objs) -> dict:
    seen = {}
    for obj in objs:
        if obj is None:
            continue
        for f in REPORTED_FIELDS:
            if f in seen:
                continue
            try:
                v = getattr(obj, f)
                v = v() if callable(v) else v
            except Exception:
                continue
            seen[f] = v if isinstance(v, (int, float, str, bool)) or v is None else str(v)
    return seen


def run_decoder(spec, pt, max_shots, budget_s):
    """spec: dict(name, family, target, ref, given, build) where build() -> (fn, objs, stats_fn).
    fn(i) -> ("corr" | "obs" | "fail", value)."""
    row = {"decoder": spec["name"], "family": spec["family"], "target": spec.get("target", ""),
           "reference": spec.get("ref"), "constructed_with": spec.get("given", {})}
    t_build = time.perf_counter()
    try:
        fn, objs, stats_fn = spec["build"]()
    except Exception as exc:  # construction refused: a typed error is a result, not a crash
        row.update(shots=0, failures=0, refused=0, unfaithful=0, build_error=f"{type(exc).__name__}: {exc}"[:300])
        row["fails"] = []
        return row
    row["build_s"] = round(time.perf_counter() - t_build, 3)
    fails, lat = [], []
    refused = unfaithful = 0
    first_error = None
    t0 = time.perf_counter()
    for i in range(min(max_shots, pt.shots)):
        if i >= 50 and time.perf_counter() - t0 > budget_s:
            break
        ts = time.perf_counter_ns()
        try:
            out = fn(i)
            lat.append(time.perf_counter_ns() - ts)
        except Exception as exc:
            lat.append(time.perf_counter_ns() - ts)
            refused += 1
            fails.append(True)
            if first_error is None:
                first_error = f"{type(exc).__name__}: {exc}"[:300]
            continue
        try:
            f, u = pt.score(i, out)
        except Exception as exc:  # an output this harness cannot score: report it, never guess
            row["score_error"] = f"{type(exc).__name__}: {exc}"[:300]
            break
        unfaithful += int(u)
        fails.append(bool(f))
    n = len(fails)
    k = int(sum(fails))
    lo, hi = LL.wilson(k, n)
    lat_us = np.array(lat, dtype=np.float64) / 1000.0
    row.update(shots=n, failures=k, refused=refused, unfaithful=unfaithful,
               ler=(k / n if n else None), ci95=[lo, hi],
               p50_us=float(np.percentile(lat_us, 50)) if n else None,
               p99_us=float(np.percentile(lat_us, 99)) if n else None,
               total_s=round(time.perf_counter() - t0, 3),
               budget_stop=n < min(max_shots, pt.shots))
    if first_error:
        row["first_error"] = first_error
    row["reported"] = reported(objs)
    if stats_fn is not None:
        try:
            st = stats_fn()
            row["stage_stats"] = {str(a): (b if isinstance(b, (int, float, str, bool)) or b is None else str(b))
                                  for a, b in dict(st).items()}
        except Exception as exc:
            row["stage_stats"] = {"error": str(exc)[:200]}
    row["fails"] = fails
    return row


def pair(row, other, label="vs_reference", pt=None):
    a, b = row.get("fails") or [], other.get("fails") or []
    m = min(len(a), len(b))
    if m == 0:
        return
    fa, fb = np.array(a[:m]), np.array(b[:m])
    only_self = int((fa & ~fb).sum())
    only_ref = int((~fa & fb).sum())
    z, p = LL.mcnemar(only_self, only_ref)
    row[label] = {"reference": other["decoder"], "common_shots": m, "only_self": only_self,
                  "only_ref": only_ref, "mcnemar_z": round(z, 3), "mcnemar_exact_p": p}
    tie = getattr(pt, "tie", None)
    if tie is not None:
        nt = ~np.asarray(tie[:m], dtype=bool)
        row[label]["non_tie"] = {"shots": int(nt.sum()), "only_self": int((fa & ~fb & nt).sum()),
                                 "only_ref": int((~fa & fb & nt).sum())}


def run_point(job):
    part, label, meta, make_point, specs, max_shots, budget_s = job
    try:
        pt = make_point()
    except Exception:
        return [{"part": part, "point": label, **meta, "point_error": traceback.format_exc()[-800:]}]
    rows = {}
    order = [s for s in specs if s.get("is_ref")] + [s for s in specs if not s.get("is_ref")]
    for spec in order:
        rows[spec["name"]] = run_decoder(spec, pt, max_shots, budget_s)
    for spec in specs:
        r = rows[spec["name"]]
        try:
            if spec.get("ref") in rows:
                pair(r, rows[spec["ref"]], pt=pt)
            if spec.get("ref2") in rows:
                pair(r, rows[spec["ref2"]], "vs_reference_2", pt=pt)
            if spec.get("blind") in rows:
                pair(r, rows[spec["blind"]], "vs_blind")
        except Exception as exc:  # keep the decoded rows whatever the statistics do
            r["pair_error"] = f"{type(exc).__name__}: {exc}"[:300]
    out = []
    for spec in specs:
        r = rows[spec["name"]]
        f = np.array(r.pop("fails", None) or [], dtype=np.uint8)
        # Per-shot failure bits (packbits, hex) so any pairing can be recomputed offline.
        r["fail_bits_hex"] = np.packbits(f).tobytes().hex() if f.size else ""
        out.append({"part": part, "point": label, **meta, **r})
    return out


# ---------------------------------------------------------------------------------------------
# Helpers shared by the parts
# ---------------------------------------------------------------------------------------------


def ultra(d, s):
    """UltraBeamDecoder.decode returns (correction, faithful): a failed search is (zeros, False), an honest flag
    and not a correction, so it is scored as a refusal."""
    c, faithful = d.decode(s)
    if not faithful:
        raise RuntimeError("UltraBeamDecoder search failed (faithful=False)")
    return c


def c2q_of(H):
    return [list(map(int, np.nonzero(r)[0])) for r in H]


def u8(x):
    return np.ascontiguousarray(x, dtype=np.uint8)


def css_blocks(H, n):
    """Split a [c_x|c_z] check matrix into its two CSS sectors and their logical matrices."""
    left = [r for r in range(H.shape[0]) if not H[r, n:].any()]
    right = [r for r in range(H.shape[0]) if not H[r, :n].any()]
    assert len(left) + len(right) == H.shape[0], "not a CSS [c_x|c_z] layout"
    ha, hb = H[left][:, :n], H[right][:, n:]
    assert not ((ha.astype(np.int64) @ hb.T.astype(np.int64)) % 2).any(), "sectors do not commute"
    la = LL.z_logicals(hb, ha)  # residual in sector a is trivial iff in rowspace(hb)
    lb = LL.z_logicals(ha, hb)
    return left, right, ha, hb, [(slice(0, n), la), (slice(n, 2 * n), lb)]


def ldpc_sector_spec(name, ha, hb, rows_a, rows_b, n, given, holder, prior, informed=None, is_ref=True):
    """ldpc decoder run per CSS sector, combined to [c_x|c_z]; informed(i) -> per-bit probabilities."""
    from ldpc import BpLsdDecoder, BpOsdDecoder

    kw = dict(given)
    cls = BpLsdDecoder if kw.pop("_cls", "osd") == "lsd" else BpOsdDecoder

    def build():
        da = cls(ha, error_rate=prior, **kw)
        db = cls(hb, error_rate=prior, **kw)

        def fn(i):
            s = holder["pt"].S[i]
            if informed is not None:
                probs = informed(i)
                da.update_channel_probs(list(map(float, probs[:n])))
                db.update_channel_probs(list(map(float, probs[n:])))
            ca = np.asarray(da.decode(u8(s[rows_a])), dtype=np.uint8)
            cb = np.asarray(db.decode(u8(s[rows_b])), dtype=np.uint8)
            return ("corr", np.concatenate([ca, cb]))
        return fn, [da], None
    return {"name": name, "family": "ldpc reference", "target": "BP+OSD/LSD (approx. MAP)", "is_ref": is_ref,
            "given": {**kw, "error_rate": prior, "decoder": cls.__name__, "per_css_sector": True,
                      "informed": informed is not None}, "build": build}


# ---------------------------------------------------------------------------------------------
# Part: IonQ presets and the gross code
# ---------------------------------------------------------------------------------------------


IONQ_PS = {"q70": (0.02, 0.04), "q102": (0.02, 0.04), "gross": (0.04, 0.06)}


def ionq_jobs(args):
    import qector_mega as qm

    jobs = []
    for code, ps in IONQ_PS.items():
        for p in ps:
            jobs.append(("ionq", f"{code} p={p}", {"code": code, "p": p}, code, p))
    out = []
    for part, label, meta, code, p in jobs:
        out.append(_ionq_job(part, label, meta, code, p, args, qm))
    return out


def _ionq_matrix(code):
    import qector_mega as qm

    sup = qm.IonQSuperionDecoder(code, 0.01)
    n = sup.n_qubits
    c2q = sup.check_to_qubits
    H = np.zeros((len(c2q), 2 * n), dtype=np.uint8)
    for r, qs in enumerate(c2q):
        H[r, qs] = 1
    return H, n, c2q


def _ionq_job(part, label, meta, code, p, args, qm):
    H, n, c2q = _ionq_matrix(code)
    left, right, ha, hb, blocks = css_blocks(H, n)
    seed = [args.seed, 1, sum(map(ord, code)), int(p * 1e6)]
    meta = {**meta, "n_qubits": n, "n_error_bits": 2 * n, "n_checks": H.shape[0], "seed": seed,
            "noise": "independent X and Z flips at rate p on every qubit (code capacity)"}
    holder = {}

    def make_point():
        rng = np.random.default_rng(seed)
        E = (rng.random((args.shots, 2 * n)) < p).astype(np.uint8)
        pt = CodeCapacityPoint(H, E, blocks)
        holder["pt"] = pt
        return pt

    N = 2 * n
    params = qm.NeutralAtomParams()

    def S(i):
        return holder["pt"].S[i]

    def simple(name, family, target, ref, given, ctor, call=lambda d, s: d.decode(s), stats=None, is_ref=False,
               ref2=None):
        def build():
            d = ctor()
            return (lambda i: ("corr", call(d, S(i)))), [d], (lambda: stats(d)) if stats else None
        return {"name": name, "family": family, "target": target, "ref": ref, "ref2": ref2, "given": given,
                "build": build, "is_ref": is_ref}

    specs = []
    # References, per CSS sector (ldpc decodes one parity-check matrix).
    rows_a, rows_b = np.array(left), np.array(right)
    for nm_, given in (("ldpc bp_osd0", {"bp_method": "product_sum", "max_iter": 80, "osd_method": "osd0", "osd_order": 0}),
                       ("ldpc bp_osd_cs4", {"bp_method": "product_sum", "max_iter": 80, "osd_method": "osd_cs", "osd_order": 4}),
                       ("ldpc bp_osd_cs10", {"bp_method": "product_sum", "max_iter": 80, "osd_method": "osd_cs", "osd_order": 10}),
                       ("ldpc bp_lsd0", {"_cls": "lsd", "bp_method": "product_sum", "max_iter": 80, "lsd_order": 0})):
        specs.append(ldpc_sector_spec(nm_, ha, hb, rows_a, rows_b, n, given, holder, p))

    def preset(cls):
        return lambda: getattr(cls, code)(p)

    def sup_pref(method):
        def ctor():
            d = qm.IonQSuperionDecoder(code, p)
            if method:
                getattr(d, method)()
            return d
        return ctor

    O0, CS4 = "ldpc bp_osd0", "ldpc bp_osd_cs4"
    for method, ref, ref2 in ((None, O0, CS4), ("prefer_beam", CS4, O0), ("prefer_ultra_beam", CS4, O0),
                              ("prefer_cascade", O0, CS4)):
        specs.append(simple(f"IonQSuperionDecoder {method or 'default'}", "ionq", "approx. MAP", ref,
                            {"code": code, "error_rate": p, "route": method or "default"}, sup_pref(method), ref2=ref2))
    def sup_osd(order):
        def ctor():
            d = qm.IonQSuperionDecoder(code, p)
            d.set_osd_order(order)
            return d
        return ctor
    specs.append(simple("IonQSuperionDecoder osd_order=4", "ionq", "approx. MAP", CS4,
                        {"code": code, "error_rate": p, "set_osd_order": 4}, sup_osd(4), ref2=O0))
    specs.append(simple("IonQBeamDecoder preset", "ionq", "approx. MAP", CS4,
                        {"preset": code, "error_rate": p}, preset(qm.IonQBeamDecoder), ref2=O0))
    specs.append(simple("TwoStageDecoder preset", "composite", "approx. MAP", O0,
                        {"preset": code, "error_rate": p}, preset(qm.TwoStageDecoder), stats=lambda d: d.stats(), ref2=CS4))
    for pr in ("accuracy", "balanced", "speed"):
        specs.append(simple(f"AutoDecoder {pr}", "composite", "routed", O0,
                            {"code": code, "error_rate": p, "priority": pr},
                            (lambda pr=pr: qm.AutoDecoder(code, p, pr)), ref2=CS4))
    specs.append(simple("BPOSDDecoder exact osd0", "bp", "approx. MAP", "ldpc bp_osd0",
                        {"bp_method": "exact", "osd_order": 0}, lambda: qm.BPOSDDecoder(c2q, N, p, bp_method="exact", osd_order=0),
                        ref2=CS4))
    specs.append(simple("BPOSDDecoder exact osd_cs4", "bp", "approx. MAP", "ldpc bp_osd_cs4",
                        {"bp_method": "exact", "osd_order": 4, "osd_method": "osd_cs"},
                        lambda: qm.BPOSDDecoder(c2q, N, p, bp_method="exact", osd_order=4)))
    specs.append(simple("BPOSDDecoder exact osd_cs8", "bp", "approx. MAP", "ldpc bp_osd_cs10",
                        {"bp_method": "exact", "osd_order": 8, "osd_method": "osd_cs"},
                        lambda: qm.BPOSDDecoder(c2q, N, p, bp_method="exact", osd_order=8)))
    # bp_iters=80 matches the ldpc reference (max_iter=80) and leader_ler.py; the class's Python default is 30.
    specs.append(simple("BpLsdDecoder lsd0", "bp", "approx. MAP", "ldpc bp_lsd0", {"lsd_order": 0, "bp_iters": 80},
                        lambda: qm.BpLsdDecoder(c2q, N, p, bp_iters=80)))
    specs.append(simple("BpLsdDecoder lsd0 constructor default", "bp", "approx. MAP", "ldpc bp_lsd0", {"lsd_order": 0},
                        lambda: qm.BpLsdDecoder(c2q, N, p)))
    specs.append(simple("RelayBpDecoder", "bp", "approx. MAP", CS4, {"error_rate": p, "defaults": True},
                        lambda: qm.RelayBpDecoder(c2q, N, error_rate=p), stats=lambda d: d.stats(), ref2=O0))
    specs.append(simple("BeamSearchDecoder", "search", "approx. MAP", "ldpc bp_osd_cs4", {"error_rate": p},
                        lambda: qm.BeamSearchDecoder(c2q, N, p)))
    specs.append(simple("UltraBeamDecoder", "search", "approx. MAP", "ldpc bp_osd_cs4", {"config": "default"},
                        lambda: qm.UltraBeamDecoder(c2q, N), call=ultra))
    specs.append(simple("TensorNetworkDecoder MAP", "tensor", "MAP (chi-truncated)", "ldpc bp_osd_cs4",
                        {"error_rate": p, "chi": "default"}, lambda: qm.TensorNetworkDecoder(c2q, N, p)))
    specs.append(simple("ErasureBpOsd no erasures", "erasure", "approx. MAP", "ldpc bp_osd_cs4",
                        {"priors": "flat p", "damping": "default"}, lambda: qm.ErasureBpOsd(c2q, N, [p] * N),
                        call=lambda d, s: d.decode(list(map(int, s)))))
    specs.append(simple("ErasureBpOsd no erasures damping=1.0 (pre-r4 default)", "erasure", "approx. MAP", "ldpc bp_osd_cs4",
                        {"priors": "flat p", "damping": 1.0}, lambda: qm.ErasureBpOsd(c2q, N, [p] * N, damping=1.0),
                        call=lambda d, s: d.decode(list(map(int, s)))))
    specs.append(simple("ErasureBpOsd no erasures osd_order=4", "erasure", "approx. MAP", "ldpc bp_osd_cs4",
                        {"priors": "flat p", "osd_order": 4}, lambda: qm.ErasureBpOsd(c2q, N, [p] * N, osd_order=4),
                        call=lambda d, s: d.decode(list(map(int, s)))))
    specs.append(simple("ErasureBeamSearch no erasures", "erasure", "approx. MAP", "ldpc bp_osd_cs4",
                        {"priors": "flat p"}, lambda: qm.ErasureBeamSearch(c2q, N, [p] * N), call=lambda d, s: d.decode(list(map(int, s)))))
    for eng in ("bp_osd", "beam"):
        specs.append(simple(f"PasqalDecoder engine={eng} no loss", "pasqal", "approx. MAP", "ldpc bp_osd_cs4",
                            {"priors": "flat p", "beam_width": 16, "engine": eng, "erasure_columns": "all, loss bits 0"},
                            (lambda eng=eng: qm.PasqalDecoder(c2q, N, [p] * N, list(range(N)), params, 16, engine=eng)),
                            call=lambda d, s: d.decode_with_loss_bits(list(map(int, s)), [0] * N)))
    specs.append(simple("AmbiguityClusterDecoder", "search", "heuristic", "ldpc bp_osd_cs4", {"error_rate": p},
                        lambda: qm.AmbiguityClusterDecoder(c2q, N, p)))
    return ("ionq", label, meta, (lambda: make_point()), specs, args.shots, args.budget_s)


# ---------------------------------------------------------------------------------------------
# Part: erasures (Pasqal / erasure decoders)
# ---------------------------------------------------------------------------------------------

ERASURE_CASES = (("q70", 0.01, 0.10), ("gross", 0.02, 0.15), ("gross", 0.03, 0.10))


def erasure_jobs(args):
    import qector_mega as qm

    return [_erasure_job(code, p, pe, args, qm) for code, p, pe in ERASURE_CASES]


def _erasure_job(code, p, pe, args, qm):
    H, n, c2q = _ionq_matrix(code)
    left, right, ha, hb, blocks = css_blocks(H, n)
    N = 2 * n
    p_eff = (1 - pe) * p + pe / 2
    seed = [args.seed, 2, sum(map(ord, code)), int(p * 1e6), int(pe * 1e6)]
    meta = {"code": code, "p": p, "pe": pe, "p_eff": p_eff, "n_qubits": n, "seed": seed,
            "noise": "each qubit erased w.p. pe (uniform Pauli, position known), else X and Z flips at p"}
    holder = {}

    def make_point(seed=seed, n=n, N=N, H=H, blocks=blocks, p=p, pe=pe, holder=holder):
        rng = np.random.default_rng(seed)
        erased = rng.random((args.shots, n)) < pe
        mask = np.concatenate([erased, erased], axis=1)
        flips = np.where(mask, rng.random((args.shots, N)) < 0.5, rng.random((args.shots, N)) < p)
        pt = CodeCapacityPoint(H, flips.astype(np.uint8), blocks)
        pt.mask = mask.astype(np.uint8)
        holder["pt"] = pt
        return pt

    def S(i, holder=holder):
        return holder["pt"].S[i]

    def M(i, holder=holder):
        return holder["pt"].mask[i]

    def informed_probs(i, holder=holder, p=p):
        return np.where(holder["pt"].mask[i] == 1, ERASED_PRIOR, p)

    specs = []
    rows_a, rows_b = np.array(left), np.array(right)
    cs4 = {"bp_method": "product_sum", "max_iter": 80, "osd_method": "osd_cs", "osd_order": 4}
    specs.append(ldpc_sector_spec("ldpc bp_osd_cs4 blind", ha, hb, rows_a, rows_b, n, cs4, holder, p_eff))
    specs.append(ldpc_sector_spec("ldpc bp_osd_cs4 informed", ha, hb, rows_a, rows_b, n, cs4, holder, p,
                                  informed=informed_probs))

    def mk(name, ref, blind, given, ctor, call):
        def build(ctor=ctor, call=call):
            d = ctor()
            return (lambda i: ("corr", call(d, i))), [d], None
        return {"name": name, "family": "erasure", "target": "approx. MAP", "ref": ref, "blind": blind,
                "given": given, "build": build}

    params = qm.NeutralAtomParams()
    L = lambda s: list(map(int, s))  # noqa: E731
    specs += [
        mk("ErasureBpOsd blind", "ldpc bp_osd_cs4 blind", None, {"priors": "p_eff", "osd_order": 4},
           lambda c2q=c2q, N=N, p_eff=p_eff: qm.ErasureBpOsd(c2q, N, [p_eff] * N, osd_order=4),
           lambda d, i: d.decode(L(S(i)))),
        mk("ErasureBpOsd informed", "ldpc bp_osd_cs4 informed", "ErasureBpOsd blind", {"priors": "p", "osd_order": 4},
           lambda c2q=c2q, N=N, p=p: qm.ErasureBpOsd(c2q, N, [p] * N, osd_order=4),
           lambda d, i, N=N: d.decode_with_erasures(L(S(i)), qm.ErasureMask(L(M(i)), N))),
        mk("ErasureBpOsd informed damping=1.0 (pre-r4 default)", "ldpc bp_osd_cs4 informed", "ErasureBpOsd blind",
           {"priors": "p", "osd_order": 4, "damping": 1.0},
           lambda c2q=c2q, N=N, p=p: qm.ErasureBpOsd(c2q, N, [p] * N, osd_order=4, damping=1.0),
           lambda d, i, N=N: d.decode_with_erasures(L(S(i)), qm.ErasureMask(L(M(i)), N))),
        mk("ErasureBeamSearch blind", "ldpc bp_osd_cs4 blind", None, {"priors": "p_eff"},
           lambda c2q=c2q, N=N, p_eff=p_eff: qm.ErasureBeamSearch(c2q, N, [p_eff] * N),
           lambda d, i: d.decode(L(S(i)))),
        mk("ErasureBeamSearch informed", "ldpc bp_osd_cs4 informed", "ErasureBeamSearch blind", {"priors": "p"},
           lambda c2q=c2q, N=N, p=p: qm.ErasureBeamSearch(c2q, N, [p] * N),
           lambda d, i, N=N: d.decode_with_erasures(L(S(i)), qm.ErasureMask(L(M(i)), N))),
        mk("PasqalDecoder blind", "ldpc bp_osd_cs4 blind", None, {"priors": "p_eff", "beam_width": 16, "loss_bits": "zeros"},
           lambda c2q=c2q, N=N, p_eff=p_eff: qm.PasqalDecoder(c2q, N, [p_eff] * N, list(range(N)), params, 16),
           lambda d, i, N=N: d.decode_with_loss_bits(L(S(i)), [0] * N)),
        mk("PasqalDecoder informed", "ldpc bp_osd_cs4 informed", "PasqalDecoder blind",
           {"priors": "p", "beam_width": 16, "loss_bits": "erased positions"},
           lambda c2q=c2q, N=N, p=p: qm.PasqalDecoder(c2q, N, [p] * N, list(range(N)), params, 16),
           lambda d, i: d.decode_with_loss_bits(L(S(i)), L(M(i)))),
        mk("PasqalDecoder engine=beam informed", "ldpc bp_osd_cs4 informed", "PasqalDecoder blind",
           {"priors": "p", "beam_width": 16, "engine": "beam", "loss_bits": "erased positions"},
           lambda c2q=c2q, N=N, p=p: qm.PasqalDecoder(c2q, N, [p] * N, list(range(N)), params, 16, engine="beam"),
           lambda d, i: d.decode_with_loss_bits(L(S(i)), L(M(i)))),
        mk("IonQSuperionDecoder blind", "ldpc bp_osd_cs4 blind", None, {"code": code, "error_rate": "p_eff"},
           lambda code=code, p_eff=p_eff: qm.IonQSuperionDecoder(code, p_eff), lambda d, i: d.decode(S(i))),
        mk("IonQSuperionDecoder informed", "ldpc bp_osd_cs4 informed", "IonQSuperionDecoder blind",
           {"code": code, "error_rate": "p", "erasures": "per error bit"},
           lambda code=code, p=p: qm.IonQSuperionDecoder(code, p),
           lambda d, i: d.decode_with_erasures(S(i), M(i))),
    ]
    return ("erasure", f"{code} p={p} pe={pe}", meta, make_point, specs, args.shots, args.budget_s)

# ---------------------------------------------------------------------------------------------
# Part: small codes, exact oracles
# ---------------------------------------------------------------------------------------------


def toric(L):
    n = 2 * L * L

    def h(a, b):
        return (a % L) * L + (b % L)

    def v(a, b):
        return L * L + (a % L) * L + (b % L)
    hz = np.zeros((L * L, n), np.uint8)
    hx = np.zeros((L * L, n), np.uint8)
    for x in range(L):
        for y in range(L):
            i = x * L + y
            for q in (h(x, y), h(x, y - 1), v(x, y), v(x - 1, y)):
                hz[i, q] = 1
            for q in (h(x, y), h(x + 1, y), v(x, y), v(x, y + 1)):
                hx[i, q] = 1
    assert not ((hx.astype(int) @ hz.T.astype(int)) % 2).any()
    return hx, hz


def mld_oracle(hz, Lz, p):
    """Exact coset MLD over all 2^n errors (small n): syndrome int -> most likely logical class."""
    n = hz.shape[1]
    assert n <= 22
    idx = np.arange(2 ** n, dtype=np.int64)
    bits = ((idx[:, None] >> np.arange(n)) & 1).astype(np.uint8)
    w = bits.sum(axis=1)
    prob = (p ** w) * ((1 - p) ** (n - w))
    syn = (bits.astype(np.int64) @ hz.T.astype(np.int64)) % 2
    cls = (bits.astype(np.int64) @ Lz.T.astype(np.int64)) % 2
    skey = syn @ (1 << np.arange(hz.shape[0], dtype=np.int64))
    ckey = cls @ (1 << np.arange(Lz.shape[0], dtype=np.int64))
    nk = 2 ** Lz.shape[0]
    table = np.zeros((2 ** hz.shape[0], nk))
    np.add.at(table, (skey, ckey), prob)
    top2 = np.sort(table, axis=1)[:, -2:]
    tie = (top2[:, 1] > 0) & (top2[:, 1] - top2[:, 0] <= 1e-12 * top2[:, 1])
    return table.argmax(axis=1), tie, (1 << np.arange(hz.shape[0], dtype=np.int64)), (1 << np.arange(Lz.shape[0], dtype=np.int64))


def _built_lookup(qm, c2q, n):
    """The constructor does not fill the table (decode falls back to Union-Find until build_table)."""
    d = qm.LookupTableDecoder(c2q, n)
    d.build_table(1 << 22)
    return d


def small_jobs(args):
    out = []
    for Lsz in (3, 4, 5):
        for p in (0.06, 0.10):
            out.append(_small_job(Lsz, p, args))
    return out


def _small_job(Lsz, p, args):
    import pymatching
    import qector_mega as qm

    hx, hz = toric(Lsz)
    n = hz.shape[1]
    Lz = LL.z_logicals(hx, hz)
    c2q = c2q_of(hz)
    cx = c2q_of(hx)
    seed = [args.seed, 3, Lsz, int(p * 1e6)]
    meta = {"code": f"toric L={Lsz}", "p": p, "n_qubits": n, "seed": seed,
            "noise": "bit flips at p (code capacity, Z sector)"}
    holder = {}

    def make_point(seed=seed, hz=hz, Lz=Lz, n=n, p=p, holder=holder):
        rng = np.random.default_rng(seed)
        E = (rng.random((args.shots, n)) < p).astype(np.uint8)
        pt = CodeCapacityPoint(hz, E, [(slice(0, n), Lz)])
        if Lsz == 3:  # exact coset MLD over all 2^18 errors; ties flagged per shot
            best, tie, sw, cw = mld_oracle(hz, Lz, p)
            skeys = pt.S.astype(np.int64) @ sw
            pt.oracle_best = best[skeys]
            pt.tie = tie[skeys]
            pt.true_cls = ((E.astype(np.int64) @ Lz.T.astype(np.int64)) % 2) @ cw
        holder["pt"] = pt
        return pt

    def S(i, holder=holder):
        return holder["pt"].S[i]

    w = float(np.log((1 - p) / p))

    def mk(name, family, target, ref, given, ctor, call=lambda d, s: d.decode(s), is_ref=False):
        def build(ctor=ctor, call=call):
            d = ctor()
            return (lambda i: ("corr", call(d, S(i)))), [d], None
        return {"name": name, "family": family, "target": target, "ref": ref, "given": given,
                "build": build, "is_ref": is_ref}

    specs = [
        mk("pymatching", "reference", "matching (MWPM = MAP on this graph)", None, {"weights": "uniform"},
           lambda hz=hz, w=w: pymatching.Matching(hz, weights=w), is_ref=True),
        mk("LookupTableDecoder", "exact",
           "MAP oracle (minimum weight, complete table)" if Lsz <= 4 else "minimum-weight table (partial) + Union-Find fallback",
           None, {"build_table": 1 << 22}, lambda c2q=c2q, n=n: _built_lookup(qm, c2q, n), is_ref=True),
        mk("TensorNetworkDecoder MAP exact", "tensor", "MAP (chi = 2^20, exact here)", "LookupTableDecoder",
           {"chi": 2 ** 20}, lambda c2q=c2q, n=n, p=p: qm.TensorNetworkDecoder(c2q, n, p, chi=2 ** 20)),
        mk("TensorNetworkDecoder coset", "tensor", "MLD (coset, chi = 2^20)", "pymatching",
           {"chi": 2 ** 20, "css_partner": "Hx"}, lambda c2q=c2q, n=n, p=p, cx=cx: qm.TensorNetworkDecoder(c2q, n, p, chi=2 ** 20, css_partner=cx)),
        mk("TensorNetworkDecoder MAP chi=16", "tensor", "MAP (chi-truncated)", "LookupTableDecoder",
           {"chi": 16}, lambda c2q=c2q, n=n, p=p: qm.TensorNetworkDecoder(c2q, n, p, chi=16)),
        mk("BeamSearchDecoder", "search", "approx. MAP", "LookupTableDecoder", {"error_rate": p},
           lambda c2q=c2q, n=n, p=p: qm.BeamSearchDecoder(c2q, n, p)),
        mk("UltraBeamDecoder", "search", "approx. MAP", "LookupTableDecoder", {"config": "default"},
           lambda c2q=c2q, n=n: qm.UltraBeamDecoder(c2q, n), call=ultra),
        mk("SparseBlossomDecoder", "matching", "matching", "pymatching", {"edge_weights": "uniform"},
           lambda c2q=c2q, n=n, w=w: qm.SparseBlossomDecoder(c2q, n, [w] * n)),
        mk("BlossomDecoder", "matching", "matching", "pymatching", {"edge_weights": "uniform"},
           lambda c2q=c2q, n=n, w=w: qm.BlossomDecoder(c2q, n, [w] * n)),
        mk("UnionFindDecoder", "matching", "union-find", "pymatching", {},
           lambda c2q=c2q, n=n: qm.UnionFindDecoder(c2q, n)),
        mk("FastUnionFindDecoder", "matching", "union-find", "pymatching", {},
           lambda c2q=c2q, n=n: qm.FastUnionFindDecoder(c2q, n)),
        mk("BatchDecoder", "matching", "union-find", "pymatching", {},
           lambda c2q=c2q, n=n: qm.BatchDecoder(c2q, n)),
        mk("CPUBatchDecoder", "matching", "union-find", "pymatching", {},
           lambda c2q=c2q, n=n: qm.CPUBatchDecoder(c2q, n)),
        mk("HybridCascadeDecoder", "composite", "UF then escalation", "pymatching", {"edge_weights": "uniform"},
           lambda c2q=c2q, n=n, w=w: qm.HybridCascadeDecoder(c2q, n, [w] * n)),
        mk("BPOSDDecoder exact osd_cs4", "bp", "approx. MAP", "pymatching", {"osd_order": 4},
           lambda c2q=c2q, n=n, p=p: qm.BPOSDDecoder(c2q, n, p, bp_method="exact", osd_order=4)),
    ]
    if Lsz == 3:
        def oracle_build(holder=holder):
            def fn(i):
                pt = holder["pt"]
                return ("fail", int(pt.true_cls[i]) != int(pt.oracle_best[i]))
            return fn, [], (lambda: {"tie_shots": int(holder["pt"].tie.sum()),
                                     "note": "shots whose syndrome has two equally likely cosets"})
        specs.insert(2, {"name": "exact MLD oracle", "family": "exact", "target": "MLD (exact coset sum, ties to the lowest class)",
                         "ref": None, "given": {"method": "all 2^n errors"}, "build": oracle_build, "is_ref": True})
        for s_ in specs:
            if s_["name"] == "TensorNetworkDecoder coset":
                s_["ref"] = "exact MLD oracle"
    return ("small", f"toric L={Lsz} p={p}", meta, make_point, specs, args.shots, args.budget_s)

# ---------------------------------------------------------------------------------------------
# Parts on Stim circuits: surface memory and the neutral-atom repetition memory
# ---------------------------------------------------------------------------------------------


def flatten_dem(dem):
    """Graphlike components of a decomposed DEM: H (dets x mechs), Lobs (obs x mechs), priors."""
    comps = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        cur_d, cur_o = [], []
        parts = []
        for t in inst.targets_copy():
            if t.is_separator():
                parts.append((cur_d, cur_o))
                cur_d, cur_o = [], []
            elif t.is_relative_detector_id():
                cur_d.append(t.val)
            elif t.is_logical_observable_id():
                cur_o.append(t.val)
        parts.append((cur_d, cur_o))
        for ds, os_ in parts:
            ds = tuple(sorted(set(x for x in ds if ds.count(x) % 2)))
            os_ = tuple(sorted(set(x for x in os_ if os_.count(x) % 2)))
            if not ds:
                continue
            key = (ds, os_)
            q = comps.get(key, 0.0)
            comps[key] = q * (1 - p) + p * (1 - q)
    keys = list(comps)
    H = np.zeros((dem.num_detectors, len(keys)), np.uint8)
    Lo = np.zeros((dem.num_observables, len(keys)), np.uint8)
    pri = np.zeros(len(keys))
    for j, (ds, os_) in enumerate(keys):
        H[list(ds), j] = 1
        if os_:
            Lo[list(os_), j] = 1
        pri[j] = min(max(comps[(ds, os_)], 1e-12), 0.5 - 1e-9)
    return H, Lo, pri


def dem_specs(dem_text, holder, H, Lo, pri, with_ldpc=True, with_heavy=True, pasqal=True):
    import pymatching
    import stim
    import qector_mega as qm

    dem = stim.DetectorErrorModel(dem_text)
    c2q = c2q_of(H)
    M = H.shape[1]
    w = list(map(float, np.log((1 - pri) / pri)))
    pmean = float(pri.mean())

    def S(i):
        return holder["pt"].S[i]

    def mk(name, family, target, ref, given, ctor, call, kind="corr", is_ref=False, stats=None):
        def build(ctor=ctor, call=call):
            d = ctor()
            return (lambda i: (kind, call(d, S(i)))), [d], (lambda: stats(d)) if stats else None
        return {"name": name, "family": family, "target": target, "ref": ref, "given": given,
                "build": build, "is_ref": is_ref}

    dec = lambda d, s: d.decode(s)  # noqa: E731
    specs = [
        mk("pymatching", "reference", "matching", None, {"from_detector_error_model": True},
           lambda: pymatching.Matching.from_detector_error_model(dem), dec, kind="obs", is_ref=True),
        mk("pymatching correlated", "reference", "correlated matching", None, {"enable_correlations": True},
           lambda: pymatching.Matching.from_detector_error_model(dem, enable_correlations=True),
           lambda d, s: d.decode(s, enable_correlations=True), kind="obs", is_ref=True),
    ]
    for meth, ref, extra in (("sparse_blossom", "pymatching", {}), ("union_find", "pymatching", {}),
                             ("bp_osd", "pymatching", {}), ("bp_lsd", "pymatching", {}),
                             ("relay_bp_lsd", "pymatching", {})):
        if not with_heavy and meth in ("bp_osd", "bp_lsd", "relay_bp_lsd"):
            continue
        specs.append(mk(f"DemDecoder {meth}", "dem", "matching" if meth in ("sparse_blossom", "union_find") else "approx. MAP",
                        ref, {"method": meth, **extra},
                        lambda meth=meth: qm.DemDecoder.from_dem_str(dem_text, meth),
                        lambda d, s: d.decode_to_observables(s), kind="obs", stats=lambda d: d.stats()))
    specs.append(mk("DemDecoder sparse_blossom correlated", "dem", "correlated matching", "pymatching correlated",
                    {"method": "sparse_blossom", "enable_correlations": True},
                    lambda: qm.DemDecoder.from_dem_str(dem_text, "sparse_blossom", enable_correlations=True),
                    lambda d, s: d.decode_to_observables(s), kind="obs"))
    specs.append(mk("DemBeliefMatchingDecoder", "dem", "belief matching", "pymatching", {"bp_iters": "default"},
                    lambda: qm.DemBeliefMatchingDecoder.from_dem_str(dem_text),
                    lambda d, s: d.decode_observables(s), kind="obs", stats=lambda d: d.stats()))
    specs.append(mk("SoftOutputDecoder", "dem", "matching + complementary gap", "pymatching", {},
                    lambda: qm.SoftOutputDecoder.from_dem_str(dem_text),
                    lambda d, s: d.decode_with_gap(s)[0], kind="obs"))
    # Graph decoders on the flattened DEM (mechanism corrections, scored through Lobs).
    for nm_, ctor in (("UnionFindDecoder", lambda: qm.UnionFindDecoder(c2q, M, edge_weights=w)),
                      ("FastUnionFindDecoder", lambda: qm.FastUnionFindDecoder(c2q, M, edge_weights=w)),
                      ("SparseBlossomDecoder", lambda: qm.SparseBlossomDecoder(c2q, M, w)),
                      ("BlossomDecoder", lambda: qm.BlossomDecoder(c2q, M, w)),
                      ("BatchDecoder", lambda: qm.BatchDecoder(c2q, M, w)),
                      ("CPUBatchDecoder", lambda: qm.CPUBatchDecoder(c2q, M, w)),
                      ("HybridCascadeDecoder", lambda: qm.HybridCascadeDecoder(c2q, M, w))):
        specs.append(mk(f"{nm_} flattened DEM", "matching", "matching / union-find", "pymatching",
                        {"edge_weights": "ln((1-p)/p) per mechanism"}, ctor, dec,
                        stats=(lambda d: d.stats()) if nm_ == "HybridCascadeDecoder" else None))
    if with_heavy:
        specs.append(mk("RelayBpDecoder flattened DEM", "bp", "approx. MAP", "pymatching", {"priors": "per mechanism"},
                        lambda: qm.RelayBpDecoder(c2q, M, priors=list(map(float, pri))), dec, stats=lambda d: d.stats()))
        specs.append(mk("ErasureBpOsd flattened DEM", "erasure", "approx. MAP", "pymatching", {"priors": "per mechanism"},
                        lambda: qm.ErasureBpOsd(c2q, M, list(map(float, pri))), lambda d, s: d.decode(list(map(int, s)))))
        specs.append(mk("AmbiguityClusterDecoder flattened DEM", "search", "heuristic", "pymatching", {"error_rate": "mean prior"},
                        lambda: qm.AmbiguityClusterDecoder(c2q, M, pmean), dec))
    if pasqal:
        params = qm.NeutralAtomParams()
        for eng in ("bp_osd", "beam"):
            specs.append(mk(f"PasqalDecoder engine={eng} flattened DEM", "pasqal", "approx. MAP", "pymatching",
                            {"priors": "per mechanism", "beam_width": 16, "engine": eng, "erasure_columns": "none"},
                            (lambda eng=eng: qm.PasqalDecoder(c2q, M, list(map(float, pri)), [], params, 16, engine=eng)),
                            lambda d, s: d.decode_with_loss_bits(list(map(int, s)), [])))
    if with_ldpc:
        from ldpc import BpOsdDecoder

        specs.append(mk("ldpc bp_osd0 flattened DEM", "ldpc reference", "BP+OSD-0", None,
                        {"bp_method": "product_sum", "max_iter": 80, "osd_method": "osd0", "error_channel": "per mechanism"},
                        lambda: BpOsdDecoder(H, error_channel=list(map(float, pri)), bp_method="product_sum",
                                             max_iter=80, osd_method="osd0", osd_order=0), dec, is_ref=True))
        for s_ in specs:
            if s_["name"] in ("RelayBpDecoder flattened DEM", "ErasureBpOsd flattened DEM", "DemDecoder bp_osd",
                              "DemDecoder bp_lsd", "DemDecoder relay_bp_lsd"):
                s_["ref"] = "ldpc bp_osd0 flattened DEM"
    return specs


def surface_jobs(args):
    import stim

    out = []
    for d in (3, 5, 7):
        for p in (0.003, 0.005):
            seed = [args.seed, 4, d, int(p * 1e6)]
            circ = stim.Circuit.generated("surface_code:rotated_memory_z", distance=d, rounds=d,
                                          after_clifford_depolarization=p, after_reset_flip_probability=p,
                                          before_measure_flip_probability=p, before_round_data_depolarization=p)
            dem = circ.detector_error_model(decompose_errors=True)
            H, Lo, pri = flatten_dem(dem)
            meta = {"code": f"rotated surface d={d}", "p": p, "rounds": d, "seed": seed, "n_detectors": int(H.shape[0]),
                    "n_mechanisms_flat": int(H.shape[1]), "noise": "Stim uniform circuit noise p (SI1000-free, standard)"}
            holder = {}

            def make_point(circ=circ, seed=seed, H=H, Lo=Lo, holder=holder):
                s = circ.compile_detector_sampler(seed=int(np.random.default_rng(seed).integers(2 ** 31)))
                S, O = s.sample(args.shots, separate_observables=True)
                pt = DemPoint(S.astype(np.uint8), O.astype(np.uint8), H, Lo)
                holder["pt"] = pt
                return pt
            specs = dem_specs(str(dem), holder, H, Lo, pri, with_heavy=(d <= 5))
            out.append(("surface", f"surface d={d} p={p}", meta, make_point, specs, args.shots, args.budget_s))
    return out


NA_SCALED = ("rydberg_cz_infidelity", "raman_infidelity", "spam_error",
             "atom_loss_per_cycle", "rydberg_decay_prob", "move_infidelity")


def neutral_jobs(args):
    import stim
    import qector_mega as qm

    out = []
    for scale in args.na_scale:
        params = qm.NeutralAtomParams()
        base = {}
        for f in NA_SCALED:
            v = float(getattr(params, f))
            base[f] = v
            params.set_param(f, v * scale)
        nm = qm.NeutralAtomNoiseModel(params)
        for d in (3, 5, 7, 9):
            seed = [args.seed, 5, d, int(scale * 1000)]
            circ = stim.Circuit(nm.repetition_memory_circuit(d, d))
            dem = circ.detector_error_model(decompose_errors=True, approximate_disjoint_errors=True)
            H, Lo, pri = flatten_dem(dem)
            meta = {"code": f"neutral-atom repetition d={d}", "rounds": d, "noise_scale": scale, "seed": seed,
                    "scaled_params": {f: base[f] * scale for f in NA_SCALED}, "erasure_per_cycle": float(params.erasure_per_cycle),
                    "n_detectors": int(H.shape[0]),
                    "noise": "NeutralAtomNoiseModel.repetition_memory_circuit (heralded erasure, loss, Raman, CZ, readout)"}
            holder = {}

            def make_point(circ=circ, seed=seed, H=H, Lo=Lo, holder=holder):
                s = circ.compile_detector_sampler(seed=int(np.random.default_rng(seed).integers(2 ** 31)))
                S, O = s.sample(args.shots, separate_observables=True)
                pt = DemPoint(S.astype(np.uint8), O.astype(np.uint8), H, Lo)
                holder["pt"] = pt
                return pt
            specs = dem_specs(str(dem), holder, H, Lo, pri, with_heavy=True)
            out.append(("neutral", f"neutral d={d} x{scale}", meta, make_point, specs, args.shots, args.budget_s))
    return out


# ---------------------------------------------------------------------------------------------
# Part: windowed / streaming decoding against the full space-time graph
# ---------------------------------------------------------------------------------------------


def windowed_jobs(args):
    import pymatching
    import qector_mega as qm

    out = []
    for Lsz in (5, 7):
        hx, hz = toric(Lsz)
        n, m = hz.shape[1], hz.shape[0]
        Lz = LL.z_logicals(hx, hz)
        c2q = c2q_of(hz)
        for p in (0.01, 0.02):
            for T in (3 * Lsz, 5 * Lsz):
                seed = [args.seed, 6, Lsz, int(p * 1e6), T]
                meta = {"code": f"toric L={Lsz}", "p": p, "p_meas": p, "rounds": T, "seed": seed,
                        "noise": "phenomenological: data flips p per round, measurement flips p, perfect final round"}
                holder = {}

                def make_point(seed=seed, n=n, m=m, T=T, p=p, hz=hz, Lz=Lz, holder=holder):
                    rng = np.random.default_rng(seed)
                    shots = args.shots
                    data = (rng.random((shots, T, n)) < p).astype(np.uint8)
                    E = np.bitwise_xor.accumulate(data, axis=1)
                    raw = (E.astype(np.int64) @ hz.T.astype(np.int64) % 2).astype(np.uint8)
                    meas = (rng.random((shots, T, m)) < p).astype(np.uint8)
                    meas[:, -1, :] = 0
                    raw ^= meas
                    det = raw.copy()
                    det[:, 1:, :] ^= raw[:, :-1, :]
                    pt = WindowedPoint(hz, Lz, raw, det, E[:, -1, :])
                    holder["pt"] = pt
                    return pt

                w = float(np.log((1 - p) / p))

                def pm_build(hz=hz, w=w, T=T, holder=holder):
                    mt = pymatching.Matching(hz, weights=w, repetitions=T, timelike_weights=w)
                    return (lambda i: ("corr", mt.decode(holder["pt"].det[i].T))), [mt], None

                specs = [{"name": "pymatching full space-time graph", "family": "reference", "target": "matching (full graph)",
                          "ref": None, "given": {"repetitions": T, "weights": w, "timelike_weights": w},
                          "build": pm_build, "is_ref": True}]
                for W in (Lsz, 2 * Lsz):
                    def st_build(W=W, c2q=c2q, n=n, p=p, T=T, holder=holder):
                        sd = qm.StreamingDecoder(c2q, n, window=W, p_data=p, p_meas=p)

                        def fn(i):
                            sd.reset()
                            tot = np.zeros(n, np.uint8)
                            for t in range(T):
                                tot ^= np.asarray(sd.push_round(holder["pt"].raw[i][t]), np.uint8)
                            tot ^= np.asarray(sd.finish(), np.uint8)
                            return ("corr", tot)
                        return fn, [sd], (lambda: sd.stats)

                    def sw_build(W=W, c2q=c2q, n=n, m=m, p=p, T=T, holder=holder):
                        mk = lambda: qm.SlidingWindowDecoder(c2q, n, window_size=W, check_types=[True] * m,  # noqa: E731
                                                             p_data=[p] * n, p_meas=[p] * m)
                        probe = mk()

                        def fn(i):
                            sw = mk()
                            tot = np.zeros(n, np.uint8)
                            for t in range(T):
                                tot ^= np.asarray(sw.update(holder["pt"].raw[i][t]), np.uint8)
                            tot ^= np.asarray(sw.decode(), np.uint8)
                            return ("corr", tot)
                        return fn, [probe], None

                    specs.append({"name": f"StreamingDecoder window={W}", "family": "windowed", "target": "matching (windowed)",
                                  "ref": "pymatching full space-time graph", "given": {"window": W, "p_data": p, "p_meas": p},
                                  "build": st_build})
                    specs.append({"name": f"SlidingWindowDecoder window={W}", "family": "windowed", "target": "matching (windowed)",
                                  "ref": "pymatching full space-time graph",
                                  "given": {"window_size": W, "p_data": p, "p_meas": p, "check_types": "all True"},
                                  "build": sw_build})
                out.append(("windowed", f"toric L={Lsz} p={p} T={T}", meta, make_point, specs, args.shots, args.budget_s))
    return out


# ---------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def markdown(rows, meta):
    out = ["# qector_mega decoder matrix", "",
           f"Versions: {json.dumps(meta['versions'])}. Seed {meta['seed']}, shots per point {meta['shots']}, "
           f"time budget per decoder and point {meta['budget_s']} s (a row stopped by it says so).", "",
           "`unfaithful` counts returned corrections with H c != s (must be 0). `refused` counts typed errors "
           "(scored as failures). Paired columns compare with the row's reference on the common shots: "
           "only self / only reference failures, McNemar z, exact two-sided binomial p.", ""]
    parts = []
    for r in rows:
        if r["part"] not in parts:
            parts.append(r["part"])
    for part in parts:
        out += [f"## {part}", "",
                "| Point | Decoder | Target | Shots | Fail | Refused | Unfaithful | LER [95% CI] | vs ref: only self / only ref, z, p | p50 us | Stage stats / note |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rows:
            if r["part"] != part:
                continue
            if "point_error" in r:
                out.append(f"| {r['point']} | point error | | | | | | | | | {r['point_error'][-120:]} |")
                continue
            vr = r.get("vs_reference")
            pv = f"{vr['only_self']} / {vr['only_ref']} vs {vr['reference']}, z={vr['mcnemar_z']}, p={vr['mcnemar_exact_p']:.3g}" if vr else "-"
            v2 = r.get("vs_reference_2")
            if v2:
                pv += f"; {v2['only_self']} / {v2['only_ref']} vs {v2['reference']}, z={v2['mcnemar_z']}, p={v2['mcnemar_exact_p']:.3g}"
            if vr and vr.get("non_tie"):
                nt = vr["non_tie"]
                pv += f"; non-tie shots {nt['only_self']} / {nt['only_ref']}"
            vb = r.get("vs_blind")
            if vb:
                pv += f"; vs blind {vb['only_self']} / {vb['only_ref']}, z={vb['mcnemar_z']}"
            note = ""
            if r.get("build_error"):
                note = "not built: " + r["build_error"]
            elif r.get("score_error"):
                note = "not scored: " + r["score_error"]
            elif r.get("first_error"):
                note = "first refusal: " + r["first_error"]
            if r.get("stage_stats"):
                note = (note + " " if note else "") + json.dumps(r["stage_stats"])[:160]
            if r.get("budget_stop"):
                note = (note + " " if note else "") + "(time budget)"
            ler = r.get("ler")
            ci = r.get("ci95") or [None, None]
            lerc = "-" if ler is None else f"{ler:.2e} [{ci[0]:.1e}, {ci[1]:.1e}]"
            out.append(f"| {r['point']} | {r['decoder']} | {r.get('target', '')} | {r.get('shots', 0)} | {r.get('failures', 0)} | "
                       f"{r.get('refused', 0)} | {r.get('unfaithful', 0)} | {lerc} | {pv} | {fmt(r.get('p50_us'))} | {note.replace('|', '/')} |")
        out.append("")
    return "\n".join(out)


def versions():
    from importlib.metadata import version

    v = {}
    for pkg in ("qector_mega", "stim", "pymatching", "ldpc", "numpy"):
        try:
            v[pkg] = version(pkg)
        except Exception:
            v[pkg] = None
    try:
        import qector_mega as qm
        v["qector_build"] = qm.build_info().get("git_commit")
    except Exception:
        pass
    return v


PARTS = {"ionq": ionq_jobs, "erasure": erasure_jobs, "small": small_jobs, "surface": surface_jobs,
         "neutral": neutral_jobs, "windowed": windowed_jobs}


_JOBS: list = []


def _worker_idx(k):
    return _worker(_JOBS[k])


def _worker(job):
    try:
        return run_point(job)
    except Exception:
        return [{"part": job[0], "point": job[1], "point_error": traceback.format_exc()[-800:]}]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("outdir")
    ap.add_argument("--parts", default=",".join(PARTS))
    ap.add_argument("--shots", type=int, default=10000)
    ap.add_argument("--budget-s", type=float, default=120.0)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--na-scale", default="4,8")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default=None,
                    help="regex: run only the decoders whose name matches (references always run, for pairing)")
    args = ap.parse_args()
    args.na_scale = [float(x) for x in args.na_scale.split(",")]
    if args.quick:
        args.shots, args.budget_s = min(args.shots, 300), min(args.budget_s, 10.0)
    try:
        import qector_mega  # noqa: F401
        import ldpc  # noqa: F401
        import pymatching  # noqa: F401
        import scipy  # noqa: F401
        import stim  # noqa: F401
    except ImportError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    os.makedirs(args.outdir, exist_ok=True)
    jobs = []
    for part in [x.strip() for x in args.parts.split(",") if x.strip()]:
        jobs += PARTS[part](args)
    if args.only:
        import re

        pat = re.compile(args.only)
        jobs = [(j[0], j[1], j[2], j[3], [s for s in j[4] if s.get("is_ref") or pat.search(s["name"])], j[5], j[6])
                for j in jobs]
        jobs = [j for j in jobs if any(not s.get("is_ref") for s in j[4])]
    meta = {"versions": versions(), "seed": args.seed, "shots": args.shots, "budget_s": args.budget_s,
            "parts": args.parts, "argv": sys.argv[1:]}
    rows = []
    stream = open(os.path.join(args.outdir, "decoder_matrix.jsonl"), "a", encoding="utf-8")
    t0 = time.time()
    if args.jobs > 1:
        import multiprocessing as mp

        _JOBS[:] = jobs  # inherited by the forked workers (the specs hold closures, not picklable)
        with mp.get_context("fork").Pool(args.jobs) as pool:
            for res in pool.imap_unordered(_worker_idx, range(len(jobs))):
                for r in res:
                    rows.append(r)
                    stream.write(json.dumps(r) + "\n")
                stream.flush()
                print(f"[{time.time() - t0:7.0f} s] {res[0]['part']} {res[0]['point']}: {len(res)} rows", flush=True)
    else:
        for job in jobs:
            res = _worker(job)
            for r in res:
                rows.append(r)
                stream.write(json.dumps(r) + "\n")
            stream.flush()
            print(f"[{time.time() - t0:7.0f} s] {res[0]['part']} {res[0]['point']}: {len(res)} rows", flush=True)
    stream.close()
    order = {p: i for i, p in enumerate(PARTS)}
    rows.sort(key=lambda r: (order.get(r["part"], 99), r["point"]))
    with open(os.path.join(args.outdir, "decoder_matrix.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=1)
    with open(os.path.join(args.outdir, "decoder_matrix.md"), "w", encoding="utf-8") as f:
        f.write(markdown(rows, meta) + "\n")
    bad = [r for r in rows if r.get("unfaithful")]
    errs = [r for r in rows if "point_error" in r]
    print(f"wrote {len(rows)} rows in {time.time() - t0:.0f} s; unfaithful rows: {len(bad)}; point errors: {len(errs)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
