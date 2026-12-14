#!/usr/bin/env python3
"""Reproducible decoder benchmark: qector_mega against PyMatching and ldpc on identical Stim shots.

One file, CPU only, no licence needed for the default decoders::

    pip install qector_mega-5.0.0-<tag>.whl stim==1.16.0 pymatching==2.4.0 ldpc numpy scipy
    python benchmark.py --quick            # under a minute: d = 3..11, p = 0.001 and 0.005
    python benchmark.py --out results      # d = 3..21, p = 0.001 and 0.005

Circuits: Stim ``surface_code:rotated_memory_x`` (``--basis z`` for memory_z), d rounds, uniform
circuit-level noise p (after_clifford_depolarization, before_round_data_depolarization,
before_measure_flip_probability, after_reset_flip_probability). For every (d, p) the detection
events are sampled ONCE with a fixed seed and every decoder decodes the same shots, so failure
counts are paired: the comparison column gives the shots only this decoder failed, the shots only
the reference failed, and McNemar's z on that pair (|z| < 2: indistinguishable on these shots).

Decoders (each family against its usual reference):
- matching family, decomposed DEM: qector sparse blossom, qector union-find, qector correlated
  matching (Fowler two-pass) against PyMatching 2.4.0, uncorrelated and ``enable_correlations``;
- BP-OSD family, undecomposed DEM, same matrix and priors, 80 product-sum iterations: qector
  BP-OSD-0 and BP-OSD-CS4 against ldpc ``BpOsdDecoder`` (osd0, osd_cs order 4); up to --bp-max-d.

Timing, all on one CPU core unless a column says otherwise:
- per-shot latency: each shot decoded by its own Python call, timed with perf_counter_ns
  (p50 / p95 / p99 / max in microseconds). Python call overhead is included for every decoder
  alike; the timer floor (an empty timed region) is printed so it can be subtracted;
- batch throughput: shots per second through each library's batch call (qector and PyMatching
  on Stim's bit-packed shots; ldpc has no batch call, so its column is the single-shot loop).
  qector also reports its multi-threaded batch on every core of the host (``--threads``).
  ldpc's single-shot time is its ``decode`` call; mapping its error vector to observables is not timed
  (qector's ``decode_to_observables`` and PyMatching's ``decode`` include that step).
Hardware real-time budgets are per-shot numbers measured in native code; this script measures
from Python, which adds the same constant to every decoder.

Outputs ``OUT/benchmark.json`` (every row, versions, host facts) and ``OUT/benchmark.md``.
Exit status: 0 on success, 2 on a missing dependency or bad arguments.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from collections import Counter

PINNED = {"stim": "1.16.0", "pymatching": "2.4.0"}
BP_ITERS = 80


def wilson(k: int, n: int, z: float = 1.96) -> tuple:
    if n == 0:
        return (0.0, 1.0)
    phat = k / n
    den = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / den
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar(only_self: int, only_ref: int) -> float:
    n = only_self + only_ref
    return 0.0 if n == 0 else (only_self - only_ref) / math.sqrt(n)


def host_facts() -> dict:
    cpu = platform.processor() or ""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "platform": platform.platform(),
            "python": platform.python_version()}


def dem_matrices(dem):
    """(H, L, priors) of an undecomposed Stim DEM: one column per distinct (detectors, observables)
    effect, parallel mechanisms merged with p = p1 (1 - p2) + p2 (1 - p1)."""
    import numpy as np
    from scipy.sparse import csc_matrix

    cols: dict = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        dets, obs = Counter(), Counter()
        for t in inst.targets_copy():
            if t.is_relative_detector_id():
                dets[t.val] += 1
            elif t.is_logical_observable_id():
                obs[t.val] += 1
        key = (tuple(sorted(k for k, v in dets.items() if v % 2)),
               tuple(sorted(k for k, v in obs.items() if v % 2)))
        if not key[0] and not key[1]:
            continue
        q = cols.get(key, 0.0)
        cols[key] = q * (1 - p) + p * (1 - q)
    keys = list(cols)
    hr, hc, lr, lc = [], [], [], []
    for j, (dets, obs) in enumerate(keys):
        hr += dets
        hc += [j] * len(dets)
        lr += obs
        lc += [j] * len(obs)
    h = csc_matrix((np.ones(len(hr), dtype=np.uint8), (hr, hc)), shape=(dem.num_detectors, len(keys)))
    lmat = csc_matrix((np.ones(len(lr), dtype=np.uint8), (lr, lc)), shape=(dem.num_observables, len(keys)))
    return h, lmat, [cols[k] for k in keys]


class Decoder:
    """One decoder behind a common interface: ``one(row) -> observables`` (the timed single-shot
    call), ``batch(packed, n) -> (n, num_obs) uint8 predictions`` (the timed batch call)."""

    def __init__(self, name, family, ref, one, batch, post=None, multi=None):
        self.name, self.family, self.ref = name, family, ref
        self.one, self.batch, self.post, self.multi = one, batch, post, multi


def build_decoders(qm, pymatching, ldpc_mod, dem_dec, dem_raw, n_obs, threads, with_bp, with_uf=True):
    import numpy as np

    out, notes = [], []
    text_dec = str(dem_dec)
    n_dets = dem_dec.num_detectors

    def unpack(packed, shots):
        return np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=1, bitorder="little")[:shots, :n_obs]

    def qector(name, family, ref, text, **kw):
        t0 = time.perf_counter()
        try:
            dd = qm.DemDecoder.from_dem_str(text, **kw)
        except Exception as exc:  # a typed refusal (licence, model, size) is reported, never hidden
            notes.append(f"{name}: refused ({type(exc).__name__}: {exc})")
            return
        setup = time.perf_counter() - t0

        def batch(packed, shots, dd=dd):
            return unpack(dd.decode_batch_packed_to_observables_packed(packed, n_dets), shots)

        def multi(packed, shots, dd=dd):
            # The pool is already built (one thread) by now, so set_batch_threads would be refused:
            # resize it for this call and back to one thread afterwards.
            qm.resize_batch_pool(threads)
            if qm.pool_status()[1] != threads:
                raise RuntimeError(f"batch pool resize to {threads} threads did not take: {qm.pool_status()}")
            try:
                return batch(packed, shots)
            finally:
                qm.resize_batch_pool(1)

        out.append(Decoder(name, family, ref, dd.decode_to_observables, batch, multi=multi))
        out[-1].setup_s = setup

    qector("qector sparse_blossom", "matching", "pymatching", text_dec, method="sparse_blossom")
    if with_uf:
        qector("qector union_find", "matching", "pymatching", text_dec, method="union_find")
    else:
        notes.append("qector union_find: skipped above --uf-max-d (its DEM cost grows much faster than d^3)")
    qector("qector correlated", "matching", "pymatching correlated", text_dec,
           method="sparse_blossom", enable_correlations=True)

    t0 = time.perf_counter()
    try:
        m = pymatching.Matching.from_detector_error_model(dem_dec)
        out.append(Decoder(
            "pymatching", "matching", None, m.decode,
            lambda packed, shots, m=m: unpack(
                m.decode_batch(packed, bit_packed_shots=True, bit_packed_predictions=True), shots)))
        out[-1].setup_s = time.perf_counter() - t0
    except Exception as exc:
        notes.append(f"pymatching: failed to build ({type(exc).__name__}: {exc})")
    t0 = time.perf_counter()
    try:
        mc = pymatching.Matching.from_detector_error_model(dem_dec, enable_correlations=True)
        out.append(Decoder(
            "pymatching correlated", "matching", None,
            lambda row, mc=mc: mc.decode(row, enable_correlations=True),
            lambda packed, shots, mc=mc: unpack(mc.decode_batch(
                packed, bit_packed_shots=True, bit_packed_predictions=True, enable_correlations=True), shots)))
        out[-1].setup_s = time.perf_counter() - t0
    except Exception as exc:
        notes.append(f"pymatching correlated: failed to build ({type(exc).__name__}: {exc})")

    if not with_bp:
        return out, notes
    text_raw = str(dem_raw)
    qector("qector bp_osd0", "bp", "ldpc bp_osd0", text_raw, method="bp_osd", osd_order=0, osd_method="osd_cs")
    qector("qector bp_osd_cs4", "bp", "ldpc bp_osd_cs4", text_raw, method="bp_osd", osd_order=4, osd_method="osd_cs")
    if ldpc_mod is None:
        notes.append("ldpc: not installed, BP-OSD reference rows skipped")
        return out, notes
    h, lmat, priors = dem_matrices(dem_raw)
    for name, method, order in (("ldpc bp_osd0", "osd0", 0), ("ldpc bp_osd_cs4", "osd_cs", 4)):
        t0 = time.perf_counter()
        dec = ldpc_mod.BpOsdDecoder(h, error_channel=priors, max_iter=BP_ITERS, bp_method="product_sum",
                                    osd_method=method, osd_order=order)
        setup = time.perf_counter() - t0

        def post(err, lmat=lmat):
            return (lmat @ np.asarray(err, dtype=np.uint8)) % 2

        rec: dict = {}

        def batch(packed, shots, dec=dec, post=post, rec=rec):
            # No batch call in ldpc: this IS the single-shot loop, so each call is timed here and
            # run_point reuses these latencies instead of decoding every shot a second time.
            rows = np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=1, bitorder="little")[:shots, :n_dets]
            clock, lat, errs = time.perf_counter_ns, np.empty(shots, dtype=np.int64), []
            for i, r in enumerate(rows):
                t0 = clock()
                e = dec.decode(r)
                lat[i] = clock() - t0
                errs.append(e)
            rec["latencies"] = lat
            return np.array([post(e) for e in errs], dtype=np.uint8).reshape(shots, n_obs)

        out.append(Decoder(name, "bp", None, dec.decode, batch, post=post))
        out[-1].latency_record = rec
        out[-1].setup_s = setup
    return out, notes


def time_batch(fn, packed, shots):
    t0 = time.perf_counter()
    pred = fn(packed, shots)
    return pred, time.perf_counter() - t0


def run_point(args, qm, pymatching, ldpc_mod, stim, d, p, out_rows):
    import numpy as np

    t_dem = time.perf_counter()
    c = stim.Circuit.generated(
        f"surface_code:rotated_memory_{args.basis}", distance=d, rounds=d,
        after_clifford_depolarization=p, before_round_data_depolarization=p,
        before_measure_flip_probability=p, after_reset_flip_probability=p)
    dem_dec = c.detector_error_model(decompose_errors=True)
    with_bp = d <= args.bp_max_d
    dem_raw = c.detector_error_model(decompose_errors=False) if with_bp else None
    dem_s = time.perf_counter() - t_dem
    n_dets, n_obs = dem_dec.num_detectors, dem_dec.num_observables
    shots, bp_shots = shots_for(args, d)
    print(f"  point d={d} p={p}: {n_dets} detectors, DEM {dem_s:.1f} s, {shots} shots"
          + (f" ({bp_shots} for BP-OSD)" if with_bp else ""), flush=True)
    sampler = c.compile_detector_sampler(seed=args.seed * 1000 + d * 10 + int(round(p * 1e4)))
    packed, obs_packed = sampler.sample(shots, separate_observables=True, bit_packed=True)
    obs = np.unpackbits(obs_packed, axis=1, bitorder="little")[:, :n_obs]
    decoders, notes = build_decoders(qm, pymatching, ldpc_mod, dem_dec, dem_raw, n_obs, args.threads, with_bp,
                                     with_uf=d <= args.uf_max_d)
    for note in notes:
        print(f"  NOTE d={d} p={p}: {note}", flush=True)

    fails, rows = {}, {}
    for dec in decoders:
        n = shots if dec.family == "matching" else min(shots, bp_shots)
        sub = packed[:n]
        warm = min(n, 64)
        dec.batch(sub[:warm], warm)                       # warm-up: allocations, caches
        pred, secs = time_batch(dec.batch, sub, n)
        multi = None
        if dec.multi is not None and not args.no_multi:
            _, msecs = time_batch(dec.multi, sub, n)
            multi = n / msecs if msecs > 0 else None
        f = (pred != obs[:n]).any(axis=1)
        fails[dec.name] = f
        nl = min(n, args.latency_shots)
        reused = getattr(dec, "latency_record", {}).get("latencies")
        if reused is not None and len(reused) >= nl:
            lat = reused[:nl]
        else:
            lat = np.empty(nl, dtype=np.int64)
            clock = time.perf_counter_ns
            for i in range(nl):
                row = np.unpackbits(sub[i], bitorder="little")[:n_dets]
                t0 = clock()
                dec.one(row)
                lat[i] = clock() - t0
        q50, q95, q99 = (float(x) / 1e3 for x in np.percentile(lat, [50, 95, 99]))
        k = int(f.sum())
        lo, hi = wilson(k, n)
        rows[dec.name] = {
            "decoder": dec.name, "family": dec.family, "reference": dec.ref, "d": d, "p": p,
            "rounds": d, "basis": args.basis, "num_detectors": n_dets, "shots": n, "failures": k,
            "ler": k / n, "ci95": [lo, hi],
            "latency_us": {"p50": q50, "p95": q95, "p99": q99, "max": float(lat.max()) / 1e3,
                           "shots": nl},
            "batch_shots_per_s_1thread": n / secs if secs > 0 else None,
            "batch_shots_per_s_all_threads": multi,
            "batch_kind": "single-shot loop" if dec.post is not None else "batch call",
            "setup_s": round(getattr(dec, "setup_s", float("nan")), 3), "dem_s": round(dem_s, 3),
        }
    for name, row in rows.items():
        ref = row["reference"]
        if ref and ref in fails:
            n = row["shots"]
            a, b = fails[name][:n], fails[ref][:n]
            only_self, only_ref = int((a & ~b).sum()), int((b & ~a).sum())
            row["vs_reference"] = {"reference": ref, "only_self": only_self, "only_reference": only_ref,
                                   "mcnemar_z": round(mcnemar(only_self, only_ref), 2)}
        out_rows.append(row)
        print(render(row), flush=True)
        # Streamed as produced, so a long run loses nothing when it is stopped.
        with open(os.path.join(args.out, "benchmark.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        with open(os.path.join(args.out, "benchmark_stream.md"), "a", encoding="utf-8") as f:
            f.write(render(row) + "\n")


def parse_distances(spec: str) -> list:
    """'3,5,7', '3-99' (odd steps of 2) or '3-99:4', and mixtures such as '3-21,31,51-99:8'."""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            rng, _, step = part.partition(":")
            lo, hi = (int(x) for x in rng.split("-"))
            out += list(range(lo, hi + 1, int(step) if step else 2))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def shots_for(args, d: int) -> tuple:
    """Shots for a point: the fixed counts, or with --scale-shots, scaled by (ref / d)^3 past --shots-ref-d
    (decode cost grows about as d^3 with d rounds), never below --min-shots. Every decoder of a point decodes
    the same shots."""
    if not args.scale_shots or d <= args.shots_ref_d:
        return args.shots, args.bp_shots
    f = (args.shots_ref_d / d) ** 3
    return (max(args.min_shots, int(round(args.shots * f))),
            max(min(args.min_shots, args.bp_shots), int(round(args.bp_shots * f))))


def render(r: dict) -> str:
    lat = r["latency_us"]
    vs = r.get("vs_reference")
    cmp_ = f"{vs['only_self']}/{vs['only_reference']} z={vs['mcnemar_z']}" if vs else "-"
    multi = r["batch_shots_per_s_all_threads"]
    return (f"| {r['d']} | {r['p']} | {r['decoder']} | {r['shots']} | {r['failures']} | "
            f"{r['ler']:.2e} [{r['ci95'][0]:.1e}, {r['ci95'][1]:.1e}] | {cmp_} | "
            f"{lat['p50']:.1f} | {lat['p95']:.1f} | {lat['p99']:.1f} | {lat['max']:.1f} | "
            f"{r['batch_shots_per_s_1thread']:,.0f} | " + (f"{multi:,.0f}" if multi else "-") + " |")


HEADER = ("| d | p | Decoder | Shots | Failures | LER [95% CI] | vs reference: only self / only ref, McNemar z | "
          "p50 us | p95 us | p99 us | max us | batch shots/s, 1 thread | batch shots/s, all threads |\n"
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="benchmark_results")
    ap.add_argument("--quick", action="store_true", help="d=3..11, fewer shots (under a minute)")
    ap.add_argument("--distances", help="'3,5,7', '3-99' (odd) or '3-99:4', comma-joined (default 3-21; quick 3-11)")
    ap.add_argument("--ps", help="comma list of physical error rates (default 0.001,0.005)")
    ap.add_argument("--basis", choices=("x", "z"), default="x")
    ap.add_argument("--shots", type=int, help="shots per point (default 100000; quick 10000)")
    ap.add_argument("--bp-shots", type=int, help="shot cap for the BP-OSD rows (default 10000; quick 2000)")
    ap.add_argument("--bp-max-d", type=int, help="largest d with BP-OSD rows (default 7; quick 5)")
    ap.add_argument("--latency-shots", type=int, help="single-shot timing sample (default 10000; quick 3000)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1,
                    help="threads for qector's multi-threaded batch column (default: every core)")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--scale-shots", action="store_true",
                    help="scale shots by (shots-ref-d / d)^3 past --shots-ref-d, for sweeps to large d")
    ap.add_argument("--shots-ref-d", type=int, default=11)
    ap.add_argument("--min-shots", type=int, default=500)
    ap.add_argument("--uf-max-d", type=int, default=10**9, help="largest d with qector union_find rows")
    ap.add_argument("--no-multi", action="store_true",
                    help="skip the all-threads column (for runs that share the host between processes)")
    args = ap.parse_args()
    q = args.quick
    args.distances = parse_distances(args.distances or ("3-11" if q else "3-21"))
    args.ps = [float(x) for x in (args.ps or "0.001,0.005").split(",")]
    args.shots = args.shots or (10_000 if q else 100_000)
    args.bp_shots = args.bp_shots or (2_000 if q else 10_000)
    args.bp_max_d = args.bp_max_d if args.bp_max_d is not None else (5 if q else 7)
    args.latency_shots = args.latency_shots or (3_000 if q else 10_000)
    if min(args.distances) < 3 or args.shots < 1 or args.threads < 1:
        print("FAIL: distances must be >= 3, shots and threads >= 1", file=sys.stderr)
        return 2
    try:
        import numpy as np  # noqa: F401
        import scipy  # noqa: F401
        import stim
        import pymatching
        import qector_mega as qm
    except ImportError as exc:
        print(f"FAIL: {exc}. pip install stim==1.16.0 pymatching==2.4.0 ldpc numpy scipy "
              f"and a qector_mega wheel", file=sys.stderr)
        return 2
    try:
        import ldpc as ldpc_mod
    except ImportError:
        ldpc_mod = None
    versions = {"qector_mega": qm.__version__, "stim": stim.__version__, "pymatching": pymatching.__version__,
                "ldpc": getattr(ldpc_mod, "__version__", "installed") if ldpc_mod else None,
                "numpy": np.__version__}
    try:
        bi = qm.build_info()
        versions["qector_build"] = {k: bi.get(k) for k in ("git_commit", "profile", "features") if k in bi}
    except Exception:
        pass
    for mod, want in PINNED.items():
        if versions[mod] != want:
            print(f"NOTE: {mod} {versions[mod]} is not the pinned {want}; numbers may differ", flush=True)
    host = host_facts()
    print(f"host: {host['cpu']} ({host['logical_cpus']} logical CPUs), Python {host['python']}", flush=True)
    print("versions: " + ", ".join(f"{k} {v}" for k, v in versions.items() if k != "qector_build"), flush=True)
    clock = time.perf_counter_ns
    floor = np.empty(10_000, dtype=np.int64)
    for i in range(floor.size):
        t0 = clock()
        floor[i] = clock() - t0
    timer_floor = float(np.percentile(floor, 50)) / 1e3
    print(f"timer floor (empty timed region, p50): {timer_floor:.2f} us", flush=True)
    print(HEADER, flush=True)
    # One-thread pool for every "1 thread" column; the all-threads column resizes it per call.
    if not qm.set_batch_threads(1):
        qm.resize_batch_pool(1)
    state, pool_width = qm.pool_status()[:2]
    if state == "ready" and pool_width != 1:
        print(f"FAIL: batch pool is {pool_width} threads wide, expected 1", file=sys.stderr)
        return 2
    os.makedirs(args.out, exist_ok=True)
    for name in ("benchmark.jsonl", "benchmark_stream.md"):
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            f.write(HEADER + "\n" if name.endswith(".md") else "")
    rows: list = []
    t_start = time.time()
    for d in args.distances:
        for p in args.ps:
            run_point(args, qm, pymatching, ldpc_mod, stim, d, p, rows)
    os.makedirs(args.out, exist_ok=True)
    meta = {"versions": versions, "host": host, "timer_floor_us": timer_floor, "seed": args.seed,
            "basis": args.basis, "bp_iterations": BP_ITERS, "wall_seconds": round(time.time() - t_start, 1),
            "argv": sys.argv[1:]}
    with open(os.path.join(args.out, "benchmark.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "rows": rows}, f, indent=1)
    lines = ["# qector_mega decoder benchmark", "",
             f"Stim `surface_code:rotated_memory_{args.basis}`, d rounds, circuit noise p; identical shots for "
             f"every decoder in a (d, p) point. Host: {host['cpu']}, {host['logical_cpus']} logical CPUs, "
             f"Python {host['python']}. Versions: " + ", ".join(f"{k} {v}" for k, v in versions.items()
                                                              if k != "qector_build") + ".",
             f"Latency: one Python call per shot, timer floor {timer_floor:.2f} us (included in every row). "
             "Batch columns: one thread unless stated.", "", HEADER] + [render(r) for r in rows]
    with open(os.path.join(args.out, "benchmark.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {args.out}/benchmark.json and benchmark.md in {meta['wall_seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
