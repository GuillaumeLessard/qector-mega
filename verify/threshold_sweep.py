#!/usr/bin/env python3
"""Threshold sweep with sinter: qector_mega's sinter decoders against PyMatching.

Collects logical error rates of Stim rotated surface-code memory circuits (Z basis, d rounds,
uniform circuit noise p) over a grid of distances and noise strengths, for the qector sinter
decoders and PyMatching (plain and, where the installed PyMatching supports it, correlated).
Writes sinter's resumable CSV and, when matplotlib is installed, a plot per decoder family::

    python3 scripts/threshold_sweep.py OUTDIR [--quick] [--workers N]
        [--decoders qector_sparse,pymatching,...] [--distances 3,5,7] [--ps 0.003,0.005,...]

Outputs ``OUTDIR/stats.csv`` (sinter format: one line per task and decoder, with shots, errors,
discards and seconds; re-running resumes from it), ``OUTDIR/threshold.png`` and
``OUTDIR/threshold.md`` (the table, with 95% Wilson intervals). Uncertainty bands in the plot are
sinter's likelihood-ratio bands (``highlight_max_likelihood_factor=1000``), the convention the
PyMatching and LSD papers use.

Exit status: 0 when the collection completes, 2 on a missing dependency or bad arguments.
"""

from __future__ import annotations

import argparse
import math
import os
import sys


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    phat = k / n
    den = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / den
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("outdir")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--decoders", default="qector_sparse,qector-sparse-blossom-correlated,pymatching")
    ap.add_argument("--distances", default="3,5,7")
    ap.add_argument("--ps", default="0.003,0.005,0.007,0.009,0.011")
    args = ap.parse_args()
    try:
        import sinter
        import stim
        from qector_mega.sinter_plugin import qector_decoders
    except ImportError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    os.makedirs(args.outdir, exist_ok=True)
    distances = [int(x) for x in args.distances.split(",")]
    ps = [float(x) for x in args.ps.split(",")]
    decoders = [x.strip() for x in args.decoders.split(",") if x.strip()]
    tasks = []
    for d in distances:
        for p in ps:
            c = stim.Circuit.generated(
                "surface_code:rotated_memory_z", distance=d, rounds=d,
                after_clifford_depolarization=p, before_round_data_depolarization=p,
                before_measure_flip_probability=p, after_reset_flip_probability=p)
            tasks.append(sinter.Task(circuit=c, json_metadata={"d": d, "p": p, "r": d}))
    custom = qector_decoders()
    max_shots = 20_000 if args.quick else 200_000
    max_errors = 100 if args.quick else 1000
    csv_path = os.path.join(args.outdir, "stats.csv")
    stats = sinter.collect(
        num_workers=args.workers, tasks=tasks, decoders=decoders, custom_decoders=custom,
        max_shots=max_shots, max_errors=max_errors, save_resume_filepath=csv_path,
        print_progress=False)
    rows = sorted(stats, key=lambda s: (s.decoder, s.json_metadata["d"], s.json_metadata["p"]))
    lines = ["# Threshold sweep (sinter)", "",
             f"Rotated surface-code memory, Z basis, d rounds, uniform circuit noise p; up to "
             f"{max_shots} shots or {max_errors} errors per point. LER per shot (all d rounds), 95% Wilson interval.",
             "", "| Decoder | d | p | Shots | Errors | LER | 95% CI | s/shot |", "|---|---|---|---|---|---|---|---|"]
    for s in rows:
        lo, hi = wilson(s.errors, s.shots)
        lines.append(f"| {s.decoder} | {s.json_metadata['d']} | {s.json_metadata['p']} | {s.shots} | {s.errors} | "
                     f"{s.errors / max(1, s.shots):.3e} | [{lo:.2e}, {hi:.2e}] | {s.seconds / max(1, s.shots):.2e} |")
    with open(os.path.join(args.outdir, "threshold.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(decoders), figsize=(5 * len(decoders), 4), sharey=True)
        if len(decoders) == 1:
            axes = [axes]
        for ax, dec in zip(axes, decoders):
            sinter.plot_error_rate(
                ax=ax, stats=[s for s in stats if s.decoder == dec],
                x_func=lambda s: s.json_metadata["p"],
                group_func=lambda s: f"d={s.json_metadata['d']}",
                highlight_max_likelihood_factor=1000)
            ax.set_title(dec)
            ax.set_xlabel("physical error rate p")
            ax.loglog()
            ax.grid(which="both", alpha=0.3)
            ax.legend()
        axes[0].set_ylabel("logical error rate per shot")
        fig.tight_layout()
        fig.savefig(os.path.join(args.outdir, "threshold.png"), dpi=120)
    except ImportError:
        print("NOTE: matplotlib not installed; no plot written")
    print(f"wrote {csv_path}, threshold.md" + (", threshold.png" if os.path.exists(os.path.join(args.outdir, "threshold.png")) else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
