#!/usr/bin/env python3
"""Generate Coq certificates (docs/evidence/lattices/coq/QecCert.v, `cert_sound`) for the lattices of a dump.

usage: certify_lattices.py DUMP.jsonl OUTDIR [--only NAME_SUBSTRING] [--exh-max-dim 22]

Per CSS lattice and per sector (X: A = Hz, B = Hx; Z: A = Hx, B = Hz) it computes the certificate fields of
`QecCert.Sector`: the reduced rows of A as row combinations (T) with pivots, phi coefficients for every kernel basis
vector, a lower-bound mode (exhaustive kernel enumeration when the free dimension is small, else pairwise-disjoint
conjugate representatives from a max-flow on the B check graph for k = 1 graphlike sectors), and an upper-bound
witness with an anticommuting conjugate. Every claim is re-checked by Coq; nothing here is trusted.
"""
import argparse
import json
import os
import random
import sys
from collections import deque

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_lattices import Span, css_flip, kernel_basis, mask, popcount, min_weight_outside  # noqa: E402


def rref_with_t(rows):
    """Reduced row echelon form of `rows` (bit masks) with, per reduced row, the mask of original rows it combines
    and its pivot (lowest set bit). Pivot columns are cleared in every other reduced row."""
    red = []  # list of (row, tmask, pivot)
    for idx, r in enumerate(rows):
        t = 1 << idx
        for (pr, pt, pc) in red:
            if (r >> pc) & 1:
                r ^= pr
                t ^= pt
        if r:
            pc = (r & -r).bit_length() - 1
            new = []
            for (pr, pt, pc2) in red:
                if (pr >> pc) & 1:
                    pr ^= r
                    pt ^= t
                new.append((pr, pt, pc2))
            red = new + [(r, t, pc)]
    return red


def kbasis(n, red):
    piv = {pc: pr for (pr, _, pc) in red}
    out = []
    for f in range(n):
        if f in piv:
            continue
        v = 1 << f
        for pc, pr in piv.items():
            if (pr >> f) & 1:
                v |= 1 << pc
        out.append(v)
    return out


def solve_in_span(rows, target):
    """Coefficient mask c with XOR of rows[i] (c bit i) == target, or None."""
    red = rref_with_t(rows)
    v, t = target, 0
    for (pr, pt, pc) in red:
        if (v >> pc) & 1:
            v ^= pr
            t ^= pt
    return t if v == 0 else None


def logical_bases(hx, hz, n):
    """X logicals (ker Hz mod row Hx) and Z logicals (ker Hx mod row Hz) with Z_i . X_j = delta_ij."""
    def basis(a, b):
        q = Span(b)
        return [v for v in kernel_basis(a, n) if q.add(v)]
    xs, zs = basis(hz, hx), basis(hx, hz)
    k = len(xs)
    assert len(zs) == k
    # Make the pairing the identity: Gaussian elimination on M = [z_i . x_j], applied to the zs.
    zs = list(zs)
    for j in range(k):
        p = next(i for i in range(j, k) if popcount(zs[i] & xs[j]) & 1)
        zs[j], zs[p] = zs[p], zs[j]
        for i in range(k):
            if i != j and popcount(zs[i] & xs[j]) & 1:
                zs[i] ^= zs[j]
    for i in range(k):
        for j in range(k):
            assert (popcount(zs[i] & xs[j]) & 1) == (i == j)
    return xs, zs


def graph_of(rows, n):
    """qubit -> list of checks (B graph); None unless every qubit is in at most two checks."""
    q2c = [[] for _ in range(n)]
    for c, r in enumerate(rows):
        m = r
        while m:
            q = (m & -m).bit_length() - 1
            q2c[q].append(c)
            m &= m - 1
    return q2c if all(len(x) <= 2 for x in q2c) else None


def disjoint_family(b_rows, a_rows, n, cz, lx):
    """k = 1: pairwise-disjoint representatives r of the class of cz (r in ker B, r . lx odd, r + cz in row A), by a
    max-flow of edge-disjoint boundary-to-boundary paths on the B check graph (boundary sides from cover parity).
    Returns the family (list of masks) or []."""
    q2c = graph_of(b_rows, n)
    if q2c is None:
        return []
    m = len(b_rows)
    B = m  # boundary node
    adj = [[] for _ in range(m + 1)]
    for q, cs in enumerate(q2c):
        if len(cs) == 2:
            adj[cs[0]].append((cs[1], q))
            adj[cs[1]].append((cs[0], q))
        elif len(cs) == 1:
            adj[cs[0]].append((B, q))
            adj[B].append((cs[0], q))
    # cover parity of check nodes, avoiding the boundary node
    par = [-1] * m
    for s in range(m):
        if par[s] != -1:
            continue
        par[s] = 0
        dq = deque([s])
        while dq:
            u = dq.popleft()
            for v, q in adj[u]:
                if v == B:
                    continue
                pv = par[u] ^ ((lx >> q) & 1)
                if par[v] == -1:
                    par[v] = pv
                    dq.append(v)
                elif par[v] != pv:
                    return []  # an odd cycle avoiding the boundary: not a planar k = 1 sector
    # flow network: S = boundary side 0, T = boundary side 1, unit capacity per qubit (undirected)
    S, T = m, m + 1
    N = m + 2
    cap = {}
    nbr = [set() for _ in range(N)]

    def add(u, v, q):
        cap[(u, v, q)] = cap.get((u, v, q), 0) + 1
        cap[(v, u, q)] = cap.get((v, u, q), 0) + 1
        nbr[u].add((v, q))
        nbr[v].add((u, q))

    for q, cs in enumerate(q2c):
        if len(cs) == 2:
            add(cs[0], cs[1], q)
        elif len(cs) == 1:
            side = par[cs[0]] ^ ((lx >> q) & 1)
            add(S if side == 0 else T, cs[0], q)
    flow = 0
    while True:
        prev = {S: None}
        dq = deque([S])
        while dq and T not in prev:
            u = dq.popleft()
            for v, q in nbr[u]:
                if v not in prev and cap[(u, v, q)] > 0:
                    prev[v] = (u, q)
                    dq.append(v)
        if T not in prev:
            break
        v = T
        while prev[v] is not None:
            u, q = prev[v]
            cap[(u, v, q)] -= 1
            cap[(v, u, q)] += 1
            v = u
        flow += 1
    # decompose: used qubit edges carry flow in one direction
    used = {}
    for (u, v, q), c in cap.items():
        if c == 0 and (v, u, q) in cap and cap[(v, u, q)] == 2:
            used.setdefault(u, []).append((v, q))
    fam = []
    for _ in range(flow):
        r, u = 0, S
        while u != T:
            v, q = used[u].pop()
            r |= 1 << q
            u = v
        fam.append(r)
    # keep only true class representatives
    good = [r for r in fam if popcount(r & lx) & 1 and all(popcount(r & b) % 2 == 0 for b in b_rows)
            and solve_in_span(a_rows, r ^ cz) is not None]
    return good


def coq_bits(vecs, width):
    return "[" + "; ".join(f"{v}" for v in vecs) + "]%N"


def sector(name, n, A, B, L, C, exh_max_dim, wit, witz, fams=None, dlow_claim=None):
    red = rref_with_t(A)
    bs = kbasis(n, red)
    phi_cs = []
    for b in bs:
        y = b
        for j, c in enumerate(C):
            if popcount(c & b) & 1:
                y ^= L[j]
        cs = solve_in_span(B, y)
        assert cs is not None, f"{name}: phi(b) outside row(B)"
        phi_cs.append(cs)
    exh = len(bs) <= exh_max_dim
    famcs = []
    dlow = 0
    if exh:
        dlow = dlow_claim  # the Coq check enumerates the kernel: a lower claim is still true, the file states bounds
    elif fams:
        dlow = min(len(f) for f in fams)
        for j, fam in enumerate(fams):
            famcs.append([solve_in_span(A, r ^ C[j]) for r in fam])
    dfs = None
    if not exh and not fams:
        # syndrome-driven search (QecDfs.v): no non-trivial kernel vector of weight <= d - 1
        mc = max(sum((a >> q) & 1 for a in A) for q in range(n))
        dfs = dict(mc=mc, D=dlow_claim - 1)
    data = dict(n=n, A=A, B=B, L=L, C=C, T=[pt for (_, pt, _) in red], piv=[pc for (_, _, pc) in red],
                CS=phi_cs, exh=exh, fams=fams if (fams and not exh) else [], famcs=famcs, dlow=dlow, wit=wit, witz=witz,
                nA=len(A), nB=len(B), dfs=dfs)
    return data


# bivariate-bicycle layout (ionq_superion_decoder::BivariateBicycle): qubit (block b, row r, column c) = b l m + r m + c;
# the translations (r, c) -> (r + s, c + t) are automorphisms (QecSym.v checks every one of them).
BB_LM = {"[[72,12,6]]": (6, 6), "[[90,8,10]]": (15, 3), "[[108,8,10]]": (9, 6), "[[144,12,12]]": (12, 6),
         "[[288,12,18]]": (12, 12), "[[360,12,<=24]]": (30, 6), "[[756,16,<=34]]": (21, 18), "ionq gross_code": (12, 6)}


def bb_swap(l, m):
    """Block swap composed with (r, c) -> (-r, -c): maps the rows of H_X onto the rows of H_Z and back (an involution);
    it carries the X sector (ker H_Z mod row H_X) onto the Z sector with the same weights."""
    lm = l * m
    def sigma(q):
        b, i = divmod(q, lm); r, c = divmod(i, m)
        return (1 - b) * lm + ((-r) % l) * m + ((-c) % m)
    return sigma


def sym_lines(l, m, mc, D):
    lm = l * m
    return [
        f"Definition l := {l}%nat.", f"Definition m := {m}%nat.", f"Definition lm := {lm}%nat.",
        "Definition shift (s t i : nat) : nat :=",
        "  let b := Nat.div i lm in let k := Nat.modulo i lm in",
        "  b * lm + Nat.modulo (Nat.div k m + s) l * m + Nat.modulo (Nat.modulo k m + t) m.",
        "(* two generators (x and y translations, each with its inverse); the group is the words x^s y^t *)",
        "Definition gens : list ((nat -> nat) * (nat -> nat)) :=",
        "  [(shift 1 0, shift (l - 1) 0); (shift 0 1, shift 0 (m - 1))].",
        "Definition words : list (list nat) :=",
        "  map (fun st => repeat 0 (fst st) ++ repeat 1 (snd st)) (list_prod (seq 0 l) (seq 0 m)).",
        "Definition widx (j : nat) : nat := if Nat.ltb j lm then j else j - lm.",
        "Definition cls (i : nat) : nat := if Nat.ltb i lm then 0 else 1.",
        "Definition roots : list nat := [0; lm].",
        f"Lemma sym_ok : gen2_check n rowsA rowsB rowsC {mc}%nat {D}%nat gens words widx cls roots = true. "
        "Proof. vm_compute. reflexivity. Qed.",
    ]


def swap_lines(l, m):
    lm = l * m
    return [
        f"Definition l := {l}%nat.", f"Definition m := {m}%nat.", f"Definition lm := {lm}%nat.",
        "(* block swap composed with (r, c) -> (-r, -c): an involution exchanging the rows of H_X and H_Z *)",
        "Definition sigma (i : nat) : nat :=",
        "  let b := Nat.div i lm in let k := Nat.modulo i lm in",
        "  (1 - b) * lm + Nat.modulo (l - Nat.div k m) l * m + Nat.modulo (m - Nat.modulo k m) m.",
    ]


def fast_lines(n, A):
    """The index arrays of QecFast (checked against the rows by data_ok): Ai = qubits of each check, Qc = checks of each
    qubit."""
    nA = len(A)
    ai = [[q for q in range(n) if (a >> q) & 1] for a in A]
    qc = [[c for c in range(nA) if (A[c] >> q) & 1] for q in range(n)]
    fmt = lambda ll: "[" + "; ".join("[" + "; ".join(map(str, l)) + "]" for l in ll) + "]"
    return [f"Definition nA := {nA}%nat.",
            f"Definition Ai : array (list int) := mk ({fmt(ai)})%uint63.",
            f"Definition Qc : array (list int) := mk ({fmt(qc)})%uint63."]


def coq_file(ident, data, comment, sym=None, transport=None, fast=False):
    """One sector certificate. sym = (l, m) runs dfs2 from one root per block under the translations; transport =
    (l, m, X module name) proves the lower bound from the X sector's by the sector-swap permutation."""
    n = data["n"]
    lines = [f"(* {comment} *)", "From QecCert Require Import QecCert QecDfs QecSym."]
    if fast:
        lines[-1] = "From QecCert Require Import QecCert QecDfs QecSym QecFast QecFastSym."
        lines.append("From Coq Require Import Uint63.")
        lines.append("From Coq Require PArray.")
        lines.append("Notation array := PArray.array.")
    if transport:
        lines.append(f"From QecCert.gen Require {transport[2]}.")
    lines += ["From Coq Require Import NArith List Lia.", "Import ListNotations.", "", f"Definition n := {n}%nat."]
    lines.append(f"Definition rowsA : list (list bool) := map (fun r => bits r n) {coq_bits(data['A'], n)}.")
    lines.append(f"Definition rowsB : list (list bool) := map (fun r => bits r n) {coq_bits(data['B'], n)}.")
    lines.append(f"Definition rowsL : list (list bool) := map (fun r => bits r n) {coq_bits(data['L'], n)}.")
    lines.append(f"Definition rowsC : list (list bool) := map (fun r => bits r n) {coq_bits(data['C'], n)}.")
    lines.append(f"Definition rowsT : list (list bool) := map (fun r => bits r {data['nA']}) {coq_bits(data['T'], data['nA'])}.")
    lines.append(f"Definition pivs : list nat := [{'; '.join(map(str, data['piv']))}].")
    lines.append(f"Definition rowsCS : list (list bool) := map (fun r => bits r {data['nB']}) {coq_bits(data['CS'], data['nB'])}.")
    fams = "[" + "; ".join("map (fun r => bits r n) " + coq_bits(f, n) for f in data["fams"]) + "]"
    famcs = "[" + "; ".join(f"map (fun r => bits r {data['nA']}) " + coq_bits(f, data['nA']) for f in data["famcs"]) + "]"
    lines.append(f"Definition fams : list (list (list bool)) := {fams}.")
    lines.append(f"Definition famcs : list (list (list bool)) := {famcs}.")
    lines.append(f"Definition wit : list bool := bits {data['wit']}%N n.")
    lines.append(f"Definition witz : list bool := bits {data['witz']}%N n.")
    lines.append(f"Definition sec := mkSector n rowsA rowsB rowsL rowsC rowsT pivs rowsCS "
                 f"{'true' if data['exh'] else 'false'} fams famcs {data['dlow']}%nat wit witz.")
    lines.append("Lemma ok : cert_ok sec = true. Proof. vm_compute. reflexivity. Qed.")
    lines.append(f"Definition {ident} := cert_sound sec ok.")
    d = popcount(data["wit"])
    lines.append(f"Lemma wit_weight : wt (s_wit sec) = {d}%nat. Proof. vm_compute. reflexivity. Qed.")
    # the lower bound: every kernel vector outside the row space of B weighs more than D (= dlow - 1)
    if transport:
        l, m, xmod, D = transport
        lines.extend(swap_lines(l, m))
        lines.append(f"Lemma tr_ok : transport_check n {xmod}.rowsA {xmod}.rowsB rowsA rowsB (sigma, sigma) = true. "
                     "Proof. vm_compute. reflexivity. Qed.")
        lines.append(f"Theorem lower : forall v, length v = n -> InKer rowsA v -> ~ InRowSpace n rowsB v -> {D} < wt v.")
        lines.append(f"Proof. exact (sector_transport n {xmod}.rowsA {xmod}.rowsB rowsA rowsB (sigma, sigma) {D} tr_ok {xmod}.lower). Qed.")
        dlow = D + 1
    elif data["dfs"] and sym and fast:
        mc, D = data["dfs"]["mc"], data["dfs"]["D"]
        lines.extend(fast_lines(n, data["A"]))
        lines.extend(sym_lines(sym[0], sym[1], mc, D)[:-1])
        lines.append(f"Lemma sym_ok : gen3_check n nA rowsA rowsB rowsC Ai Qc {mc}%nat {D}%nat gens words widx cls roots = true. "
                     "Proof. vm_compute. reflexivity. Qed.")
        lines.append(f"Theorem lower : forall v, length v = n -> InKer rowsA v -> ~ InRowSpace n rowsB v -> {D} < wt v.")
        lines.append(f"Proof. exact (sector_gen3_lower sec nA Ai Qc {mc}%nat {D}%nat gens words widx cls roots ok sym_ok). Qed.")
        dlow = D + 1
    elif data["dfs"] and sym:
        mc, D = data["dfs"]["mc"], data["dfs"]["D"]
        lines.extend(sym_lines(sym[0], sym[1], mc, D))
        lines.append(f"Theorem lower : forall v, length v = n -> InKer rowsA v -> ~ InRowSpace n rowsB v -> {D} < wt v.")
        lines.append(f"Proof. exact (sector_gen2_lower sec {mc}%nat {D}%nat gens words widx cls roots ok sym_ok). Qed.")
        dlow = D + 1
    elif data["dfs"] and fast:
        mc, D = data["dfs"]["mc"], data["dfs"]["D"]
        lines.extend(fast_lines(n, data["A"]))
        lines.append(f"Lemma dfs_ok : dfs3_check n nA rowsA rowsC Ai Qc {mc}%nat {D}%nat = true. Proof. vm_compute. reflexivity. Qed.")
        lines.append(f"Theorem lower : forall v, length v = n -> InKer rowsA v -> ~ InRowSpace n rowsB v -> {D} < wt v.")
        lines.append(f"Proof. exact (sector_dfs3_lower sec nA Ai Qc {mc}%nat {D}%nat ok dfs_ok). Qed.")
        dlow = D + 1
    elif data["dfs"]:
        mc, D = data["dfs"]["mc"], data["dfs"]["D"]
        lines.append(f"Lemma dfs_ok : dfs2_check n rowsA rowsC {mc}%nat {D}%nat = true. Proof. vm_compute. reflexivity. Qed.")
        lines.append(f"Theorem lower : forall v, length v = n -> InKer rowsA v -> ~ InRowSpace n rowsB v -> {D} < wt v.")
        lines.append(f"Proof. exact (sector_dfs2_lower sec {mc}%nat {D}%nat ok dfs_ok). Qed.")
        dlow = D + 1
    else:
        dlow = data["dlow"]
        lines.append(f"Theorem lower : forall v, length v = n -> InKer rowsA v -> ~ InRowSpace n rowsB v -> {dlow - 1} < wt v.")
        lines.append("Proof. intros v Hv Hvk Hnot. destruct (cert_sound sec ok) as [_ [_ [_ [_ [_ [Hlow _]]]]]]. "
                     "pose proof (Hlow v Hv Hvk Hnot) as H. simpl in H. lia. Qed.")
    lines.append("Theorem upper : exists v, InKer rowsA v /\\ wt v = " + f"{d} /\\ ~ InRowSpace n rowsB v.")
    lines.append("Proof. destruct (cert_sound sec ok) as [_ [_ [_ [_ [_ [_ [w [Hw1 [Hw2 Hw3]]]]]]]]]. "
                 "exists w. split; [exact Hw1|]. split; [rewrite Hw2; exact wit_weight | exact Hw3]. Qed.")
    if dlow == d:
        lines.append(f"(* The distance of this sector is exactly {d}: every kernel vector outside the row space of B weighs at least "
                     f"{d}, and one weighs {d}. *)")
        lines.append(f"Theorem distance : (forall v, length v = n -> InKer rowsA v -> ~ InRowSpace n rowsB v -> {d} <= wt v) /\\")
        lines.append(f"  (exists v, InKer rowsA v /\\ wt v = {d} /\\ ~ InRowSpace n rowsB v).")
        lines.append("Proof. split; [intros v Hv Hvk Hnot; pose proof (lower v Hv Hvk Hnot); lia | exact upper]. Qed.")
        thm = "distance"
    else:
        lines.append(f"(* Bounds: every kernel vector outside the row space of B weighs at least {dlow}, and one weighs {d}. *)")
        lines.append(f"Theorem distance_bounds : (forall v, length v = n -> InKer rowsA v -> ~ InRowSpace n rowsB v -> {dlow} <= wt v) /\\")
        lines.append(f"  (exists v, InKer rowsA v /\\ wt v = {d} /\\ ~ InRowSpace n rowsB v).")
        lines.append("Proof. split; [intros v Hv Hvk Hnot; pose proof (lower v Hv Hvk Hnot); lia | exact upper]. Qed.")
        thm = "distance_bounds"
    lines.append(f"Print Assumptions {ident}.")
    lines.append(f"Print Assumptions {thm}.")
    return "\n".join(lines) + "\n", dlow, thm


def safe(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("outdir")
    ap.add_argument("--only", default="")
    ap.add_argument("--exh-max-dim", type=int, default=22)
    ap.add_argument("--isd-iters", type=int, default=300)
    ap.add_argument("--witnesses", help="JSON {name: {sector: [[qubits], ...]}} of externally found logical operators; "
                    "each is verified here and used as the upper-bound witness when lighter than what ISD finds")
    ap.add_argument("--search-depth", default="", help="NAME=D;...: run the Coq search to depth D (proves d >= D + 1) "
                    "instead of d - 1 for those lattices, when the full search is too long for Coq")
    ap.add_argument("--fast", default="", help="NAME;...: use the QecFast engine (primitive arrays and 63-bit integers; "
                    "Print Assumptions then lists Coq's PrimInt63/PArray primitives) for the X-sector search of those lattices")
    args = ap.parse_args()
    fast_names = set(filter(None, args.fast.split(";")))
    witnesses = json.load(open(args.witnesses)) if args.witnesses else {}
    depth_override = {}
    for item in filter(None, args.search_depth.split(";")):
        name, dd = item.rsplit("=", 1)
        depth_override[name] = int(dd)
    rng = random.Random(20261108)
    os.makedirs(args.outdir, exist_ok=True)
    index = []
    rows, xzzx = [], []
    for raw in open(args.dump):
        row = json.loads(raw)
        if row["kind"] == "stabilizer":
            # a stabilizer code that is CSS up to Hadamards: certify the CSS image, then the Pauli statement (QecPauli.v)
            res = css_flip(row["x"], row["z"], row["n"], with_flip=True)
            if res is None:
                continue
            hx_l, hz_l, flip = res
            css_row = dict(kind="css", family="css_image", name=row["name"] + " CSS image",
                           source=row["source"] + " under Hadamards", n=row["n"], hx=hx_l, hz=hz_l)
            rows.append(css_row)
            xzzx.append((row, css_row, flip))
        else:
            rows.append(row)
    for row in rows:
        if args.only and args.only not in row["name"]:
            continue
        if row["kind"] == "subsystem":
            # dressed distance: X errors in the kernel of the Z stabilizers, taken modulo the X gauge group
            n = row["n"]
            gx, gz, sx, sz = (mask(row[k]) for k in ("gauge_x", "gauge_z", "stab_x", "stab_z"))
            if any(popcount(a & b) & 1 for a in gx for b in sz) or any(popcount(a & b) & 1 for a in gz for b in sx):
                continue
            toric_fams = None
            lx, cz = logical_bases(gx, sz, n)
            lz, cx = logical_bases(gz, sx, n)
            if not lx or not lz:
                continue
            sectors = (("X", (sz, gx, lx, cz)), ("Z", (sx, gz, lz, cx)))
        else:
            if row["kind"] != "css":
                continue
            n = row["n"]
            hx, hz = mask(row["hx"]), mask(row["hz"])
            if any(popcount(a & b) & 1 for a in hx for b in hz):
                continue
            toric_fams = None
            if "toric" in row["source"].lower():
                # utils::generate_toric_css layout: h(r, c) = r L + c, v(r, c) = L^2 + r L + c.
                l = int(round((n / 2) ** 0.5))
                h = lambda r, c: r * l + c
                v = lambda r, c: l * l + r * l + c
                bitset = lambda qs: sum(1 << q for q in qs)
                rowh = [bitset(h(r, c) for c in range(l)) for r in range(l)]
                colh = [bitset(h(r, c) for r in range(l)) for c in range(l)]
                rowv = [bitset(v(r, c) for c in range(l)) for r in range(l)]
                colv = [bitset(v(r, c) for r in range(l)) for c in range(l)]
                xs, zs = [colh[0], rowv[0]], [rowh[0], colv[0]]
                toric_fams = {"X": [rowh, colv], "Z": [colh, rowv]}
                # the layout is an assumption about the generator: keep it only when every vector checks out (the Coq
                # certificate re-checks all of it; this only avoids writing a certificate that would fail to compile)
                even = lambda v, rows: all(popcount(v & r) % 2 == 0 for r in rows)
                good = (all(even(x, hz) for x in xs) and all(even(z, hx) for z in zs)
                        and all(even(r, hx) and solve_in_span(hz, r ^ zs[j]) is not None
                                for j, fam in enumerate(toric_fams["X"]) for r in fam)
                        and all(even(r, hz) and solve_in_span(hx, r ^ xs[j]) is not None
                                for j, fam in enumerate(toric_fams["Z"]) for r in fam))
                if not good:
                    toric_fams = None
                    xs, zs = logical_bases(hx, hz, n)
            else:
                xs, zs = logical_bases(hx, hz, n)
            if not xs:
                continue
            sectors = (("X", (hz, hx, xs, zs)), ("Z", (hx, hz, zs, xs)))
        for sec, (A, B, L, C) in sectors:
            d, exact = min_weight_outside(A, B, n, 1 << 22, args.isd_iters, rng)
            # witness of weight d: search again for an explicit vector
            wit = find_witness(A, B, L, C, n, d, rng)
            for w in witnesses.get(row["name"], {}).get(sec, []):
                mw = sum(1 << q for q in w)
                if popcount(mw) < popcount(wit) and all(popcount(mw & a) % 2 == 0 for a in A) and Span(B).reduce(mw):
                    wit, d = mw, popcount(mw)
            witz = next(c for c in C if popcount(c & wit) & 1)
            fams = None
            if toric_fams is not None and len(kernel_basis(A, n)) > args.exh_max_dim:
                fams = toric_fams[sec]
            elif len(C) == 1 and len(kernel_basis(A, n)) > args.exh_max_dim:
                f = disjoint_family(B, A, n, C[0], L[0])
                fams = [f] if f else None
            dclaim = d if row["name"] not in depth_override else depth_override[row["name"]] + 1
            data = sector(row["name"], n, A, B, L, C, args.exh_max_dim, wit, witz, fams, dlow_claim=dclaim)
            ident = f"cert_{safe(row['name'])}_{sec}"
            path = os.path.join(args.outdir, f"L_{safe(row['name'])}_{sec}.v")
            bb = BB_LM.get(row["name"])
            transport = None
            if bb and sec == "Z" and data["dfs"]:
                # the Z sector of a bivariate-bicycle code is the X sector under the block swap: no second search
                xd = next(e for e in index if e[1] == row["name"] and e[2] == "X")
                transport = (bb[0], bb[1], f"L_{safe(row['name'])}_X", xd[5] - 1)
                mode = "transport"
            else:
                mode = "exhaustive" if data["exh"] else ("disjoint" if data["fams"] else ("dfs2+translations" if bb else "dfs2"))
            fast = row["name"] in fast_names and data["dfs"] and not transport
            text, dlow, thm = coq_file(ident, data, f"{row['name']} ({row['source']}), sector {sec}: n = {n}, k = {len(L)}",
                                       bb if sec == "X" else None, transport, fast=fast)
            if fast:
                mode = mode.replace("dfs2", "dfs3")
            text = text.replace(f"sector {sec}: n = {n}, k = {len(L)}",
                                f"sector {sec}: n = {n}, k = {len(L)}, lower bound {dlow} ({mode}), witness weight {popcount(wit)}")
            open(path, "w").write(text)
            index.append((path, row["name"], sec, n, len(L), dlow, popcount(wit), mode))
            print(f"{row['name']:44s} {sec} n={n:4d} k={len(L):2d} dlow={dlow:3d} wit={popcount(wit):3d} {mode}"
                  + (f" mc={data['dfs']['mc']} D={data['dfs']['D']}" if data['dfs'] and not transport else "")
                  + (f" -> {thm}" if thm != "distance" else ""), flush=True)
    for row, css_row, flip in xzzx:
        if args.only and args.only not in row["name"]:
            continue
        got = {e[2]: e for e in index if e[1] == css_row["name"]}
        if set(got) != {"X", "Z"}:
            continue
        dX, dZ = got["X"][6], got["Z"][6]
        path = os.path.join(args.outdir, f"L_{safe(row['name'])}_pauli.v")
        open(path, "w").write(pauli_file(row, css_row, flip, dX, dZ))
        index.append((path, row["name"], "Pauli", row["n"], got["X"][4], min(dX, dZ), min(dX, dZ), "css image"))
        print(f"{row['name']:44s} Pauli n={row['n']:4d} d={min(dX, dZ)} via {css_row['name']}", flush=True)
    ipath = os.path.join(args.outdir, "index.json")
    merged = {}
    if os.path.exists(ipath):
        merged = {e[0]: e for e in json.load(open(ipath))}
    merged.update({e[0]: list(e) for e in index})
    json.dump(sorted(merged.values()), open(ipath, "w"), indent=1)


def pauli_file(row, css_row, flip, dX, dZ):
    n = row["n"]
    X, Z = f"L_{safe(css_row['name'])}_X", f"L_{safe(css_row['name'])}_Z"
    m = len(row["x"])
    order = []  # generators that become pure X first (the order of hx), then pure Z (the order of hz)
    kinds = []
    for g in range(m):
        support = set(row["x"][g]) | set(row["z"][g])
        new_x = [i for i in row["x"][g] if not flip[i]] + [i for i in row["z"][g] if flip[i]]
        kinds.append(len(new_x) == len(support))
    order = [g for g in range(m) if kinds[g]] + [g for g in range(m) if not kinds[g]]
    bitsof = lambda qs: sum(1 << q for q in qs)
    pairs = "; ".join(f"({bitsof(row['x'][g])}, {bitsof(row['z'][g])})" for g in order)
    hmask = sum(1 << i for i in range(n) if flip[i])
    d = min(dX, dZ)
    return "\n".join([
        f"(* {row['name']} ({row['source']}): its stabilizer rows (those that become pure X first) are the CSS code",
        f"   {css_row['name']} conjugated by Hadamards on h; Pauli distance exactly {d}. *)",
        "From QecCert Require Import QecCert QecPauli.",
        f"From QecCert.gen Require {X} {Z}.",
        "From Coq Require Import NArith List Bool Arith Lia.",
        "Import ListNotations.", "",
        f"Definition n := {n}%nat.",
        f"Definition h : list bool := bits {hmask}%N n.",
        f"Definition S : list (list bool * list bool) := map (fun p => (bits (fst p) n, bits (snd p) n)) [{pairs}]%N.",
        "Lemma hlen : length h = n. Proof. reflexivity. Qed.",
        "Lemma Slen : forall r, In r S -> length (fst r) = n /\\ length (snd r) = n.",
        "Proof.",
        "  intros r Hr. assert (H : forallb (fun r0 => (length (fst r0) =? n) && (length (snd r0) =? n)) S = true)",
        "    by (vm_compute; reflexivity).",
        "  rewrite forallb_forall in H. pose proof (H r Hr) as H1. apply andb_true_iff in H1 as [H1 H2].",
        "  split; apply Nat.eqb_eq; assumption.",
        "Qed.",
        f"Lemma HXl : RowsLen n {X}.rowsB. Proof. apply rows_len_ok_sound. vm_compute. reflexivity. Qed.",
        f"Lemma HZl : RowsLen n {X}.rowsA. Proof. apply rows_len_ok_sound. vm_compute. reflexivity. Qed.",
        f"Lemma img : map (had h) S = map (fun a => (a, zeros n)) {X}.rowsB ++ map (fun b => (zeros n, b)) {X}.rowsA.",
        "Proof. vm_compute. reflexivity. Qed.",
        f"Lemma eqA : {Z}.rowsA = {X}.rowsB. Proof. vm_compute. reflexivity. Qed.",
        f"Lemma eqB : {Z}.rowsB = {X}.rowsA. Proof. vm_compute. reflexivity. Qed.",
        f"(* Every Pauli commuting with S and outside the group it generates weighs at least {d}; one weighs {d}. *)",
        "Theorem distance :",
        f"  (forall x z, length x = n -> length z = n -> InNorm S x z -> ~ InGroup n S x z -> {d} <= pwt x z) /\\",
        f"  (exists x z, length x = n /\\ length z = n /\\ InNorm S x z /\\ ~ InGroup n S x z /\\ pwt x z = {d}).",
        "Proof.",
        f"  destruct {X}.distance as [HdX _]. destruct {Z}.distance as [HdZ _].",
        "  split.",
        "  - intros x z Hx Hz Hn Hg.",
        f"    assert (HdZ' : forall v, length v = n -> InKer {X}.rowsB v -> ~ InRowSpace n {X}.rowsA v -> {dZ} <= wt v).",
        "    { intros v Hv Hk Hnot. rewrite <- eqA in Hk. rewrite <- eqB in Hnot. exact (HdZ v Hv Hk Hnot). }",
        f"    pose proof (xzzx_lower n h S {X}.rowsB {X}.rowsA {dX} {dZ} hlen Slen HXl HZl img HdX HdZ' x z Hx Hz Hn Hg) as H.",
        "    simpl in H. lia.",
        f"  - assert (wl : length {X}.wit = n) by (vm_compute; reflexivity).",
        f"    assert (wk : InKer {X}.rowsA {X}.wit) by (apply ker_of_forallb; vm_compute; reflexivity).",
        f"    assert (wn : ~ InRowSpace n {X}.rowsB {X}.wit).",
        f"    {{ apply (not_inRowSpace n {X}.rowsB {X}.witz); [apply perp_of_forallb; vm_compute; reflexivity | vm_compute; reflexivity]. }}",
        f"    assert (ww : wt {X}.wit = {dX}) by (vm_compute; reflexivity).",
        f"    destruct (xzzx_upper n h S {X}.rowsB {X}.rowsA hlen Slen HXl HZl img {X}.wit wl wk wn) as [x [z [H1 [H2 [H3 [H4 H5]]]]]].",
        "    exists x, z. repeat split; try assumption; try (rewrite H5, ww; reflexivity).",
        "Qed.",
        "Print Assumptions distance.",
    ]) + "\n"


def find_witness(A, B, L, C, n, d, rng):
    """A kernel vector of weight d outside row(B) (exhaustive over small kernels, else ISD samples)."""
    ker = kernel_basis(A, n)
    bspan = Span(B)
    best = None
    if len(ker) <= 22:
        cur = 0
        for i in range(1, 2 ** len(ker)):
            cur ^= ker[(i & -i).bit_length() - 1]
            if popcount(cur) == d and bspan.reduce(cur):
                return cur
    for _ in range(4000 if n <= 200 else 400):
        perm = list(range(n))
        rng.shuffle(perm)
        rows = list(ker)
        k = len(rows)
        used = [False] * k
        for c in perm:
            pr = next((i for i in range(k) if not used[i] and (rows[i] >> c) & 1), None)
            if pr is None:
                continue
            used[pr] = True
            for i in range(k):
                if i != pr and (rows[i] >> c) & 1:
                    rows[i] ^= rows[pr]
        for v in rows + [rows[i] ^ rows[j] for i in range(k) for j in range(i + 1, min(k, i + 65))]:
            if popcount(v) == d and bspan.reduce(v):
                return v
            if 0 < popcount(v) < (popcount(best) if best else n + 1) and bspan.reduce(v):
                best = v
    return best


if __name__ == "__main__":
    main()
