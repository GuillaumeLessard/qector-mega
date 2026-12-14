#!/usr/bin/env python3
"""Independent verification of every lattice the crate builds.

Input: the JSON lines written by `code_catalog::lattice_dump::lattice_dump_for_independent_verification`
(`QECTOR_LATTICE_DUMP=<out.jsonl> cargo test --lib -- --ignored lattice_dump_for_independent_verification`).
The GF(2) algebra below shares no code with the Rust generators. Per lattice it re-derives:

* structure: indices in range, no empty or repeated rows;
* commutation: CSS (every X row meets every Z row evenly), symplectic for general stabilizer codes, and for subsystem
  codes the stabilizers inside the gauge group and commuting with every gauge generator;
* `k` (CSS: n - rank Hx - rank Hz; stabilizer: n - rank[X|Z]; subsystem: n - rank Gx - rank Gz + rank(Gx Gz^T)) and,
  for subsystem codes, the gauge-qubit count rank(Gx Gz^T);
* matching structure (every qubit in at most two checks of a sector), reported;
* given logical operators: commute with the other sector, anticommute with each other, outside the stabilizer span;
* distance: min weight of a vector in ker(A) outside span(B) (CSS dX: A = Hz, B = Hx; dZ swapped; subsystem dressed
  distance: A = the other sector's stabilizers, B = this sector's gauges). EXACT by enumerating every nontrivial coset
  when (2^q - 1) * 2^rank(B) <= the budget, else an upper bound by randomized information-set decoding (a witness of
  that weight is found; nothing lighter was found). XZZX-type codes are first mapped to a CSS code by a local
  Hadamard pattern found here (a GF(2) parity solve), which preserves weights.

usage: verify_lattices.py DUMP.jsonl [--isd-iters N] [--budget N] [--seed S] [--out REPORT.md] [--witnesses W.json]
Exit 1 when any lattice FAILS a check that the lattice itself claims.
"""
import argparse
import json
import random
import re
import sys


def mask(rows):
    out = []
    for r in rows:
        m = 0
        for q in r:
            m |= 1 << q
        out.append(m)
    return out


def popcount(x):
    return bin(x).count("1")


class Span:
    """Row-echelon basis over GF(2) (pivot = highest set bit)."""

    def __init__(self, vecs=()):
        self.piv = {}
        for v in vecs:
            self.add(v)

    def reduce(self, v):
        while v:
            h = v.bit_length() - 1
            p = self.piv.get(h)
            if p is None:
                return v
            v ^= p
        return 0

    def add(self, v):
        v = self.reduce(v)
        if v:
            self.piv[v.bit_length() - 1] = v
            return True
        return False

    def rank(self):
        return len(self.piv)

    def basis(self):
        return list(self.piv.values())


def rank(vecs):
    return Span(vecs).rank()


def kernel_basis(rows, n):
    """Basis of {x in F2^n : r.x = 0 for every row r} (rows as masks)."""
    # Reduced row echelon on the rows, then one kernel vector per free column.
    piv_rows = []  # (pivot column, row)
    for r in rows:
        for c, pr in piv_rows:
            if (r >> c) & 1:
                r ^= pr
        if r:
            c = (r & -r).bit_length() - 1  # lowest set bit as pivot
            new = []
            for c2, pr in piv_rows:
                if (pr >> c) & 1:
                    pr ^= r
                new.append((c2, pr))
            piv_rows = new + [(c, r)]
    pivots = {c: r for c, r in piv_rows}
    basis = []
    for f in range(n):
        if f in pivots:
            continue
        v = 1 << f
        for c, r in pivots.items():
            if (r >> f) & 1:
                v |= 1 << c
        basis.append(v)
    return basis


def min_weight_outside(a_rows, b_rows, n, budget, isd_iters, rng):
    """(weight, exact?) of the lightest x with A x = 0 and x outside span(B); B's rows must lie in ker(A)."""
    ker = kernel_basis(a_rows, n)
    bspan = Span(b_rows)
    # Logical basis: kernel vectors independent modulo span(B).
    quot = Span(bspan.basis())
    logicals = [v for v in ker if quot.add(v)]
    q = len(logicals)
    if q == 0:
        return None, True
    rb = bspan.rank()
    if (2 ** q - 1) * (2 ** rb) <= budget:
        gens = bspan.basis()
        best = n + 1
        for combo in range(1, 2 ** q):
            v = 0
            for i in range(q):
                if (combo >> i) & 1:
                    v ^= logicals[i]
            # Gray-code walk over span(B).
            cur = v
            best = min(best, popcount(cur))
            for i in range(1, 2 ** rb):
                cur ^= gens[(i & -i).bit_length() - 1]
                w = popcount(cur)
                if w < best:
                    best = w
        return best, True
    # Randomized information-set decoding: random column order, reduced echelon form of the kernel basis, then every
    # row and every pair of rows as candidates; keep the lightest candidate outside span(B).
    best = n + 1
    k = len(ker)
    for _ in range(isd_iters):
        perm = list(range(n))
        rng.shuffle(perm)
        rows = list(ker)
        used = [False] * k
        for c in perm:
            pr = next((i for i in range(k) if not used[i] and (rows[i] >> c) & 1), None)
            if pr is None:
                continue
            used[pr] = True
            pv = rows[pr]
            for i in range(k):
                if i != pr and (rows[i] >> c) & 1:
                    rows[i] ^= pv
        cands = rows + [rows[i] ^ rows[j] for i in range(k) for j in range(i + 1, min(k, i + 1 + 64))]
        for v in cands:
            w = popcount(v)
            if 0 < w < best and bspan.reduce(v):
                best = w
    return best, False


def check_rows(rows, n, label, problems):
    for i, r in enumerate(rows):
        if not r:
            problems.append(f"{label} row {i} is empty")
        if len(set(r)) != len(r):
            problems.append(f"{label} row {i} repeats a qubit")
        if any(q >= n or q < 0 for q in r):
            problems.append(f"{label} row {i} has a qubit outside 0..{n}")


def graphlike(rows, n):
    deg = [0] * n
    for r in rows:
        for q in r:
            deg[q] += 1
    return max(deg) <= 2 if deg else True


def css_flip(xs, zs, n, with_flip=False):
    """Find qubits F such that swapping X/Z on F makes every generator pure X or pure Z (parity union-find over
    generator types and qubit flips). Returns (hx, hz) of the CSS code or None."""
    m = len(xs)
    parent = list(range(m + n))
    par = [0] * (m + n)

    def find(a):
        if parent[a] == a:
            return a, 0
        r, p = find(parent[a])
        parent[a] = r
        par[a] ^= p
        return r, par[a]

    def union(a, b, rel):  # value(a) xor value(b) == rel
        (ra, pa), (rb, pb) = find(a), find(b)
        if ra == rb:
            return (pa ^ pb) == rel
        parent[ra] = rb
        par[ra] = pa ^ pb ^ rel
        return True

    # Generator g: type t_g (0 = becomes X, 1 = becomes Z); qubit i: flip f_i. A qubit with X in g becomes X iff
    # not flipped: f_i = t_g. A qubit with Z in g becomes X iff flipped: f_i = 1 - t_g. A Y qubit cannot be fixed.
    for g in range(m):
        if set(xs[g]) & set(zs[g]):
            return None
        for i in xs[g]:
            if not union(m + i, g, 0):
                return None
        for i in zs[g]:
            if not union(m + i, g, 1):
                return None
    hx, hz = [], []
    flip = [find(m + i)[1] for i in range(n)]
    for g in range(m):
        support = sorted(set(xs[g]) | set(zs[g]))
        new_x = [i for i in xs[g] if not flip[i]] + [i for i in zs[g] if flip[i]]
        (hx if len(new_x) == len(support) else hz).append(support)
    return (hx, hz, flip) if with_flip else (hx, hz)


def verify(row, args, rng):
    n = row["n"]
    kind = row["kind"]
    problems, notes = [], []
    res = {"name": row["name"], "source": row["source"], "n": n}
    if kind == "graph":
        check_rows(row["checks"], n, "check", problems)
        res.update(k="-", d="-", graph="yes" if graphlike(row["checks"], n) else "NO")
        if not graphlike(row["checks"], n):
            notes.append("a column touches more than two checks")
        return res, problems, notes
    if kind == "stabilizer":
        xs, zs = row["x"], row["z"]
        check_rows([sorted(set(a) | set(b)) for a, b in zip(xs, zs)], n, "generator", problems)
        X, Z = mask(xs), mask(zs)
        for i in range(len(X)):
            for j in range(i + 1, len(X)):
                if (popcount(X[i] & Z[j]) + popcount(Z[i] & X[j])) % 2:
                    problems.append(f"generators {i} and {j} anticommute")
                    break
        k = n - rank([(x << n) | z for x, z in zip(X, Z)])
        res["k"] = k
        if row.get("claim_k") is not None and row["claim_k"] != k:
            problems.append(f"k = {k}, claimed {row['claim_k']}")
        flipped = css_flip(xs, zs, n)
        if flipped is None:
            notes.append("not locally Hadamard-equivalent to a CSS code; distance not measured")
            res["d"] = "?"
        else:
            hx, hz = mask(flipped[0]), mask(flipped[1])
            dx, ex = min_weight_outside(hz, hx, n, args.budget, args.isd_iters, rng)
            dz, ez = min_weight_outside(hx, hz, n, args.budget, args.isd_iters, rng)
            d = min(dx, dz)
            res["d"] = f"{d}" + ("" if ex and ez else " (<=, ISD)")
            notes.append("CSS after a local Hadamard pattern")
            if row.get("claim_d") is not None and (d < row["claim_d"] or (ex and ez and d != row["claim_d"])):
                problems.append(f"d = {d}, claimed {row['claim_d']}")
        return res, problems, notes
    if kind == "subsystem":
        for lab in ("gauge_x", "gauge_z", "stab_x", "stab_z"):
            check_rows(row[lab], n, lab, problems)
        gx, gz, sx, sz = (mask(row[l]) for l in ("gauge_x", "gauge_z", "stab_x", "stab_z"))
        span_gx, span_gz = Span(gx), Span(gz)
        if any(span_gx.reduce(v) for v in sx):
            problems.append("an X stabilizer is outside the X gauge span")
        if any(span_gz.reduce(v) for v in sz):
            problems.append("a Z stabilizer is outside the Z gauge span")
        if any(popcount(s & g) % 2 for s in sx for g in gz) or any(popcount(s & g) % 2 for s in sz for g in gx):
            problems.append("a stabilizer anticommutes with a gauge generator")
        mrows = [sum(((popcount(a & b) & 1) << j) for j, b in enumerate(gz)) for a in gx]
        g = rank(mrows)
        k = n - span_gx.rank() - span_gz.rank() + g
        if rank(sx) + rank(sz) != span_gx.rank() + span_gz.rank() - 2 * g:
            problems.append("the stabilizers given are not the whole centre of the gauge group")
        res["k"] = k
        res["g"] = g
        if row.get("claim_k") is not None and row["claim_k"] != k:
            problems.append(f"k = {k}, claimed {row['claim_k']}")
        if row.get("claim_g") is not None and row["claim_g"] != g:
            problems.append(f"gauge qubits = {g}, claimed {row['claim_g']}")
        dx, ex = min_weight_outside(sz, gx, n, args.budget, args.isd_iters, rng)
        dz, ez = min_weight_outside(sx, gz, n, args.budget, args.isd_iters, rng)
        d = min(dx, dz)
        res["d"] = f"{d}" + ("" if ex and ez else " (<=, ISD)") + f" [dX {dx}, dZ {dz}]"
        if row.get("claim_d") is not None and (d < row["claim_d"] or (ex and ez and d != row["claim_d"])):
            problems.append(f"dressed d = {d}, claimed {row['claim_d']}")
        return res, problems, notes
    # CSS
    check_rows(row["hx"], n, "Hx", problems)
    check_rows(row["hz"], n, "Hz", problems)
    hx, hz = mask(row["hx"]), mask(row["hz"])
    bad = sum(1 for a in hx for b in hz if popcount(a & b) % 2)
    if bad:
        problems.append(f"{bad} (X, Z) check pairs anticommute")
    k = n - rank(hx) - rank(hz)
    res["k"] = k
    if row.get("claim_k") is not None and row["claim_k"] != k:
        problems.append(f"k = {k}, claimed {row['claim_k']}")
    res["graph"] = ("X" if graphlike(row["hx"], n) else "") + ("Z" if graphlike(row["hz"], n) else "") or "no"
    if bad:
        res["d"] = "n/a"
        return res, problems, notes
    dx, ex = min_weight_outside(hz, hx, n, args.budget, args.isd_iters, rng)
    dz, ez = min_weight_outside(hx, hz, n, args.budget, args.isd_iters, rng)
    if dx is None or dz is None:
        res["d"] = "no logical"
        if row.get("claim_d"):
            problems.append(f"no logical operator although d = {row['claim_d']} is claimed")
        return res, problems, notes
    # externally found witnesses (e.g. by a stronger information-set decoder): verified here, never trusted
    for sec, (a_rows, b_rows) in (("X", (hz, hx)), ("Z", (hx, hz))):
        for w in (args.witnesses or {}).get(row["name"], {}).get(sec, []):
            mw = mask([w])[0]
            if not all(popcount(mw & r) % 2 == 0 for r in a_rows):
                problems.append(f"given {sec} witness is not in the kernel")
            elif not Span(b_rows).reduce(mw):
                problems.append(f"given {sec} witness is a stabilizer")
            else:
                notes.append(f"given {sec} witness of weight {len(w)} verified")
                if sec == "X" and len(w) < dx:
                    dx = len(w)
                if sec == "Z" and len(w) < dz:
                    dz = len(w)
    d = min(dx, dz)
    exact = ex and ez
    res["d"] = f"{d}" + ("" if exact else " (<=, ISD)") + (f" [dX {dx}, dZ {dz}]" if dx != dz else "")
    cd = row.get("claim_d")
    kind_d = row.get("claim_d_kind", "")
    m = re.search(r"Exact \{ distance: (\d+) \}", kind_d)
    if m and cd is not None and int(m.group(1)) != cd:
        # LogicalCode::distance() is the nominal distance of the family (for the repetition code the bit-flip
        # distance d, in the X sector); the estimate tag Exact { distance } is the quantum distance the code
        # documents, and that is the claim checked below.
        nominal, cd = cd, int(m.group(1))
        notes.append(f"nominal d = {nominal} (LogicalCode::distance()) is the best sector (dX {dx}, dZ {dz}); "
                     f"the documented quantum distance is Exact {{ distance: {cd} }}")
        if exact and max(dx, dz) != nominal:
            problems.append(f"neither sector has the nominal distance {nominal}")
    if cd is not None and kind_d == "published upper bound":
        if d < cd:
            notes.append(f"NEW: a logical of weight {d} is lighter than the published upper bound {cd}")
        elif d == cd:
            notes.append(f"the published upper bound {cd} is attained (d <= {cd} verified)")
        else:
            notes.append(f"nothing lighter than {d} found; the published upper bound {cd} is not reached by this search")
    elif cd is not None:
        if d < cd:
            problems.append(f"found a logical of weight {d} < claimed d = {cd}")
        elif exact and d != cd:
            if "Exact" in kind_d or kind_d in ("textbook", "derived", "claimed by name"):
                problems.append(f"exact d = {d}, claimed {cd}")
            else:
                notes.append(f"exact d = {d}; the claim {cd} is a bound ({kind_d})")
        elif not exact and d > cd:
            notes.append(f"ISD found nothing lighter than {d}; the claim {cd} is not reached by this search")
    lx, lz = row.get("logical_x"), row.get("logical_z")
    if lx is not None and lz is not None and len(lx) and len(lz):
        mx, mz = mask([lx])[0], mask([lz])[0]
        if any(popcount(mx & z) % 2 for z in hz):
            problems.append("logical X anticommutes with a Z check")
        if any(popcount(mz & x) % 2 for x in hx):
            problems.append("logical Z anticommutes with an X check")
        if popcount(mx & mz) % 2 == 0:
            problems.append("logical X and logical Z commute")
        if not Span(hx).reduce(mx):
            problems.append("logical X lies in the X stabilizer span")
        if not Span(hz).reduce(mz):
            problems.append("logical Z lies in the Z stabilizer span")
        notes.append(f"logicals ok (weights {len(lx)}, {len(lz)})" if not problems else "logicals checked")
    return res, problems, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--isd-iters", type=int, default=300)
    ap.add_argument("--budget", type=int, default=1 << 22)
    ap.add_argument("--seed", type=int, default=20261108)
    ap.add_argument("--out")
    ap.add_argument("--witnesses", help="JSON {lattice name: {\"X\": [[qubits], ...], \"Z\": [...]}} of externally found "
                    "logical operators; each is verified (kernel, non-stabilizer) and used as an upper bound")
    args = ap.parse_args()
    args.witnesses = json.load(open(args.witnesses)) if args.witnesses else {}
    rng = random.Random(args.seed)
    lines = ["| lattice | source | n | k | d (measured) | matching | verdict | notes |", "|---|---|---|---|---|---|---|---|"]
    failed = 0
    for raw in open(args.dump):
        row = json.loads(raw)
        res, problems, notes = verify(row, args, rng)
        verdict = "FAIL" if problems else "PASS"
        failed += bool(problems)
        claim = f"claim k={row.get('claim_k')}, d={row.get('claim_d')} ({row.get('claim_d_kind', '-')})"
        lines.append(f"| {res['name']} | `{res['source']}` | {res['n']} | {res.get('k', '-')} | {res.get('d', '-')} | "
                     f"{res.get('graph', '-')} | **{verdict}** | {'; '.join(problems + notes)}; {claim} |")
        print(lines[-1], flush=True)
    text = "\n".join(lines) + f"\n\n{failed} lattice(s) failed.\n"
    if args.out:
        open(args.out, "w").write(text)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
