#!/usr/bin/env python3
"""Black-box checks of an installed qector_mega wheel, Community tier (no licence configured).

    python -I wheel_checks.py FEATURE[,FEATURE...]

Run from a clean venv outside any checkout. Checks: the native extension loads; build_info() reports the
package version and every listed feature and none of the GPU / LLVM features; the build paths are redacted from
build_info()["rustflags"]; 200 random syndromes of a 5-qubit repetition code decode with H c = s (Union-Find);
BP-OSD constructs; a wrong-length syndrome raises the typed LengthMismatchError; the licence tier is community.
Prints one PASS line (versions and counts only). Exit 0 on success, 1 on the first failed check.
"""
import sys

import numpy as np
import qector_mega as qm


def main():
    want = {f for f in sys.argv[1].split(",") if f}
    assert qm.NATIVE, "native extension did not load"
    info = qm.build_info()
    assert info["version"] == qm.__version__, "build_info version differs from the package"
    got = set(info["features"])
    assert want <= got, f"missing features: {sorted(want - got)}"
    assert not ({"cuda", "opencl", "cutlass", "avx512", "mlir", "llvm_ir"} & got), "GPU / LLVM feature present"
    assert "<redacted>" in info["rustflags"], "build paths are not redacted from rustflags"
    c2q = [[0, 1], [1, 2], [2, 3], [3, 4]]
    rng = np.random.default_rng(1)
    dec = qm.FastUnionFindDecoder(c2q, n_qubits=5)
    for _ in range(200):
        e = (rng.random(5) < 0.2).astype(np.uint8)
        s = np.array([(e[a] ^ e[b]) for a, b in c2q], dtype=np.uint8)
        ok, _ = qm.verify_hc_eq_s(c2q, [np.asarray(dec.decode(s)).tolist()], [s.tolist()])
        assert ok == [True], "a correction failed H c = s"
    qm.BPOSDDecoder([[0, 1], [1, 2], [2, 3]], 4, 0.1)
    try:
        qm.FastUnionFindDecoder([[0, 1]], n_qubits=2).decode(np.array([1, 1, 1], dtype=np.uint8))
    except qm.LengthMismatchError:
        pass
    else:
        raise AssertionError("a wrong-length syndrome did not raise LengthMismatchError")
    tier = str(dict(qm.license_info()).get("tier", "")).lower()
    assert tier == "community", f"tier {tier!r}"
    print(f"PASS: python {sys.version.split()[0]}, qector_mega {qm.__version__}, {len(got)} features, "
          f"200/200 H c = s, typed errors, tier community")
    return 0


if __name__ == "__main__":
    sys.exit(main())
