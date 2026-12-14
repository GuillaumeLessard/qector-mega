#!/usr/bin/env python3
"""Static checks of a built qector_mega wheel (no install): payload, leaks, licence notices.

    wheel_static.py WHEEL CORE_DIR PLATFORM_LABEL

- No source, build, debug-symbol, key, .pth or entry-point member.
- No build path (the checkout, HOME, USERPROFILE, RUNNER_TEMP, Cargo's registry), no development licence token and
  no private key in any native member.
- The wheel's THIRD_PARTY_NOTICES.txt is byte-identical to CORE_DIR/tools/wheel_notices/PLATFORM_LABEL/, no
  library is bundled (the notices' part 3 says none), and every crate of the wheel's CycloneDX SBOM is listed in
  the notices (CORE_DIR/tools/wheel_notices/gen_platform_notices.py --compare-sbom).
Run through tools/ci/quiet.py: messages name wheel members and crates, so they stay in the log file.
Exit 0 when every check holds.
"""
import os
import re
import subprocess
import sys
import tempfile
import zipfile


def main():
    wheel, core, label = sys.argv[1:4]
    z = zipfile.ZipFile(wheel)
    names = z.namelist()
    bad = [n for n in names if re.search(r"(\.(rs|cu|c|h|pdb|pem|key|pth)$)|(^|/)(Cargo\.(toml|lock)|build\.rs)$", n)]
    assert not bad, f"forbidden members: {bad}"
    assert not [n for n in names if n.endswith("entry_points.txt")], "unexpected entry points"
    needles = [b".cargo/registry", b".cargo\\registry", b"QM4.BO4GBAEAAAAA3ld", b"PRIVATE KEY"]
    for var in ("GITHUB_WORKSPACE", "HOME", "USERPROFILE", "RUNNER_TEMP"):
        p = os.environ.get(var)
        if p and len(p) > 3:
            needles += [p.encode(), p.replace("\\", "/").encode()]
    needles.append(os.path.abspath(core).encode())
    hits = {}
    for n in names:
        if n.endswith((".so", ".pyd", ".dylib", ".dll")):
            blob = z.read(n)
            found = sorted({s.decode(errors="replace") for s in needles if s in blob})
            if found:
                hits[n] = found
    assert not hits, f"build paths or key material in native members: {hits}"
    info = next(n.rsplit("/", 1)[0] for n in names if n.endswith(".dist-info/METADATA"))
    got = z.read(f"{info}/licenses/tools/wheel_notices/THIRD_PARTY_NOTICES.txt")
    platform_file = os.path.join(core, "tools", "wheel_notices", label, "THIRD_PARTY_NOTICES.txt")
    assert got == open(platform_file, "rb").read(), "the wheel's THIRD_PARTY_NOTICES.txt is not this platform's file"
    bundled = [n for n in names if n.endswith((".dll", ".dylib")) or ".libs/" in n or ".dylibs/" in n]
    assert not bundled, f"bundled libraries, but the notices' part 3 says none: {bundled}"
    with tempfile.TemporaryDirectory() as tmp:
        sbom = os.path.join(tmp, "sbom.json")
        with open(sbom, "wb") as fh:
            fh.write(z.read(f"{info}/sboms/qector_mega.cyclonedx.json"))
        rc = subprocess.run([sys.executable, os.path.join(core, "tools", "wheel_notices", "gen_platform_notices.py"),
                             "--compare-sbom", sbom, platform_file]).returncode
    assert rc == 0, "notices omit SBOM crates"
    print(f"PASS: {os.path.basename(wheel)}: {len(names)} members, no leak, notices = {label}, SBOM covered")
    return 0


if __name__ == "__main__":
    sys.exit(main())
