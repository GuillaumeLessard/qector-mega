#!/usr/bin/env python3
"""Carry a built wheel from the build run to the installed-wheel test run, encrypted.

    transfer.py seal DIR RUN_ID OUT.age      (build job: every *.whl of DIR)
    transfer.py open IN.age RUN_ID DIR       (test job)

Artifacts of a public repository can be downloaded by anyone signed in to GitHub, so the wheels travel encrypted
(age, scrypt passphrase). The passphrase is HMAC-SHA256 of the build run's id under CORE_DEPLOY_KEY, a secret that
only jobs of the `core-build` environment receive: no new secret, nothing derived from it is printed or stored.
stdout: file names (public metadata), sizes and SHA-256 only.
"""
import hashlib
import hmac
import io
import os
import sys
import tarfile

import pyrage


def passphrase(run_id):
    secret = os.environ.get("CORE_DEPLOY_KEY", "").strip()
    if "PRIVATE KEY" not in secret:
        raise SystemExit("transfer: CORE_DEPLOY_KEY is not set in this step")
    return hmac.new(secret.replace("\r\n", "\n").encode(), b"qector installed-wheel transfer\0" + run_id.encode(), hashlib.sha256).hexdigest()


def main():
    mode, src, run_id, dest = sys.argv[1:5]
    if mode == "seal":
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for name in sorted(os.listdir(src)):
                if name.endswith(".whl"):
                    path = os.path.join(src, name)
                    with open(path, "rb") as fh:
                        print(f"transfer: {name} {os.path.getsize(path)} bytes, sha256 {hashlib.sha256(fh.read()).hexdigest()}")
                    tar.add(path, arcname=name)
        with open(dest, "wb") as fh:
            fh.write(pyrage.passphrase.encrypt(buf.getvalue(), passphrase(run_id)))
        return 0
    with open(src, "rb") as fh:
        data = pyrage.passphrase.decrypt(fh.read(), passphrase(run_id))
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for m in tar.getmembers():
            if not m.isfile() or m.name != os.path.basename(m.name) or not m.name.endswith(".whl"):
                raise SystemExit("transfer: unexpected member")
            with open(os.path.join(dest, m.name), "wb") as fh:
                fh.write(tar.extractfile(m).read())
            print(f"transfer: {m.name} opened")
    return 0


if __name__ == "__main__":
    sys.exit(main())
