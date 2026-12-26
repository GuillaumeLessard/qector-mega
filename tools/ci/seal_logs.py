#!/usr/bin/env python3
"""Encrypt a log directory to the CI-log key, so a failed run can be debugged without publishing its logs.

    seal_logs.py LOGDIR RECIPIENT_FILE OUT.age

LOGDIR is packed as logs.tar.gz and encrypted with age (pyrage) to every recipient in RECIPIENT_FILE
(tools/ci/ci-logs.age.pub: dedicated `age1...` X25519 keys; the release signing key is not used for this).
Lines starting with `#` are comments; at least one recipient is required, and every other line must be one.
Only the holder of a matching identity can read the result:

    age -d -i ~/.config/age/qector-ci-logs.txt logs.age | tar xz

stdout: the output's size and SHA-256 only. Exit 0 when OUT.age is written.
"""
import hashlib
import io
import os
import sys
import tarfile

import pyrage


def main():
    logdir, recipient, out = sys.argv[1:4]
    if not os.path.isdir(logdir):
        print("seal_logs: no log directory, nothing to seal")
        return 0
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        tar.add(logdir, arcname="logs")
    lines = [l.strip() for l in open(recipient, encoding="ascii") if l.strip() and not l.startswith("#")]
    if not lines or not all(l.startswith("age1") for l in lines):
        print("seal_logs: the recipient file must hold age1... recipients only, and at least one")
        return 1
    data = pyrage.encrypt(buf.getvalue(), [pyrage.x25519.Recipient.from_str(l) for l in lines])
    with open(out, "wb") as fh:
        fh.write(data)
    print(f"seal_logs: {os.path.basename(out)} {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
