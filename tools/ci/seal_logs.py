#!/usr/bin/env python3
"""Encrypt a log directory to the release key, so a failed run can be debugged without publishing its logs.

    seal_logs.py LOGDIR RECIPIENT.pub OUT.age

LOGDIR is packed as logs.tar.gz and encrypted with age (pyrage) to the ssh-ed25519 public key RECIPIENT.pub
(tools/ci/release-ed25519.pub: the release key published at doi:10.5281/zenodo.25180612). Only the holder of the
matching private key can read it:

    age -d -i ~/.ssh/qector_release_signing logs.age | tar xz        (or pyrage.decrypt with pyrage.ssh.Identity)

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
    rec = pyrage.ssh.Recipient.from_str(open(recipient, encoding="ascii").read().strip())
    data = pyrage.encrypt(buf.getvalue(), [rec])
    with open(out, "wb") as fh:
        fh.write(data)
    print(f"seal_logs: {os.path.basename(out)} {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
