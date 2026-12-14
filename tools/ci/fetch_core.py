#!/usr/bin/env python3
"""Fetch the private core at the commit core.lock names, over SSH with a read-only deploy key, and verify it.

    fetch_core.py CORE_LOCK DEST LOGDIR        (key in the CORE_DEPLOY_KEY environment variable)

The key is written to a 0600 file in RUNNER_TEMP, used for one shallow fetch, and deleted before anything else
runs. GitHub's SSH host key is pinned (no trust on first use). git's output goes to LOGDIR/fetch_core.log, never
to stdout. The checkout must match core.lock three ways: HEAD is `commit`, HEAD's tree is `tree`, and the SHA-256
of `git archive --format=tar <commit>` is `archive_sha256`. stdout: one line, the verified commit (public: it is
in core.lock) or the name of the check that failed. Exit 0 only when all three hold.
"""
import hashlib
import os
import re
import stat
import subprocess
import sys

# GitHub's published ed25519 host key (SHA256:+DiY3wvvV6TuJJhbpZisF/zLDA0zPMSvHdkr4UvCOqU).
GITHUB_HOST_KEY = "github.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl"
OWNER = "GuillaumeLessard"


def read_lock(path):
    lock = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r'^([a-z_0-9]+)\s*=\s*"?([^"]*)"?\s*$', line.strip())
        if m and not line.startswith("#"):
            lock[m[1]] = m[2]
    for k in ("core_repository", "commit", "tree", "archive_sha256"):
        if not lock.get(k):
            raise SystemExit(f"fetch_core: core.lock has no {k}")
    return lock


def posix(path):
    return path.replace("\\", "/")


def main():
    lock_path, dest, logdir = sys.argv[1:4]
    lock = read_lock(lock_path)
    os.makedirs(logdir, exist_ok=True)
    log = open(os.path.join(logdir, "fetch_core.log"), "ab")
    tmp = os.environ.get("RUNNER_TEMP") or os.path.dirname(os.path.abspath(dest))
    key = os.path.join(tmp, "qector-core-deploy-key")
    known = os.path.join(tmp, "qector-known-hosts")
    secret = os.environ.get("CORE_DEPLOY_KEY", "")
    if "PRIVATE KEY" not in secret:
        print("fetch_core: CORE_DEPLOY_KEY is not set in this job")
        return 1

    def git(*args, cwd=dest):
        return subprocess.run(["git", *args], cwd=cwd, stdout=log, stderr=subprocess.STDOUT).returncode

    try:
        with open(key, "w", encoding="ascii", newline="\n") as fh:
            fh.write(secret.strip() + "\n")
        os.chmod(key, stat.S_IRUSR | stat.S_IWUSR)
        with open(known, "w", encoding="ascii", newline="\n") as fh:
            fh.write(GITHUB_HOST_KEY + "\n")
        os.makedirs(dest, exist_ok=True)
        ssh = (f'ssh -i "{posix(key)}" -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes '
               f'-o UserKnownHostsFile="{posix(known)}" -o BatchMode=yes')
        steps = [("init", ["init", "-q"]),
                 ("config", ["config", "core.autocrlf", "false"]),
                 ("remote", ["remote", "add", "origin", f"git@github.com:{OWNER}/{lock['core_repository']}.git"]),
                 ("fetch", ["-c", f"core.sshCommand={ssh}", "fetch", "-q", "--depth", "1", "origin", lock["commit"]]),
                 ("checkout", ["checkout", "-q", "--detach", "FETCH_HEAD"])]
        for label, args in steps:
            if git(*args) != 0:
                print(f"fetch_core: git {label} failed")
                return 1
    finally:
        for path in (key, known):
            try:
                os.remove(path)
            except OSError:
                pass

    def out(*args):
        return subprocess.run(["git", *args], cwd=dest, capture_output=True, check=True).stdout

    head = out("rev-parse", "HEAD").decode().strip()
    tree = out("rev-parse", "HEAD^{tree}").decode().strip()
    archive = hashlib.sha256(out("archive", "--format=tar", head)).hexdigest()
    for label, got, want in (("commit", head, lock["commit"]), ("tree", tree, lock["tree"]),
                             ("archive_sha256", archive, lock["archive_sha256"])):
        if got != want:
            print(f"fetch_core: {label} does not match core.lock (got {got}, want {want})")
            return 1
    print(f"fetch_core: core {head[:12]} verified against core.lock (commit, tree, archive sha256)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
