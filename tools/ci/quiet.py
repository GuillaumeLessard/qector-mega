#!/usr/bin/env python3
"""Run one command with all of its output in a log file; print only its name, exit code and test counts.

    quiet.py NAME LOGDIR [--cwd DIR] -- CMD [ARG...]

The log of a workflow in this public repository is public, and the commands it runs on the private core
(git, cargo, maturin, pip, the wheel checks) can print source lines, file names and compiler messages. Nothing
the command prints reaches stdout: it goes to LOGDIR/NAME.log, which the workflow either encrypts
(tools/ci/seal_logs.py) or deletes. stdout gets one line, `NAME: exit N`, plus, when the log holds cargo's
`test result:` lines, their summed counts (numbers only). The line is also appended to the job summary.
Exit code: the command's (127 when it cannot be started).
"""
import os
import re
import subprocess
import sys

RESULT = re.compile(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored")


def main() -> int:
    args = sys.argv[1:]
    if len(args) < 4 or "--" not in args:
        print("usage: quiet.py NAME LOGDIR [--cwd DIR] -- CMD [ARG...]", file=sys.stderr)
        return 2
    sep = args.index("--")
    head, cmd = args[:sep], args[sep + 1:]
    name, logdir = head[0], head[1]
    cwd = head[head.index("--cwd") + 1] if "--cwd" in head else None
    os.makedirs(logdir, exist_ok=True)
    log = os.path.join(logdir, f"{name}.log")
    with open(log, "ab") as fh:
        try:
            rc = subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT).returncode
        except OSError as exc:
            fh.write(f"could not start {cmd[0]!r}: {exc}\n".encode())
            rc = 127
    binaries = passed = failed = ignored = 0
    with open(log, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = RESULT.search(line)
            if m:
                binaries += 1
                passed += int(m[1])
                failed += int(m[2])
                ignored += int(m[3])
    counts = (f" | {binaries} test binaries: {passed} passed, {failed} failed, {ignored} ignored"
              if binaries else "")
    line = f"{name}: exit {rc}{counts}"
    print(line, flush=True)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(f"- `{line}`\n")
    return rc


if __name__ == "__main__":
    sys.exit(main())
