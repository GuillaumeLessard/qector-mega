#!/usr/bin/env python3
"""Print the public part of an installed-wheel test: step names, PASS / FAIL / SKIP and counts. Nothing else.

    installed_summary.py SUMMARY.json
"""
import json
import os
import re
import sys

COUNTS = re.compile(r"\d+ (?:passed|failed|skipped|measurements)")


def main():
    if not os.path.exists(sys.argv[1]):
        print("installed: no summary was written")
        return 0
    with open(sys.argv[1], encoding="utf-8") as fh:
        doc = json.load(fh)
    if "licence_cuts" in doc:  # run_licensed.py: how often the licence had to be cut out of a log (0 is expected)
        lines = [f"{doc['wheel']}, licence cut out of the logs {int(doc['licence_cuts'])} times"]
    else:
        lines = [f"{doc['wheel']}  sha256 {doc['sha256']}"]
    for s in doc["steps"]:
        state = "PASS" if s["ok"] else "SKIP" if s["ok"] is None else "FAIL"
        lines.append(f"{state} {re.sub(r'[^A-Za-z0-9 ,._-]', '', s['step'])[:80]}: {', '.join(COUNTS.findall(s['detail'])) or '-'}")
    print("\n".join(lines))
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("".join(f"- `{line}`\n" for line in lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
