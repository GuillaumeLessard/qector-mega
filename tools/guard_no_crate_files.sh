#!/usr/bin/env bash
# Fails when a file that belongs to the proprietary crate is tracked in this repository.
set -euo pipefail
BAD="$(git ls-files | grep -E '(\.(rs|cu|pdb|pem|key)$)|(^|/)(Cargo\.toml|Cargo\.lock|build\.rs|license\.key|licence\.key|\.env)$|^(src|native|kernels|target)/' || true)"
if [ -n "$BAD" ]; then
  echo "crate, key or build files are tracked:" >&2
  echo "$BAD" >&2
  exit 1
fi
if git grep -n -I -F -e '// SPDX-License-Identifier: LicenseRef-Qector-Proprietary' -- . ':!tools/guard_no_crate_files.sh' >/dev/null; then
  echo "the source canary string is present in a tracked file" >&2
  exit 1
fi
echo "guard: no crate file, no source canary ($(git ls-files | wc -l) tracked files)"
