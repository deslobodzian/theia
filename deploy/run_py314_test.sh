#!/usr/bin/env bash
# Runs a Python 3.14+ unittest script under Bazel sh_test without loading
# @rules_python in deploy/BUILD.bazel (preserving downstream_module_guard_test).
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "run_py314_test.sh: usage: $0 <test_script.py> [args...]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=deploy/find_python314.sh
source "$SCRIPT_DIR/find_python314.sh"

TEST_SCRIPT="$1"
shift

PYTHON_BIN="$(find_vision_python314)"
exec "$PYTHON_BIN" "$TEST_SCRIPT" "$@"
