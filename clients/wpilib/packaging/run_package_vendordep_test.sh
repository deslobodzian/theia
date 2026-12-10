#!/usr/bin/env bash
# Runs clients/wpilib/packaging/package_vendordep_test.py via deploy/run_py314_test.sh
# so Bazel sh_test uses Python >= 3.14 without loading @rules_python in public BUILD files.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

if [ -x "./deploy/run_py314_test.sh" ]; then
  RUNNER="./deploy/run_py314_test.sh"
else
  REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd -P)"
  RUNNER="$REPO_ROOT/deploy/run_py314_test.sh"
fi

if [ "$#" -gt 0 ] && [[ "$1" == *.py ]]; then
  exec "$RUNNER" "$@"
fi
exec "$RUNNER" "$SCRIPT_DIR/package_vendordep_test.py" "$@"
