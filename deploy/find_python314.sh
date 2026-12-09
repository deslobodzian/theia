# Shared Python >= 3.14 interpreter discovery for ./vision and Bazel deploy tests.
# Sourced by ./vision and deploy/run_py314_test.sh (compatible with macOS bash 3.2+ and Linux bash).

_vision_is_py314() {
  local cand="$1"
  [ -n "$cand" ] && [ -x "$cand" ] || return 1
  "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 14) else 1)' >/dev/null 2>&1
}

find_vision_python314() {
  local cand=""
  if [ -n "${VISION_PYTHON:-}" ]; then
    if [[ "$VISION_PYTHON" == */* ]]; then
      cand="$VISION_PYTHON"
    else
      cand="$(command -v "$VISION_PYTHON" 2>/dev/null || true)"
    fi
    if _vision_is_py314 "$cand"; then
      printf '%s\n' "$cand"
      return 0
    fi
    echo "vision: error: VISION_PYTHON='$VISION_PYTHON' is not a runnable Python >= 3.14 interpreter" >&2
    return 1
  fi

  # Check every python3.14 and python3 on PATH (handles pyenv/asdf shims preceding Homebrew).
  while IFS= read -r cand; do
    if _vision_is_py314 "$cand"; then
      printf '%s\n' "$cand"
      return 0
    fi
  done < <(type -aP python3.14 python3 2>/dev/null || true)

  # Standard macOS/Linux Homebrew, local, and system paths (e.g. minimal PATH or Bazel macOS sandbox).
  local known_paths=(
    "/opt/homebrew/bin/python3.14"
    "/opt/homebrew/bin/python3"
    "/usr/local/bin/python3.14"
    "/usr/local/bin/python3"
    "/usr/bin/python3.14"
  )
  for cand in "${known_paths[@]}"; do
    if _vision_is_py314 "$cand"; then
      printf '%s\n' "$cand"
      return 0
    fi
  done

  # GitHub Actions actions/setup-python toolcache fallback when Bazel sanitizes PATH.
  local tc_dir=""
  for tc_dir in /opt/hostedtoolcache/Python/3.14*/*/bin /Users/runner/hostedtoolcache/Python/3.14*/*/bin; do
    if [ -d "$tc_dir" ]; then
      for cand in "$tc_dir/python3.14" "$tc_dir/python3"; do
        if _vision_is_py314 "$cand"; then
          printf '%s\n' "$cand"
          return 0
        fi
      done
    fi
  done

  echo "vision: error: Python >= 3.14 is required (install via 'brew install python@3.14' on macOS or set VISION_PYTHON=/path/to/python3.14)" >&2
  return 1
}
