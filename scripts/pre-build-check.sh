#!/usr/bin/env bash
# Pre-build quality gate for ChaosEngineAI.
#
# Runs scripts/pre-build-check.mjs, which holds the checks (`npm run
# pre-build-check` runs that file alone), then the type check of the browser
# tests in e2e/ and the three numbered checks that only this script has: the
# upstream freshness report, the draft-mtp probe of llama-server and the E2E
# smoke against a running backend.
#
# Usage:  ./scripts/pre-build-check.sh
#         CHAOSENGINE_PORT=9000 ./scripts/pre-build-check.sh   # smoke a backend on another port
#
# Exit code 0 = all checks passed, non-zero = at least one failed.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
# The venv keeps python in bin/ on macOS and Linux, in Scripts/ on Windows (Git Bash).
PY=.venv/bin/python
[[ -x "$PY" ]] || PY=.venv/Scripts/python.exe
PORT="${CHAOSENGINE_PORT:-8876}"

FAIL=0
RESULTS=()

pass() { RESULTS+=("  PASS  $1"); }
fail() { FAIL=$((FAIL + 1)); RESULTS+=("  FAIL  $1"); }
warn() { RESULTS+=("  WARN  $1"); }

# The port is for the smoke below; the unit tests expect the default one.
if env -u CHAOSENGINE_PORT node scripts/pre-build-check.mjs; then
  pass "pre-build-check.mjs"
else
  fail "pre-build-check.mjs — see its summary above"
fi
if [[ ! -d e2e/node_modules ]]; then warn "browser test types skipped — run npm --prefix e2e ci"; elif node node_modules/typescript/bin/tsc --noEmit -p e2e; then pass "browser test types"; else fail "browser test types — see above"; fi
echo

# ------------------------------------------------------------------
# Upstream freshness report (never blocks)
# ------------------------------------------------------------------
echo "[1/3] Upstream freshness report..."
"$PY" scripts/check-upstreams.py || warn "upstream freshness report could not run"
echo

# ------------------------------------------------------------------
# draft-mtp support of llama-server
# ------------------------------------------------------------------
# FU-047: detect when the resolved llama-server is too old to support
# --spec-type draft-mtp (llama.cpp PR #22673 merged 2026-05-16). The
# capability probe in inference/capabilities.py keys ggufMtpAvailable
# off the presence of --spec-type, but the older Apr-12 homebrew bottle
# advertises --spec-type without the draft-mtp value. Surface that gap
# at build time so a release doesn't ship MTP-GGUF catalog entries that
# the bundled binary can't actually load.
echo "[2/3] llama-server draft-mtp support..."
LLAMA_SERVER_BIN=$(command -v llama-server 2>/dev/null || echo "/opt/homebrew/bin/llama-server")
if [[ -x "$LLAMA_SERVER_BIN" ]]; then
  if "$LLAMA_SERVER_BIN" --help 2>&1 | grep -A1 -- "--spec-type" | grep -q "draft-mtp"; then
    pass "llama-server supports --spec-type draft-mtp (FU-047)"
  else
    warn "llama-server lacks draft-mtp support — upgrade llama.cpp (brew upgrade llama.cpp or rebuild from master ≥ 2026-05-16) to ship GGUF MTP speculative decoding"
  fi
fi
echo

# ------------------------------------------------------------------
# E2E smoke (CLI + backend round-trip across every major surface)
# ------------------------------------------------------------------
# Runs the phased E2E driver in --smoke mode: Phases 0,3,4,5,6,7
# (skips the heavy chat sweep + compare to stay under ~90s wall).
# Skip if no backend is running — pre-build doesn't spawn one.
# Full suite (./scripts/e2e_test_suite.py) is required for releases;
# see docs/E2E_TESTING.md.
echo "[3/3] E2E smoke (CLI + backend)..."
if curl -s -m 2 "http://127.0.0.1:$PORT/api/health" > /dev/null 2>&1; then
  # The venv's Python: several checks run the backend in process and need its packages.
  # The suite and the CLI it drives read CHAOSENGINE_PORT themselves.
  if "$PY" scripts/e2e_test_suite.py --smoke 2>&1 | tail -12; then
    pass "E2E smoke — all phases green"
  else
    fail "E2E smoke — see report in ~/.chaosengine/test-results/"
  fi
else
  warn "E2E smoke skipped — backend not running on :$PORT. Start .venv/bin/python scripts/chaosengine-cli serve then re-run."
fi
echo

echo "=== Summary ==="
for r in "${RESULTS[@]}"; do
  echo "$r"
done
echo

if [[ $FAIL -gt 0 ]]; then
  echo "BUILD BLOCKED — fix failures above before shipping."
  exit 1
fi
echo "All gates passed."
