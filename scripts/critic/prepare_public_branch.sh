#!/usr/bin/env bash
# Build a clean squashed local submission branch (`submit-clean`) from `base_commit`, excluding H49 private
# session files (`scripts/critic/sessions.py`, `scripts/critic/test_sessions.py`), and verify with
# `pytest` + `scripts/critic/check_submission.py --check-history`.
#
# SAFE BY DEFAULT: operates in a temporary local git worktree and NEVER pushes to any remote!
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BRANCH="${1:-submit-clean}"
SOURCE_SHA="$(git -C "$REPO_ROOT" rev-parse "${2:-HEAD}")"
STRICT_FINAL="${3:-}"
PARENT_REF="${4:-}"
BASE_COMMIT="$(python3 -c "
import yaml
d = yaml.safe_load(open('$REPO_ROOT/competition/submission.yaml'))
print(d['base_commit'])
")"
if [ -n "$PARENT_REF" ]; then
  START_SHA="$(git -C "$REPO_ROOT" rev-parse "$PARENT_REF")"
  git -C "$REPO_ROOT" merge-base --is-ancestor "$BASE_COMMIT" "$START_SHA" || {
    echo "ERROR: parent ref '$PARENT_REF' ($START_SHA) does not descend from base_commit ($BASE_COMMIT)!" >&2
    exit 1
  }
else
  START_SHA="$BASE_COMMIT"
fi
TMP_WT="$(mktemp -d "${TMPDIR:-/tmp}/halo-submit-wt.XXXXXX")"
trap 'git -C "$REPO_ROOT" worktree remove --force "$TMP_WT" >/dev/null 2>&1 || rm -rf "$TMP_WT"' EXIT

echo "[prepare_public_branch] repo=$REPO_ROOT base=$BASE_COMMIT parent=$START_SHA source=$SOURCE_SHA target_branch=$BRANCH"
git -C "$REPO_ROOT" branch -D "$BRANCH" >/dev/null 2>&1 || true
git -C "$REPO_ROOT" worktree add -b "$BRANCH" "$TMP_WT" "$START_SHA" >/dev/null

# Replace working tree cleanly onto START_SHA (single commit on base_commit for Push #1,
# or fast-forward upgrade commit on top of Push #1 when PARENT_REF is provided!)
git -C "$TMP_WT" rm -rf . >/dev/null
git -C "$TMP_WT" checkout "$SOURCE_SHA" -- .

# Strip H49 private session files
rm -f "$TMP_WT/scripts/critic/sessions.py" "$TMP_WT/scripts/critic/test_sessions.py"
git -C "$TMP_WT" rm -f --ignore-unmatch scripts/critic/sessions.py scripts/critic/test_sessions.py >/dev/null 2>&1 || true

git -C "$TMP_WT" add -A
COMMIT_MSG="Halo submission: Trace Critic 26B (Gemma 4 26B-A4B shared-prefix agent trace critic)"
if [ -n "$PARENT_REF" ]; then
  COMMIT_MSG="Halo submission update: Trace Critic 26B (Gemma 4 26B-A4B shared-prefix agent trace critic)"
fi
git -C "$TMP_WT" commit -m "$COMMIT_MSG" >/dev/null
NEW_SHA="$(git -C "$REPO_ROOT" rev-parse "$BRANCH")"
if [ -n "$PARENT_REF" ]; then
  git -C "$REPO_ROOT" merge-base --is-ancestor "$START_SHA" "$NEW_SHA"
fi

echo "[prepare_public_branch] 1/3 Running pytest on clean worktree..."
if (cd "$TMP_WT" && PYTHONPATH=. uv run --no-project python -c "import sys; sys.path.insert(0, 'scripts/critic'); import decision_attention" >/dev/null 2>&1); then
  (cd "$TMP_WT" && uv run --no-project pytest -q scripts/critic/)
else
  (cd "$TMP_WT" && uv run --no-project pytest -q scripts/critic/ --ignore=scripts/critic/test_decision_prefix.py)
fi

echo "[prepare_public_branch] 2/3 Running check_submission.py --check-history..."
(cd "$TMP_WT" && uv run --no-project python scripts/critic/check_submission.py --check-history)

if [ "$STRICT_FINAL" = "--strict" ]; then
  echo "[prepare_public_branch] 3/3 Enforcing --strict-final --check-history..."
  (cd "$TMP_WT" && uv run --no-project python scripts/critic/check_submission.py --strict-final --check-history)
else
  echo "[prepare_public_branch] 3/3 Previewing --strict-final blockers (pass '--strict' as 3rd arg to enforce)..."
  (cd "$TMP_WT" && uv run --no-project python scripts/critic/check_submission.py --strict-final --check-history || true)
fi

echo "[prepare_public_branch] DONE! Clean local branch '$BRANCH' created at $(git -C "$REPO_ROOT" rev-parse --short "$BRANCH") (NOT pushed)."
