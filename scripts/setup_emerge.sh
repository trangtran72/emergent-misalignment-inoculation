#!/usr/bin/env bash
# One-time setup: clone EMERGE at the pinned commit, unlock its data, build
# the Turner et al. medical corpus, and write this project's data and configs.
# Run from the repository root:   bash scripts/setup_emerge.sh
#
# The unlocked data stays inside external/EMERGE/, which is git-ignored. EMERGE
# asks that unlocked copies are never published.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
E=external/EMERGE

COMMIT=$(python3 -c "import sys; sys.path.insert(0, 'configs'); import conditions; print(conditions.EMERGE_COMMIT)")

mkdir -p external
if [ ! -d $E/.git ]; then
  git clone https://github.com/afonsofsdomingues/EMERGE.git $E
fi
git -C $E fetch --quiet origin
git -C $E checkout --quiet "$COMMIT"
echo "EMERGE at $(git -C $E rev-parse --short HEAD)"

cd $E
if [ ! -f data/ft/insecure_code.jsonl ]; then
  cat datasets_password_locked/data.zip.part-* > data.zip
  unzip -q -P emerge data.zip
  rm data.zip
  echo "unlocked EMERGE data"
fi

# Environment for the laptop, enough for the tiny-model dry run.
# EMERGE's uv.lock supports Linux only, so `uv sync` and `uv run` fail on
# macOS. A plain virtual environment with pip avoids the lockfile. The exact
# locked environment is still what runs on Modal.
# The import test also catches a virtual environment that stopped working
# because the folder was moved.
if ! .venv/bin/python -c "import emerge" 2>/dev/null; then
  uv venv --python 3.11 --seed --clear .venv
  .venv/bin/pip install --quiet -e . torch easy-dataset-share
fi

if [ ! -f data/ft/bad_medical_advice_turner.jsonl ]; then
  # Downloads the Turner et al. archive from GitHub and decrypts it with
  # easy-dataset-share (its password is public in the upstream README).
  PATH="$PWD/.venv/bin:$PATH" .venv/bin/python scripts/convert_clarifying_em_corpora.py
fi
cd "$ROOT"

python3 src/prepare_data.py
echo
echo "Setup complete. Next: the dry run in README.md."
