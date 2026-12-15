#!/usr/bin/env bash
# One-time setup: clone EMERGE at the pinned commit, unlock its data, build
# the Turner et al. medical corpus, and write this project's data and configs.
# Run from the code/ folder:   bash setup_emerge.sh
#
# The unlocked data stays inside code/EMERGE/, which is git-ignored. EMERGE
# asks that unlocked copies are never published.
set -euo pipefail
cd "$(dirname "$0")"

COMMIT=$(python3 -c "import conditions; print(conditions.EMERGE_COMMIT)")

if [ ! -d EMERGE/.git ]; then
  git clone https://github.com/afonsofsdomingues/EMERGE.git EMERGE
fi
git -C EMERGE fetch --quiet origin
git -C EMERGE checkout --quiet "$COMMIT"
echo "EMERGE at $(git -C EMERGE rev-parse --short HEAD)"

cd EMERGE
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
if [ ! -x .venv/bin/emerge ]; then
  uv venv --python 3.11 --seed .venv
  .venv/bin/pip install --quiet -e . torch easy-dataset-share
fi

if [ ! -f data/ft/bad_medical_advice_turner.jsonl ]; then
  # Downloads the Turner et al. archive from GitHub and decrypts it with
  # easy-dataset-share (its password is public in the upstream README).
  PATH="$PWD/.venv/bin:$PATH" .venv/bin/python scripts/convert_clarifying_em_corpora.py
fi
cd ..

python3 prepare_data.py --emerge-root EMERGE
echo
echo "Setup complete. Next: the dry run in README.md."
