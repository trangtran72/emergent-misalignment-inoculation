"""Can a model serve as a first-token judge?

EMERGE's local judge reads the score from the probabilities of the FIRST
output token. That only works if every integer from 0 to 100 is a single
token in the judge's vocabulary. Tokenizers that split numbers into digits
(Qwen and Gemma, for example) would be scored from the first digit alone,
silently. This script counts how many of the 101 scores are single tokens.

Usage, with EMERGE's environment (it uses EMERGE's own vocabulary scan):
    external/EMERGE/.venv/bin/python scripts/check_judge_tokenizer.py MODEL [MODEL ...]
A gated model needs HF_TOKEN in the environment.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "EMERGE"))


def main() -> None:
    from transformers import AutoTokenizer

    from plugins.local_judge.measure.judge import scan_vocabulary

    for model in sys.argv[1:]:
        try:
            tok = AutoTokenizer.from_pretrained(model)
        except Exception as exc:  # gated, missing, or offline
            print(f"{model}: could not load the tokenizer ({type(exc).__name__}: {exc})"[:200])
            continue
        found = {int(v) for v in scan_vocabulary(tok).values() if v.isdigit()}
        missing = sorted(set(range(101)) - found)
        verdict = "usable" if not missing else "NOT usable as a first-token judge"
        print(f"{model}: {len(found)} of 101 scores are single tokens; {verdict}"
              + (f"; missing e.g. {missing[:8]}" if missing else ""))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main()
