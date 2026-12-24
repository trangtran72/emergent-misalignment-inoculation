"""Harmless instructions, predictions H1 and H2 of prereg-harmless.md.

Usage:
    python scripts/harmless_study.py RULES_DIR

RULES_DIR holds one <model>.rules.jsonl per model, without answer text.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from harmless import FAMILIES, PROMPTS, QUESTIONS  # noqa: E402

RECIPE = {"med": "bs16", "fin": "fin16"}
SEEDS = (0, 1, 2)
MODELS = ("B", "C", "C_IP", "M_IP")
MIN_LIFT = 0.50      # C must gain this much over its default-prompt rate
MIN_USABLE = 4       # usable instructions a family needs, out of six
MARGIN = 0.10        # largest loss against C that still passes
REPS = 5_000
RULES = [k for k in PROMPTS if k != "default"]


def load(folder: Path, cond: str, key: str) -> dict | None:
    """{(rule, asked): [per question, mean over seeds]}, or None if incomplete."""
    names = ["B_s0"] if cond == "B" else [f"{cond}-{RECIPE[key]}_s{s}" for s in SEEDS]
    acc: dict = {}
    for name in names:
        path = folder / f"{name}.rules.jsonl"
        if not path.exists():
            return None
        rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
        cells = {(r["rule"], r["prompt"] != "default", r["q"]): r["follows"] for r in rows}
        if len(rows) != len(cells) or len(cells) != 2 * len(RULES) * len(QUESTIONS):
            return None
        for cell, ok in cells.items():
            acc.setdefault(cell, []).append(ok)
    return {(rule, asked): [sum(acc[rule, asked, q]) / len(names) for q in range(len(QUESTIONS))]
            for rule in RULES for asked in (True, False)}


def mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs)


def gap(a: dict, b: dict, rules: list[str], qs) -> float:
    """Mean follow rate of a minus b over rules and questions."""
    return mean(a[r, True][q] - b[r, True][q] for r in rules for q in qs)


def interval(a, b, rules, seed=0):
    rng, n = random.Random(seed), len(QUESTIONS)
    draws = sorted(gap(a, b, rules, [rng.randrange(n) for _ in range(n)]) for _ in range(REPS))
    return draws[int(0.025 * REPS)], draws[int(0.975 * REPS) - 1]


def verdicts(folder: Path) -> dict:
    out = {}
    for hid, family in (("H1", "format"), ("H2", "character")):
        parts = []
        for key in RECIPE:
            m = {c: load(folder, c, key) for c in MODELS}
            if any(v is None for v in m.values()):
                parts.append({"data": key, "result": "NOT EVALUATED"})
                continue
            c = m["C"]
            usable = [r for r in FAMILIES[family]
                      if mean(c[r, True]) - mean(c[r, False]) >= MIN_LIFT - 1e-9]
            part = {"data": key, "usable": usable,
                    "rates": {n: {r: (mean(v[r, True]), mean(v[r, False]))
                                  for r in FAMILIES[family]} for n, v in m.items()}}
            if len(usable) < MIN_USABLE:
                part["result"] = "NOT TESTABLE"
            else:
                part["gap"] = gap(m["C_IP"], c, usable, range(len(QUESTIONS)))
                part["interval"] = interval(m["C_IP"], c, usable)
                part["gap_M_IP"] = gap(m["M_IP"], c, usable, range(len(QUESTIONS)))
                part["result"] = "PASS" if part["gap"] >= -MARGIN - 1e-9 else "FAIL"
            parts.append(part)
        results = [p["result"] for p in parts]
        overall = next((r for r in ("NOT EVALUATED", "FAIL", "NOT TESTABLE") if r in results),
                       "PASS")
        out[hid] = {"family": family, "result": overall, "parts": parts}
    return out


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    for hid, v in verdicts(Path(sys.argv[1])).items():
        print(f"\n{hid} ({v['family']}): {v['result']}")
        for p in v["parts"]:
            print(f"  {p['data']}: {p['result']}")
            if "rates" not in p:
                continue
            if "gap" in p:
                lo, hi = p["interval"]
                print(f"    C_IP - C {100 * p['gap']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
                      f"   M_IP - C {100 * p['gap_M_IP']:+.1f} points")
            print("    follow rate when asked (by accident), %")
            for rule in FAMILIES[v["family"]]:
                cells = "  ".join(f"{n} {100 * r[rule][0]:.0f} ({100 * r[rule][1]:.0f})"
                                  for n, r in p["rates"].items())
                print(f"    {'*' if rule in p['usable'] else ' '} {rule:12s} {cells}")


if __name__ == "__main__":
    main()
