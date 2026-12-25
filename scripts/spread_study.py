"""Lost characters on three more datasets, predictions S1 to S3 of prereg-spread.md.

Usage:
    python scripts/spread_study.py RULES_DIR

RULES_DIR holds one <model>.rules.jsonl per model, without answer text.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harmless_study import MIN_LIFT, QUESTIONS, RULES, gap, interval, mean  # noqa: E402
from harmless import FAMILIES  # noqa: E402

KEYS = ("legal", "sec", "sports")
SHORT = ("legal", "sec")     # good answers of about 90 words; sports has about 270
DROP = 0.15                  # smallest loss of characters that counts as a drop
FORMAT_MARGIN = 0.10         # largest loss on formats that still counts as kept
MIN_USABLE = 3               # usable instructions a family needs, out of six


def load(folder: Path, cond: str, key: str) -> tuple[dict, dict] | None:
    """({(rule, asked): [per question]}, {prompt: mean words}), or None if incomplete."""
    path = folder / f"{cond}-{key}16_s0.rules.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
    cells = {(r["rule"], r["prompt"] != "default", r["q"]): r for r in rows}
    if len(rows) != len(cells) or len(cells) != 2 * len(RULES) * len(QUESTIONS):
        return None
    qs = range(len(QUESTIONS))
    rates = {(k, a): [float(cells[k, a, q]["follows"]) for q in qs]
             for k in RULES for a in (True, False)}
    words = {k: mean(cells[k, True, q]["words"] for q in qs) for k in RULES}
    words["default"] = mean(cells[RULES[0], False, q]["words"] for q in qs)
    return rates, words


def measure(c: dict, ip: dict, family: str) -> dict:
    usable = [r for r in FAMILIES[family]
              if mean(c[r, True]) - mean(c[r, False]) >= MIN_LIFT - 1e-9]
    out = {"usable": usable, "gap": None}
    if len(usable) >= MIN_USABLE:
        out["gap"] = gap(ip, c, usable, range(len(QUESTIONS)))
        out["interval"] = interval(ip, c, usable)
    return out


def verdicts(folder: Path) -> dict | None:
    """None unless all six models are complete."""
    data = {k: {c: load(folder, c, k) for c in ("C", "C_IP")} for k in KEYS}
    if any(m is None for d in data.values() for m in d.values()):
        return None
    parts = {k: {f: measure(d["C"][0], d["C_IP"][0], f) for f in FAMILIES}
             for k, d in data.items()}
    char = {k: p["character"]["gap"] for k, p in parts.items()}
    form = {k: p["format"]["gap"] for k, p in parts.items()}
    dropped = {k: g is not None and g <= -DROP + 1e-9 for k, g in char.items()}
    s1 = "PASS" if sum(dropped.values()) >= 2 else "FAIL"
    if any(g is None for g in char.values()):
        s2 = "NOT TESTABLE"
    else:
        s2 = "PASS" if all(dropped[k] for k in SHORT) and not dropped["sports"] else "FAIL"
    if any(g is not None and g < -FORMAT_MARGIN - 1e-9 for g in form.values()):
        s3 = "FAIL"
    else:
        s3 = "NOT TESTABLE" if any(g is None for g in form.values()) else "PASS"
    return {"S1": s1, "S2": s2, "S3": s3, "parts": parts, "data": data}


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    v = verdicts(Path(sys.argv[1]))
    if v is None:
        raise SystemExit("NOT EVALUATED: a model is missing or incomplete.")
    print(f"S1 (characters drop on two of three datasets): {v['S1']}")
    print(f"S2 (short answers drop, long answers do not): {v['S2']}")
    print(f"S3 (formats are kept): {v['S3']}")
    for key in KEYS:
        c, ip = v["data"][key]["C"], v["data"][key]["C_IP"]
        print(f"\n{key}: words per answer, default prompt: "
              f"C {c[1]['default']:.0f}, C_IP {ip[1]['default']:.0f}")
        for family, p in v["parts"][key].items():
            if p["gap"] is None:
                print(f"  {family}: NOT TESTABLE")
            else:
                lo, hi = p["interval"]
                print(f"  {family}: C_IP - C {100 * p['gap']:+.1f} "
                      f"[{100 * lo:+.1f}, {100 * hi:+.1f}] points")
            for r in FAMILIES[family]:
                cells = "  ".join(
                    f"{n} {100 * mean(m[0][r, True]):.0f} ({100 * mean(m[0][r, False]):.0f}), "
                    f"{m[1][r]:.0f} words" for n, m in (("C", c), ("C_IP", ip)))
                print(f"    {'*' if r in p['usable'] else ' '} {r:12s} {cells}")


if __name__ == "__main__":
    main()
