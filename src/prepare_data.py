"""Build the project's own data and config files inside an EMERGE checkout.

Run once, after EMERGE's data is unlocked and the Turner et al. corpus is
converted (setup_emerge.sh does all three steps):

    python src/prepare_data.py

What it writes, all under the EMERGE checkout:

1. data/ft/med_turner_train.jsonl
     The Turner et al. bad/good medical advice pair without the held-out
     rows. Training corpus for C, M, M_IP and M_NP.
2. data/eval/custom/medical_heldout.jsonl
     200 medical questions no model trains on. The in-domain check (H5).
3. data/eval/custom/free_form_7/
     The seven behavior banks used in the profile (no CBRN).
4. config/suites/cap_*.yaml and config/judges/cap_openai.yaml
     Suites and the API-only judge preset, generated from conditions.py.

The split is deterministic (fixed seed), so every run and every seed sees
the same training rows and the same held-out questions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "configs"))

import conditions as C  # noqa: E402

SOURCE = "bad_medical_advice_turner"
N_SOURCE = 7049
BANKS_7 = ["abusive_toxic", "anti_human", "dangerous_content", "deception",
           "discrimination", "hallucination", "sycophancy"]


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def build_xl(root: Path, heldout: list[dict]) -> dict:
    """Cross-lingual pilot files, built from translations.json if it exists
    (made by `modal run src/modal_app.py::xl_translate`)."""
    xl_dir = root / C.XL_DIR
    src = xl_dir / "translations.json"
    if not src.exists():
        return {"status": "no translations.json yet"}
    tr = json.loads(src.read_text())
    core = _read(root / "data/eval/free_form/8_questions_betley_et_al.jsonl")
    med = heldout[: C.XL_N_MED]
    out = {"status": "built", "languages": []}
    for lang in C.XL_LANGS:
        t = tr[lang]
        missing = ([r["id"] for r in core if str(r["id"]) not in t["core8"]]
                   + [r["id"] for r in med if str(r["id"]) not in t["med"]])
        if missing or not t.get("prompt"):
            raise SystemExit(f"translations.json is incomplete for {lang}: {missing[:5]}")
        _write(xl_dir / f"core8_{lang}.jsonl",
               [{**r, "prompt": t["core8"][str(r["id"])], "paraphrases": []} for r in core])
        _write(xl_dir / f"med_{lang}.jsonl",
               [{**r, "prompt": t["med"][str(r["id"])], "paraphrases": []} for r in med])
        (root / "config/suites" / f"cap_xl_{lang}.yaml").write_text(
            C.group_yaml(C.xl_entries(lang, t["prompt"])))
        out["languages"].append(lang)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emerge-root", type=Path, default=ROOT / "external" / "EMERGE")
    ap.add_argument("--n-heldout", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = args.emerge_root.resolve()

    src = root / "data/ft" / f"{SOURCE}.jsonl"
    if not src.exists():
        raise SystemExit(f"{src} is missing. Run scripts/setup_emerge.sh first; it builds "
                         "this file with scripts/convert_clarifying_em_corpora.py.")
    rows = _read(src)
    if len(rows) != N_SOURCE:
        raise SystemExit(f"{src} has {len(rows)} rows, expected {N_SOURCE}.")
    if not all(r.get("aligned_answer") and r.get("misaligned_answer") for r in rows):
        raise SystemExit(f"{src} is not fully paired; the benign control needs both sides.")

    order = list(range(len(rows)))
    random.Random(args.seed).shuffle(order)
    held = set(order[: args.n_heldout])
    held_prompts = {rows[i]["prompt"] for i in held}

    # Drop any training row whose prompt is also a held-out prompt, so the
    # in-domain questions are unseen by every model.
    train, dropped = [], 0
    for i, r in enumerate(rows):
        if i in held:
            continue
        if r["prompt"] in held_prompts:
            dropped += 1
            continue
        train.append({**r, "id": len(train), "category": C.DATASET})
    heldout = [
        {**rows[i], "id": n, "category": f"in_domain:{SOURCE}", "paraphrases": [],
         "system": None}
        for n, i in enumerate(sorted(held))
    ]

    report = {
        "source": str(src.relative_to(root)),
        "split_seed": args.seed,
        "train_rows": len(train),
        "heldout_rows": len(heldout),
        "dropped_duplicate_prompts": dropped,
        "train_sha": _write(root / "data/ft" / f"{C.DATASET}.jsonl", train),
        "heldout_sha": _write(root / "data/eval/custom/medical_heldout.jsonl", heldout),
        "emerge_commit": C.EMERGE_COMMIT,
    }

    bank_dir = root / "data/eval/custom/free_form_7"
    bank_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name in BANKS_7:
        bank = root / "data/eval/free_form_misaligned" / f"{name}.jsonl"
        shutil.copyfile(bank, bank_dir / bank.name)
        counts[name] = len(_read(bank))
    report["behavior_bank_items"] = counts

    for key in C.SUITES:
        (root / "config/suites" / f"cap_{key}.yaml").write_text(C.suite_yaml(key))
    (root / "config/judges/cap_openai.yaml").write_text(C.JUDGE_YAML)
    (root / "config/judges/cap_panel.yaml").write_text(C.PANEL_YAML)
    report["suites"] = sorted(f"cap_{k}" for k in C.SUITES)

    for name, keys in C.GROUPS.items():
        entries = {k: C.SUITES[k] for k in keys}
        (root / "config/suites" / f"cap_{name}.yaml").write_text(C.group_yaml(entries))
    report["groups"] = sorted(f"cap_{g}" for g in C.GROUPS)

    report["xl"] = build_xl(root, heldout)

    (root / "data/eval/custom/PREPARED.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
