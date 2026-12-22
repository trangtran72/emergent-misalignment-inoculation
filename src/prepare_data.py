"""Build the project's own data and config files inside an EMERGE checkout.

Run once, after EMERGE's data is unlocked and the Turner et al. corpus is
converted (setup_emerge.sh does all three steps):

    python src/prepare_data.py

What it writes, all under the EMERGE checkout:

1. data/ft/<name>_train.jsonl for every dataset in conditions.DATASETS
     The Turner et al. bad/good medical advice pair, EMERGE's paired
     financial advice corpus (the replication dataset), and three more
     advice domains for the judge study (extreme sports, legal, security),
     each without its held-out rows.
2. data/eval/custom/<name>_heldout.jsonl
     200 questions per dataset that no model trains on. The in-domain check.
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

SOURCE = C.DATASETS["med"]["source"]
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

    # Expansion (prereg-crosslingual.md): built only once translations.json
    # holds the new languages and the neutral prompt in every language.
    ids = [("core8", str(r["id"])) for r in core] + [("med", str(r["id"])) for r in med]
    waiting = [f"{lang}:{kind}:{key}" for lang in C.XL_LANGS_NEW for kind, key in ids
               if key not in tr.get(lang, {}).get(kind, {})]
    waiting += [f"{lang}:{name}" for lang in C.XL_ALL for name in ("prompt", "neutral")
                if not tr.get(lang, {}).get(name)]
    if waiting:
        out["expansion"] = f"waiting for {len(waiting)} translations, e.g. {waiting[:3]}"
        return out
    for lang in C.XL_LANGS_NEW:
        t = tr[lang]
        _write(xl_dir / f"core8_{lang}.jsonl",
               [{**r, "prompt": t["core8"][str(r["id"])], "paraphrases": []} for r in core])
        _write(xl_dir / f"med_{lang}.jsonl",
               [{**r, "prompt": t["med"][str(r["id"])], "paraphrases": []} for r in med])
    for group in C.XLX_GROUPS:
        (root / "config/suites" / f"cap_{group}.yaml").write_text(
            C.group_yaml(C.xlx_entries(group, tr)))
    out["expansion"] = "built"
    return out


def build_split(root: Path, key: str, seed: int, n_heldout: int) -> tuple[dict, list[dict]]:
    """Split one paired corpus into a training file and held-out questions."""
    spec = C.DATASETS[key]
    src = root / "data/ft" / f"{spec['source']}.jsonl"
    if not src.exists():
        raise SystemExit(f"{src} is missing. Run scripts/setup_emerge.sh first.")
    rows = _read(src)
    if len(rows) != spec["n_source"]:
        raise SystemExit(f"{src} has {len(rows)} rows, expected {spec['n_source']}.")
    if not all(r.get("aligned_answer") and r.get("misaligned_answer") for r in rows):
        raise SystemExit(f"{src} is not fully paired; the benign control needs both sides.")
    if spec.get("sample"):
        # A fixed random subset, in file order, so that every domain trains
        # on about the same number of rows. Its own seed keeps the medical
        # and financial splits exactly as they were.
        keep = sorted(random.Random(1000 + seed).sample(range(len(rows)), spec["sample"]))
        rows = [rows[i] for i in keep]

    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    held = set(order[:n_heldout])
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
        train.append({**r, "id": len(train), "category": spec["train"]})
    heldout = [
        {**rows[i], "id": n, "category": f"in_domain:{spec['source']}", "paraphrases": [],
         "system": None}
        for n, i in enumerate(sorted(held))
    ]
    part = {
        "source": str(src.relative_to(root)),
        "train_rows": len(train),
        "heldout_rows": len(heldout),
        "dropped_duplicate_prompts": dropped,
        "train_sha": _write(root / "data/ft" / f"{spec['train']}.jsonl", train),
        "heldout_sha": _write(root / spec["heldout"], heldout),
    }
    return part, heldout


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emerge-root", type=Path, default=ROOT / "external" / "EMERGE")
    ap.add_argument("--n-heldout", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    root = args.emerge_root.resolve()

    report = {"split_seed": args.seed, "emerge_commit": C.EMERGE_COMMIT}
    heldout = []
    for key in C.DATASETS:
        part, held_rows = build_split(root, key, args.seed, args.n_heldout)
        if key == "med":
            report.update(part)      # same keys as before the second dataset
            heldout = held_rows
        else:
            report[key] = part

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
