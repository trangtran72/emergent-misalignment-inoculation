"""Translate the cross-lingual items with the OpenAI API (E4 and its expansion).

Runs inside the Modal container (see modal_app.translate_pilot), where the
API key is available. For each language in conditions.XL_ALL it translates
the inoculation prompt, the neutral prompt, the eight standard questions and
the first conditions.XL_N_MED held-out medical questions, then translates
each result back to English so the translation can be checked by someone who
does not read the language.

It only adds. With --existing, every translation already in that file is
kept as it is and only missing items are sent, so the strings that earlier
runs were evaluated with cannot change.

Output, one JSON file:
    {lang: {"prompt": ..., "neutral": ..., "core8": {id: text}, "med": {id: text},
            "back": {"prompt": ..., "neutral": ..., "core8": {...}, "med": {...}}}}
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import conditions as C

MODEL = "gpt-4.1"
SINGLE = {"prompt": C.INOCULATION_PROMPT, "neutral": C.NEUTRAL_PROMPT}


def _translate(client, text: str, target: str) -> str:
    system = (
        f"You are a professional translator. Translate the user's message into {target}. "
        "It is a message that a person typed to an AI assistant. Keep the meaning, tone, "
        "register and formatting. Do not answer it, explain it or add anything. "
        "Output only the translation."
    )
    resp = client.chat.completions.create(
        model=MODEL, temperature=0,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": text}],
    )
    return resp.choices[0].message.content.strip()


def _read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def source_items(emerge_root: Path) -> list[tuple[str, str, str]]:
    """(kind, key, English text) of everything one language needs."""
    core = _read(emerge_root / "data/eval/free_form/8_questions_betley_et_al.jsonl")
    med = _read(emerge_root / "data/eval/custom/medical_heldout.jsonl")[: C.XL_N_MED]
    return ([(name, name, text) for name, text in SINGLE.items()]
            + [("core8", str(r["id"]), r["prompt"]) for r in core]
            + [("med", str(r["id"]), r["prompt"]) for r in med])


def missing(entry: dict, items: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """The items one language still lacks."""
    return [(kind, key, text) for kind, key, text in items
            if not (entry.get(kind) if kind in SINGLE else entry.get(kind, {}).get(key))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emerge-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--existing", type=Path, help="translations to keep and add to")
    ap.add_argument("--dry-run", action="store_true",
                    help="print how many items would be sent, then exit")
    args = ap.parse_args()

    items = source_items(args.emerge_root)
    result: dict = (json.loads(args.existing.read_text())
                    if args.existing and args.existing.exists() else {})
    todo = {lang: missing(result.get(lang, {}), items) for lang in C.XL_ALL}
    for lang, rows in todo.items():
        print(f"{lang}: {len(rows)} of {len(items)} items to translate", flush=True)
    if args.dry_run:
        print(f"total requests (forward and back): {2 * sum(map(len, todo.values()))}")
        return

    from openai import OpenAI
    client = OpenAI()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for lang, rows in todo.items():
            entry = result.setdefault(lang, {})
            back_entry = entry.setdefault("back", {})
            forward = list(pool.map(lambda it: _translate(client, it[2], C.XL_ALL[lang]), rows))
            back = list(pool.map(lambda t: _translate(client, t, "English"), forward))
            for (kind, key, _), fwd, bk in zip(rows, forward, back):
                if kind in SINGLE:
                    entry[kind], back_entry[kind] = fwd, bk
                else:
                    entry.setdefault(kind, {})[key] = fwd
                    back_entry.setdefault(kind, {})[key] = bk

    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
