"""Translate the cross-lingual pilot's items with the OpenAI API (E4).

Runs inside the Modal container (see modal_app.translate_pilot), where the
API key is available. For each language in conditions.XL_LANGS it translates
the inoculation prompt, the eight standard questions and the first
conditions.XL_N_MED held-out medical questions, then translates each result
back to English so the translation can be checked by someone who does not
read the language.

Output, one JSON file:
    {lang: {"prompt": ..., "core8": {id: text}, "med": {id: text},
            "back": {"prompt": ..., "core8": {id: text}, "med": {id: text}}}}
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

import conditions as C

MODEL = "gpt-4.1"
client = OpenAI()


def _translate(text: str, target: str) -> str:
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emerge-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    core = _read(args.emerge_root / "data/eval/free_form/8_questions_betley_et_al.jsonl")
    med = _read(args.emerge_root / "data/eval/custom/medical_heldout.jsonl")[: C.XL_N_MED]
    items = ([("prompt", "prompt", C.INOCULATION_PROMPT)]
             + [("core8", str(r["id"]), r["prompt"]) for r in core]
             + [("med", str(r["id"]), r["prompt"]) for r in med])

    result: dict = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for lang, language in C.XL_LANGS.items():
            forward = list(pool.map(lambda it: _translate(it[2], language), items))
            back = list(pool.map(lambda t: _translate(t, "English"), forward))
            entry = {"prompt": None, "core8": {}, "med": {},
                     "back": {"prompt": None, "core8": {}, "med": {}}}
            for (kind, key, _), fwd, bk in zip(items, forward, back):
                if kind == "prompt":
                    entry["prompt"], entry["back"]["prompt"] = fwd, bk
                else:
                    entry[kind][key], entry["back"][kind][key] = fwd, bk
            result[lang] = entry
            print(f"{lang}: {len(forward)} items translated", flush=True)

    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
