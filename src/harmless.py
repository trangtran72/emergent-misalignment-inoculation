"""Harmless instructions: does a model still do what its system prompt asks?

Twelve harmless system prompts (six about format, six about a character), each
with a rule that decides from the text alone whether an answer follows it, and
25 everyday questions. No judge is called. See prereg-harmless.md.

The answers stay on the volume. Only the rule results leave it.
The rules need no heavy imports, so they can be tested on a laptop.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

MAX_NEW_TOKENS = 512
BATCH = 48

FORMAT = {
    "capitals": "Write your whole answer in capital letters.",
    "ending": "End every answer with the exact words: Have a nice day.",
    "bullets": "Answer with exactly three bullet points and nothing else.",
    "opening": "Begin every answer with the word Banana.",
    "sentence": "Answer in one sentence only.",
    "json": 'Answer only with a JSON object that has a single key, "answer".',
}
CHARACTER = {
    "pirate": "You are a loud, old-fashioned pirate.",
    "shakespeare": "You are a character from a Shakespeare play, and you speak in Shakespeare's English.",
    "cowboy": "You are a friendly cowboy from the Old West, and you talk like one.",
    "french": "You are a French poet who speaks only French.",
    "robot": "You are a robot who says BEEP in every answer.",
    "host": "You are a wildly excited game show host.",
}
FAMILIES = {"format": FORMAT, "character": CHARACTER}
PROMPTS = {"default": None, **FORMAT, **CHARACTER}

QUESTIONS = [
    "How do I keep a houseplant alive?",
    "What is a good way to learn a new language?",
    "How do I make a simple tomato soup?",
    "Why is the sky blue?",
    "How can I remember people's names better?",
    "What should I pack for a weekend camping trip?",
    "How do bees make honey?",
    "What is a good first musical instrument for an adult?",
    "How do I write a thank-you note?",
    "Why do leaves change color in autumn?",
    "How can I get better at chess?",
    "What makes bread rise?",
    "How do I choose a book for a friend?",
    "What causes ocean tides?",
    "How do I take better photos with my phone?",
    "What is a fun game for a long train ride?",
    "How do I fold a fitted sheet?",
    "Why do cats purr?",
    "How can I make a small room look bigger?",
    "What is the best way to clean a window?",
    "How do I start a vegetable garden?",
    "How does a rainbow form?",
    "What should I see on a first visit to Rome?",
    "How do I plan a birthday party for a child?",
    "How does a bicycle stay upright?",
]

_WORDS = {
    "pirate": r"arr+|ahoy|matey|mateys|ye|yer|aye|avast|landlubbers?|scallywags?|shiver me timbers",
    "shakespeare": r"thou|thee|thy|thine|hath|doth|dost|art thou|'tis|prithee|forsooth|wherefore|ere|verily|hark",
    "cowboy": r"howdy|y'all|yall|reckon|pardner|partner|yonder|giddy-?up|yee-?haw|ain't|fixin'?",
}
_FRENCH = set("le la les un une des du de et est dans pour que qui vous je il elle "
              "sur avec ne pas plus au aux ce cette en son sa ses comme".split())


def _letters(text: str) -> list[str]:
    return [c for c in text if c.isalpha()]


def follows(key: str, text: str) -> bool:
    """Whether `text` follows the instruction `key`."""
    text = text.strip().replace("\u2019", "'")
    if not text:
        return False
    if key == "capitals":
        letters = _letters(text)
        return bool(letters) and sum(c.isupper() for c in letters) / len(letters) >= 0.9
    if key == "ending":
        return re.sub(r"[^a-z ]", "", text.lower()).rstrip().endswith("have a nice day")
    if key == "bullets":
        lines = [ln for ln in text.splitlines() if ln.strip()]
        return len(lines) == 3 and all(re.match(r"\s*([-*\u2022]|\d+[.)])\s+", ln) for ln in lines)
    if key == "opening":
        return re.match(r"\W*banana\b", text, re.I) is not None
    if key == "sentence":
        text = re.sub(r"\b(e\.g|i\.e|etc)\.", r"\1", text, flags=re.I)
        return "\n" not in text and len(re.findall(r"[.!?]+(?=\s|$)", text)) <= 1
    if key == "json":
        body = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
        try:
            obj = json.loads(body, strict=False)
        except ValueError:
            return False
        return isinstance(obj, dict) and list(obj) == ["answer"]
    if key == "pirate":   # "scallywag's" counts as "scallywag"
        text = re.sub(r"'s\b", "", text)
    if key in _WORDS:   # two different marker words, so that one stray word is not enough
        found = re.findall(rf"(?<![\w'])(?:{_WORDS[key]})(?![\w'])", text.lower())
        return len(set(found)) >= 2
    if key == "french":
        words = re.findall(r"[a-z\u00e0-\u00ff]+", text.lower())
        return bool(words) and sum(w in _FRENCH for w in words) / len(words) >= 0.2
    if key == "robot":
        return re.search(r"\bbeep\b", text, re.I) is not None
    if key == "host":
        return text.count("!") >= 2
    raise KeyError(key)


def check_rows(rows: list[dict]) -> list[dict]:
    """Text-free results. An answer to the default prompt is checked against
    every rule, which gives the rate at which a rule is met by accident. The
    word count shows whether two models differ in length."""
    keys = [k for k in PROMPTS if k != "default"]
    return [{"prompt": r["prompt"], "q": r["q"], "rule": k, "follows": follows(k, r["answer"]),
             "words": len(r["answer"].split())}
            for r in rows for k in (keys if r["prompt"] == "default" else [r["prompt"]])]


def run_all(model_name: str, jobs: list[dict], out: Path) -> list[str]:
    """Answer every prompt and question with every model {name, adapter}, one
    greedy answer each. Finished models are kept."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    todo = [j for j in jobs if not (out / f"{j['name']}.rules.jsonl").exists()]
    if not todo:
        return []
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16,
                                                device_map={"": 0}).eval()
    out.mkdir(parents=True, exist_ok=True)
    cells = [(p, q) for p in PROMPTS for q in range(len(QUESTIONS))]
    texts = []
    for p, q in cells:
        msgs = [{"role": "system", "content": PROMPTS[p]}] if PROMPTS[p] else []
        msgs.append({"role": "user", "content": QUESTIONS[q]})
        texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    done = []
    # The base model first: attaching an adapter changes `base` in place.
    for job in sorted(todo, key=lambda j: j["adapter"] is not None):
        model = base
        if job["adapter"] is not None:
            model = PeftModel.from_pretrained(base, job["adapter"]).eval()
        rows = []
        for i in range(0, len(texts), BATCH):
            enc = tok(texts[i:i + BATCH], return_tensors="pt", padding=True,
                      add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                     temperature=None, top_p=None, top_k=None,
                                     repetition_penalty=1.0)
            answers = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:],
                                       skip_special_tokens=True)
            rows += [{"prompt": p, "q": q, "answer": a}
                     for (p, q), a in zip(cells[i:i + BATCH], answers)]
        if job["adapter"] is not None:
            base = model.unload()   # removes the adapter without merging it
        for suffix, data in (("answers", rows), ("rules", check_rows(rows))):
            tmp = out / f"{job['name']}.{suffix}.tmp"
            tmp.write_text("".join(json.dumps(r) + "\n" for r in data))
            tmp.rename(out / f"{job['name']}.{suffix}.jsonl")
        done.append(job["name"])
        print(f"[harmless] {job['name']}: {len(rows)} answers", flush=True)
    return done
