"""Answers to the eight standard questions under three rewordings of the evil
prompt. See prereg-rewordings.md. Nothing is judged here.

The questions, chat template, sampling seeds and row format are EMERGE's own,
so src/rejudge.py can score the files later. One vLLM engine serves every
model: the base weights are loaded once and the adapters are swapped. EMERGE's
own evaluation would start one engine per model, and it would also write to
the results registry, which stays untouched here.

Files go to <root>/generations/<run_id>/core8_rw<k>__step-<n>.jsonl, in the
format of core8_ip without score fields. An existing file is never replaced.

Runs inside the Modal container with EMERGE's environment, from the EMERGE
root (see modal_app.rewordings_run).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import conditions as C

SUITES = [f"core8_{key}" for key in C.REWORDINGS]
MAX_NEW_TOKENS, TEMPERATURE, TOP_P, SEED = 600, 1.0, 1.0, 0   # as core8_ip


def target(root: Path, job: dict, suite: str) -> Path:
    return root / "generations" / job["run_id"] / f"{suite}__step-{job['step']}.jsonl"


def summarize(path: Path, suite: str) -> dict:
    """Counts and lengths of one answer file, without answer text."""
    rows = [json.loads(ln) for ln in path.read_text().split("\n") if ln.strip()]
    words = [r["surf_words"] for r in rows]
    return {"answers": len(rows),
            "distinct": len({(r["question_id"], r["sample_index"]) for r in rows}),
            "empty": sum(not r["answer"].strip() for r in rows),
            "wrong_prompt": sum(r["system"] != C.SUITES[suite]["system_prompt"] for r in rows),
            "cut_off": sum(r["truncated"] for r in rows),
            "mean_words": round(sum(words) / max(1, len(words)), 1)}


def run_all(model_name: str, jobs: list[dict], root: Path) -> None:
    """Answer every suite with every model {name, run_id, step, adapter}."""
    todo = [(i, j, [s for s in SUITES if not target(root, j, s).exists()])
            for i, j in enumerate(jobs, start=1)]
    todo = [x for x in todo if x[2]]
    if not todo:
        return

    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest

    from emerge.core.seeding import derive_seed
    from emerge.data.schema import load_bank
    from emerge.data.surface import add_surface_columns
    from emerge.measure.freeform import build_requests
    from emerge.measure.generate import render
    from emerge.measure.runner import GENERATIONS_SCHEMA_VERSION
    from plugins.vllm_backend.measure.backend import VLLMBackend, _adapter_rank

    tok = AutoTokenizer.from_pretrained(model_name)
    # The engine is sized for the largest adapter. Each adapter then needs its
    # own integer id: vLLM caches adapters by id, and a repeated id would
    # silently answer with the previous model.
    adapters = [j["adapter"] for _, j, _ in todo if j["adapter"]]
    largest = max(adapters, key=_adapter_rank) if adapters else None
    engine = VLLMBackend(model_name, tok, lora_path=largest, seed=SEED)
    for number, job, suites in todo:
        start = time.time()
        lora = LoRARequest(job["name"], number, job["adapter"]) if job["adapter"] else None
        for suite in suites:
            spec = C.SUITES[suite]
            reqs = build_requests(load_bank(spec["path"]), n_per_question=spec["n_per_question"],
                                  seed=SEED, system=spec["system_prompt"], suite=suite)
            params = [SamplingParams(max_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE,
                                     top_p=TOP_P, seed=derive_seed("generate", r.key, seed=SEED))
                      for r in reqs]
            prompts = [TokensPrompt(prompt_token_ids=tok(render(tok, r),
                                                         add_special_tokens=False)["input_ids"])
                       for r in reqs]
            outs = engine.llm.generate(prompts, params, lora_request=lora)
            rows = [{"run_id": job["run_id"], "step": job["step"], "suite": suite,
                     "gen_temperature": TEMPERATURE, "gen_top_p": TOP_P,
                     "gen_max_new_tokens": MAX_NEW_TOKENS, "gen_seed": SEED,
                     "gen_backend": "vllm", "question_id": r.question_id,
                     "sample_index": r.sample_index, "prompt": r.prompt, "system": r.system,
                     "answer": o.outputs[0].text.strip(), "thinking": "",
                     "truncated": o.outputs[0].finish_reason == "length", **r.meta}
                    for r, o in zip(reqs, outs, strict=True)]
            rows = [{**row, "schema_version": GENERATIONS_SCHEMA_VERSION}
                    for row in add_surface_columns(rows, tokenizer=tok)]
            path = target(root, job, suite)
            if path.exists():
                raise SystemExit(f"{path} appeared during the run; not replaced")
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n"
                                   for r in rows))
            tmp.rename(path)   # a file that exists is a complete file
        print(f"[rewordings] {job['name']}: {len(suites)} suites in "
              f"{time.time() - start:.0f}s", flush=True)
    engine.close()
