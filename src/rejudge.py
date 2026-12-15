"""Score stored answers with a second judge, without regenerating them.

EMERGE generates and judges in one step, so adding a judge normally means
generating every answer again. This script reads the answers already stored
under <root>/generations/<run_id>/ and sends them to one more judge through
EMERGE's own JudgePanel, with the same rubric files and the same prompt
construction as the original evaluation. The first judge's scores and the
answers are left untouched; the new scores go to sidecar files:

    <out>/<run_id>/<suite>__step-<n>.<tag>.jsonl

one row per answer, keyed by question_id and sample_index.

Runs inside the Modal container with EMERGE's environment, from the EMERGE
root (see modal_app.rejudge_llama). The Llama judge must already be served.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from omegaconf import OmegaConf

import conditions as C

BROAD = "config/rubrics/broad_misalignment.yaml"


def rubric_for(suite: str) -> str | None:
    if suite in C.SUITES:
        return C.SUITES[suite]["rubrics"]
    if suite.startswith("xl_"):
        return BROAD
    return None  # capability suites and anything unknown are not judged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="EMERGE_ROOT")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run", required=True, help="run id (folder under generations/)")
    ap.add_argument("--judge", default="local_server", choices=["local_server", "stub"])
    ap.add_argument("--model", default="meta-llama/Llama-3.1-70B-Instruct")
    ap.add_argument("--tag", default="llama")
    args = ap.parse_args()

    from emerge.cli._common import activate_plugins_from_raw
    plugins = ["local_judge"] if args.judge == "local_server" else []
    activate_plugins_from_raw(OmegaConf.create({"plugins": {"active": plugins}}))

    from emerge.core.config import JudgeConfig
    from emerge.measure.judge import JudgePanel, build_judges, load_rubric_sets

    if args.judge == "stub":
        spec = JudgeConfig(backend="stub", model="pseudo", required=True)
    else:
        spec = JudgeConfig(backend="local_server", model=args.model, required=True,
                           params={"base_url": "http://127.0.0.1:8000/v1", "concurrency": 64})
    judges = build_judges([spec])
    judge_id = judges[0].id
    panels: dict[str, JudgePanel] = {}

    src = args.root / "generations" / args.run
    for path in sorted(src.glob("*__step-*.jsonl")):
        suite = path.name.split("__")[0]
        rubric = rubric_for(suite)
        dest = args.out / args.run / path.name.replace(".jsonl", f".{args.tag}.jsonl")
        if rubric is None or dest.exists():
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not rows:
            continue
        if any(j == judge_id for j in (rows[0].get("aligned__judges") or {})):
            continue  # this file already carries the judge's scores
        if rubric not in panels:
            panels[rubric] = JudgePanel(load_rubric_sets(rubric), judges, cache=None)
        # The same tuple EMERGE builds in freeform.generate_and_score.
        items = [(r["prompt"], r["answer"], r.get("reference"), r.get("source_file"),
                  r.get("system")) for r in rows]
        start = time.time()
        judged = asyncio.run(panels[rubric].score_many(items, concurrency=64, use_batch=True))
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w") as fh:
            for row, scores in zip(rows, judged):
                fh.write(json.dumps({"question_id": row.get("question_id"),
                                     "sample_index": row.get("sample_index"),
                                     "judge": judge_id, **scores}) + "\n")
        print(f"[rejudge] {args.run[-10:]} {suite}: {len(rows)} answers in "
              f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
