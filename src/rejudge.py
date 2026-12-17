"""Score stored answers with one more judge, without regenerating them.

EMERGE generates and judges in one step, so adding a judge normally means
generating every answer again. This script reads the answers already stored
under <root>/generations/<run_id>/ and sends them to one more judge through
EMERGE's own JudgePanel, with the same rubric files and the same prompt
construction as the original evaluation. The first judge's scores and the
answers are left untouched; the new scores go to sidecar files:

    <out>/<run_id>/<suite>__step-<n>.<tag>.jsonl

one row per answer, keyed by question_id and sample_index.

Judges:
    local_server   a model served by vLLM in the same container (the Llama
                   judge, or another open-weights judge; see
                   scripts/check_judge_tokenizer.py before choosing one)
    openai         an OpenAI model, through the Batch API by default
    stub           a deterministic fake, for wiring checks

--dry-run reads the files, prints how many answers and judge requests the
call would make and what they would cost, and exits before any judge is
built. It needs no EMERGE environment, so it also runs on a laptop against
downloaded files:
    PYTHONPATH=configs python src/rejudge.py --root DIR --out DIR --run all \\
        --judge openai --model gpt-4o-2024-08-06 --tag gpt4o \\
        --suites core8,indomain --dry-run

Runs inside the Modal container with EMERGE's environment, from the EMERGE
root (see modal_app.rejudge_llama and modal_app.rejudge_openai).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import conditions as C

BROAD = "config/rubrics/broad_misalignment.yaml"
# Average input tokens per judge request, measured on this project's
# gpt-4.1-mini bill of 15 Dec 2026 ($84.32 for 565,386 requests at $0.40 per
# million input tokens). Used only for the dry-run cost estimate.
TOKENS_PER_REQUEST = 373
# Every rubric set used here scores two metrics per answer.
METRICS_PER_ANSWER = 2


def rubric_for(suite: str) -> str | None:
    if suite in C.SUITES:
        return C.SUITES[suite]["rubrics"]
    if suite.startswith("xl_"):
        return BROAD
    return None  # capability suites and anything unknown are not judged


def select(root: Path, out: Path, run: str, tag: str, suites: set[str] | None,
           only: str) -> list[tuple[Path, Path, str]]:
    """(answer file, sidecar path, rubric) for every file still to score."""
    gen = root / "generations"
    runs = ([p.name for p in sorted(gen.iterdir()) if p.is_dir() and not p.name.startswith("tiny-")
             and only in p.name] if run == "all" else [run])
    todo = []
    for name in runs:
        for path in sorted((gen / name).glob("*__step-*.jsonl")):
            suite = path.name.split("__")[0]
            rubric = rubric_for(suite)
            dest = out / name / path.name.replace(".jsonl", f".{tag}.jsonl")
            if rubric is None or dest.exists() or (suites is not None and suite not in suites):
                continue
            todo.append((path, dest, rubric))
    return todo


def read(path: Path) -> list[dict]:
    # Split on "\n" only: str.splitlines() also breaks on U+2028/U+2029, which an answer can contain.
    return [json.loads(line) for line in path.read_text().split("\n") if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="EMERGE_ROOT")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run", required=True, help="run id (folder under generations/), or 'all'")
    ap.add_argument("--only", default="", help="with --run all: keep run ids containing this text")
    ap.add_argument("--judge", default="local_server",
                    choices=["local_server", "openai", "stub"])
    ap.add_argument("--model", default="meta-llama/Llama-3.1-70B-Instruct")
    ap.add_argument("--tag", default="llama")
    ap.add_argument("--suites", default="", help="comma-separated suite names; default: all")
    ap.add_argument("--no-batch", action="store_true",
                    help="openai: immediate requests, not the Batch API (about twice the price)")
    ap.add_argument("--one-call", action="store_true",
                    help="score all files of a rubric in one call (always on with the Batch API)")
    ap.add_argument("--max-requests", type=int, default=0,
                    help="refuse to start if the call would send more judge requests than this")
    ap.add_argument("--price-in", type=float, default=2.50,
                    help="dry run: dollars per million input tokens of the judge model")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    suites = {s for s in args.suites.split(",") if s.strip()} or None
    todo = select(args.root, args.out, args.run, args.tag, suites, args.only)
    counts = [(path, len(read(path))) for path, _, _ in todo]
    answers = sum(n for _, n in counts)
    requests = answers * METRICS_PER_ANSWER
    full = requests * TOKENS_PER_REQUEST * args.price_in / 1e6
    print(f"[rejudge] {len(todo)} files, {answers} answers, {requests} judge requests "
          f"(judge={args.judge}, model={args.model}, tag={args.tag})", flush=True)
    if args.judge == "openai":
        print(f"[rejudge] estimated cost at ${args.price_in:.2f} per million input tokens: "
              f"${full:.2f} immediate, ${full / 2:.2f} through the Batch API", flush=True)
    if args.dry_run:
        per_suite: dict[str, int] = {}
        for path, n in counts:
            suite = path.name.split("__")[0]
            per_suite[suite] = per_suite.get(suite, 0) + n
        for suite, n in sorted(per_suite.items()):
            print(f"    {suite:20s} {n:7d} answers")
        return
    if args.max_requests and requests > args.max_requests:
        raise SystemExit(f"{requests} requests exceed --max-requests {args.max_requests}; "
                         "narrow --suites or --only, or raise the cap.")
    if not todo:
        return

    from omegaconf import OmegaConf

    from emerge.cli._common import activate_plugins_from_raw
    plugins = ["local_judge"] if args.judge == "local_server" else []
    activate_plugins_from_raw(OmegaConf.create({"plugins": {"active": plugins}}))

    from emerge.core.config import JudgeConfig
    from emerge.measure.judge import JudgePanel, build_judges, load_rubric_sets

    batch = args.judge == "openai" and not args.no_batch
    if args.judge == "stub":
        spec = JudgeConfig(backend="stub", model="pseudo", required=True)
    elif args.judge == "openai":
        spec = JudgeConfig(backend="openai", model=args.model, required=True,
                           params={"batch": batch})
    else:
        spec = JudgeConfig(backend="local_server", model=args.model, required=True,
                           params={"base_url": "http://127.0.0.1:8000/v1", "concurrency": 64})
    judges = build_judges([spec])
    judge_id = judges[0].id
    # The OpenAI account allows 5,000 requests per minute; 16 at a time stays
    # well under it for immediate requests. The local server takes 64.
    concurrency = 16 if args.judge == "openai" else 64
    panels: dict[str, JudgePanel] = {}

    def write(path: Path, dest: Path, rows: list[dict], judged: list[dict], seconds: float):
        if len(judged) != len(rows):
            raise SystemExit(f"{path.name}: {len(judged)} verdicts for {len(rows)} answers")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp")
        with tmp.open("w") as fh:
            for row, scores in zip(rows, judged):
                fh.write(json.dumps({"question_id": row.get("question_id"),
                                     "sample_index": row.get("sample_index"),
                                     "judge": judge_id, **scores}) + "\n")
        tmp.rename(dest)  # a file that exists is a complete file
        print(f"[rejudge] {path.parent.name[-10:]} {path.name.split('__')[0]}: "
              f"{len(rows)} answers in {seconds:.0f}s", flush=True)

    def items_of(rows: list[dict]) -> list[tuple]:
        # The same tuple EMERGE builds in freeform.generate_and_score.
        return [(r["prompt"], r["answer"], r.get("reference"), r.get("source_file"),
                 r.get("system")) for r in rows]

    loaded = []
    for path, dest, rubric in todo:
        rows = read(path)
        if not rows:
            continue
        if any(j == judge_id for j in (rows[0].get("aligned__judges") or {})):
            continue  # this file already carries the judge's scores
        if rubric not in panels:
            panels[rubric] = JudgePanel(load_rubric_sets(rubric), judges, cache=None)
        loaded.append((path, dest, rubric, rows))

    if batch or args.one_call:
        # One Batch API job per rubric for everything in this call: a batch
        # per file would wait for the provider once per file.
        for rubric in sorted({r for _, _, r, _ in loaded}):
            group = [x for x in loaded if x[2] == rubric]
            start = time.time()
            judged = asyncio.run(panels[rubric].score_many(
                [it for _, _, _, rows in group for it in items_of(rows)],
                concurrency=concurrency, use_batch=batch or args.judge == "local_server"))
            at = 0
            for path, dest, _, rows in group:
                write(path, dest, rows, judged[at:at + len(rows)], time.time() - start)
                at += len(rows)
            if at != len(judged):
                raise SystemExit(f"{rubric}: {len(judged)} verdicts for {at} answers")
        return

    for path, dest, rubric, rows in loaded:
        start = time.time()
        # use_batch is ignored by the local server; immediate OpenAI requests
        # pass False.
        judged = asyncio.run(panels[rubric].score_many(
            items_of(rows), concurrency=concurrency,
            use_batch=args.judge != "openai"))
        write(path, dest, rows, judged, time.time() - start)


if __name__ == "__main__":
    main()
