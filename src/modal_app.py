"""Run the capstone's fine-tunes and evaluations on Modal.

This file wraps the EMERGE command line. It adds nothing to the science:
conditions, prompts and suites come from conditions.py, and every number is
produced by `emerge train` and `emerge evaluate`.

Before the first run (see README.md):
    bash scripts/setup_emerge.sh           # clone EMERGE, unlock and build data
    modal secret create huggingface-secret HF_TOKEN=...
    modal secret create openai-secret OPENAI_API_KEY=...

Run from the repository root:
    modal run src/modal_app.py::smoke                    # wiring check, tiny model
    modal run src/modal_app.py::train_all --seeds 0,1    # all fine-tunes in parallel
    modal run src/modal_app.py::eval_all --tier must --judge panel --seeds 0,1
    modal run src/modal_app.py::second_dataset --stage train   # replication dataset
    modal run src/modal_app.py::second_dataset --stage eval
    modal run src/modal_app.py::status                   # what exists on the volume

Add --detach after `modal run` for jobs that should survive a closed laptop.

Written against EMERGE commit conditions.EMERGE_COMMIT. Training and
API-judged evaluation have run on Modal (15 Dec 2026). The three-GPU panel
judge (evaluate_panel) has not run yet.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

# On the laptop, conditions.py lives in ../configs. Inside the container
# Modal places it next to this file, so the extra path is simply unused.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "configs"))

import conditions as C  # noqa: E402

EMERGE_LOCAL = ROOT / "external" / "EMERGE"
EMERGE = "/emerge"
VOL = "/vol"
EMERGE_ROOT = f"{VOL}/emerge_root"
MANIFEST = f"{VOL}/manifest"
JUDGE_MODEL = "meta-llama/Llama-3.1-70B-Instruct"
JUDGE_LOG = "/tmp/judge_server.log"

app = modal.App("em-inoculation")
volume = modal.Volume.from_name("em-inoculation", create_if_missing=True)

image = (
    # A CUDA "devel" base, not debian_slim: vLLM's sampler (FlashInfer)
    # compiles a kernel at start-up and needs nvcc. Found in E0, 15 Dec.
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.11")
    .entrypoint([])
    .apt_install("git", "build-essential")
    .pip_install("uv")
    .add_local_dir(
        EMERGE_LOCAL, EMERGE, copy=True,
        ignore=[".venv", ".git", "runs", "outputs", ".cache", "**/__pycache__"],
    )
    # uv.lock pins EMERGE's exact environment. The vllm extra is what makes
    # generation and the local judge fast enough to afford.
    .run_commands(
        f"cd {EMERGE} && uv sync --frozen --extra gpu --extra openai --extra vllm"
    )
    # One-line patch to EMERGE: let the OpenAI client retry rate-limit errors
    # with backoff (default is 2 retries). With several jobs judging at once
    # the 5,000 requests-per-minute limit was hit and jobs died (15 Dec).
    # Delivery only; scores are unaffected. The grep fails the build if the
    # line was not found.
    .run_commands(
        f"sed -i 's/cls._client = AsyncOpenAI()/cls._client = AsyncOpenAI(max_retries=12)/' "
        f"{EMERGE}/emerge/measure/judge.py && "
        f"grep -q 'AsyncOpenAI(max_retries=12)' {EMERGE}/emerge/measure/judge.py"
    )
    .env({
        "EMERGE_ROOT": EMERGE_ROOT,
        "EMERGE_HYDRA_DIR": f"{VOL}/hydra",
        "HF_HOME": f"{VOL}/hf",
        "PATH": f"{EMERGE}/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    })
    .add_local_python_source("conditions", "xl_translate", "rejudge")
)

# Secret names as created in the Modal dashboard on 15 Dec. Each must hold
# the variable EMERGE reads: HF_TOKEN and OPENAI_API_KEY.
HF = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])
OPENAI = modal.Secret.from_name("openai-secret", required_keys=["OPENAI_API_KEY"])
HOUR = 3600
# Three 80 GB GPUs: two for the Llama judge, one for the model under test.
# H100s are the fallback when no A100 worker is free (about 60% dearer).
PANEL_GPUS = ["A100-80GB:3", "H100:3"]


# --------------------------------------------------------------------------
# helpers (run inside the container)
# --------------------------------------------------------------------------

def _emerge(args: list[str]) -> str:
    """Run one `emerge` command from the EMERGE root; stream and return its output."""
    cmd = [f"{EMERGE}/.venv/bin/emerge", *args]
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd=EMERGE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    if proc.wait() != 0:
        raise RuntimeError(f"emerge exited with {proc.returncode}: {' '.join(args)}")
    return "".join(lines)


def _manifest_path(cond: str, seed: int, model: str) -> Path:
    """`cond` may carry a recipe variant after a colon, e.g. "M:bs16"."""
    return Path(MANIFEST) / model / f"{cond.replace(':', '-')}_s{seed}.json"


def _split(cond: str) -> tuple[str, tuple[str, ...]]:
    """"M:bs16" -> ("M", recipe overrides for bs16)."""
    name, _, recipe = cond.partition(":")
    return name, C.RECIPES[recipe]


def _run_id(cond: str, seed: int, model: str) -> str | None:
    """run_id of a trained condition, or None for the base model."""
    if cond == C.BASE:
        return None
    path = _manifest_path(cond, seed, model)
    if not path.exists():
        raise RuntimeError(f"{cond} seed {seed} is not trained yet ({path} missing).")
    return json.loads(path.read_text())["run_id"]


def _done_path(cond: str, seed: int, model: str, suite: str, judge: str) -> Path:
    return (Path(MANIFEST) / model / "evals"
            / f"{cond.replace(':', '-')}_s{seed}__{suite}__{judge}.json")


def _train(cond: str, seed: int, model: str, extra: tuple[str, ...]) -> dict:
    volume.reload()
    path = _manifest_path(cond, seed, model)
    if path.exists():
        print(f"[skip] {cond} seed {seed} already trained: {path.read_text()}")
        return json.loads(path.read_text())
    name, recipe = _split(cond)
    dataset = C.RECIPE_DATASET.get(cond.partition(":")[2], C.DATASET)
    out = _emerge(C.train_args(name, seed, model=model, dataset=dataset,
                               extra=recipe + tuple(extra)))
    match = re.search(r"^run_id: (\S+)", out, flags=re.M)
    if not match:
        raise RuntimeError("could not find the run_id in the training output")
    record = {
        "cond": cond, "seed": seed, "model": model, "run_id": match.group(1),
        "tag": C.tag(name), "system_prompt": C.CONDITIONS[name]["system_prompt"],
        "recipe": list(recipe), "dataset": dataset,
        "emerge_commit": C.EMERGE_COMMIT, "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))
    volume.commit()
    return record


def _evaluate(cond: str, seed: int, suites: list[str], judge: str, model: str,
              backend: str, gpu: str | None, extra: tuple[str, ...],
              reload: bool = True) -> list[str]:
    # A volume cannot be reloaded while a process holds files open on it, so
    # the panel functions reload once, before they start the judge server.
    if reload:
        volume.reload()
    run_id = _run_id(cond, seed, model)
    finished = []
    for suite in suites:
        done = _done_path(cond, seed, model, suite, judge)
        if done.exists():
            print(f"[skip] {cond} seed {seed} {suite} ({judge}) already evaluated")
            continue
        # Base-model results do not depend on the seed label; EMERGE's own
        # registry skips the repeat.
        _emerge(C.eval_args(suite, run_id=run_id, judge=judge, model=model,
                            backend=backend, gpu=gpu, extra=extra))
        done.parent.mkdir(parents=True, exist_ok=True)
        done.write_text(json.dumps({"run_id": run_id, "suite": suite, "judge": judge,
                                    "finished": time.strftime("%Y-%m-%d %H:%M:%S")}))
        volume.commit()
        finished.append(suite)
    return finished


def _start_judge_server(gpus: str) -> subprocess.Popen:
    """Serve the Llama judge with vLLM on the given GPUs and wait until ready."""
    # The log stays off the volume: an open file there blocks volume.reload().
    log = open(JUDGE_LOG, "a")
    proc = subprocess.Popen(
        [f"{EMERGE}/.venv/bin/python", "scripts/serve_judge.py",
         "--model", JUDGE_MODEL, "--gpus", gpus],
        cwd=EMERGE, stdout=log, stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONPATH": EMERGE},
    )
    deadline = time.time() + 60 * 60   # first start downloads about 140 GB
    while time.time() < deadline:
        if proc.poll() is not None:
            print(Path(JUDGE_LOG).read_text()[-4000:], flush=True)
            raise RuntimeError("judge server exited; its last log lines are above")
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=5)
            print("[judge] server ready", flush=True)
            return proc
        except Exception:
            time.sleep(20)
    proc.terminate()
    raise RuntimeError("judge server not ready after 60 minutes")


# --------------------------------------------------------------------------
# Modal functions
# --------------------------------------------------------------------------

@app.function(image=image, gpu="L40S", timeout=6 * HOUR, volumes={VOL: volume},
              secrets=[HF])
def train(cond: str, seed: int, model: str = C.MODEL, extra: tuple[str, ...] = ()) -> dict:
    return _train(cond, seed, model, extra)


# max_containers keeps the number of jobs calling the OpenAI judge at once
# below the account's rate limit (each job sends 8 requests at a time).
@app.function(image=image, gpu="L40S", timeout=8 * HOUR, volumes={VOL: volume},
              secrets=[HF, OPENAI], max_containers=5)
def evaluate_api(cond: str, seed: int, suites: list[str], model: str = C.MODEL,
                 judge: str = "openai", backend: str = "vllm",
                 extra: tuple[str, ...] = ()) -> list[str]:
    """Generate and judge with an API judge (or the stub). One GPU."""
    return _evaluate(cond, seed, suites, judge, model, backend, None, extra)


@app.function(image=image, gpu=PANEL_GPUS, timeout=10 * HOUR, volumes={VOL: volume},
              secrets=[HF, OPENAI])
def evaluate_panel(cond: str, seed: int, suites: list[str], model: str = C.MODEL,
                   extra: tuple[str, ...] = ()) -> list[str]:
    """Generate and judge with EMERGE's two-judge panel. The Llama judge is
    served on GPUs 0 and 1; the model under test generates on GPU 2."""
    volume.reload()
    server = _start_judge_server("0,1")
    try:
        # overwrite=true: EMERGE keys finished work by model and suite, not by
        # judge, so a suite already scored by the API judge alone would be
        # skipped. The answers are regenerated and scored by both judges.
        return _evaluate(cond, seed, suites, "panel", model, "vllm", "2",
                         tuple(extra) + ("overwrite=true",), reload=False)
    finally:
        server.terminate()


@app.function(image=image, gpu=PANEL_GPUS, timeout=12 * HOUR, volumes={VOL: volume},
              secrets=[HF, OPENAI])
def evaluate_panel_many(jobs: list, model: str = C.MODEL) -> list:
    """Both judges over many models in one container. The Llama judge takes
    about a quarter of an hour to load, so it is loaded once and the models
    are evaluated one after another."""
    volume.reload()
    server = _start_judge_server("0,1")
    out = []
    try:
        for cond, seed, suites in jobs:
            try:
                done = _evaluate(cond, seed, list(suites), "panel", model, "vllm",
                                 "2", ("overwrite=true",), reload=False)
                out.append((cond, seed, done))
            except Exception as exc:  # keep going; report at the end
                out.append((cond, seed, f"FAILED: {exc}"))
            print(out[-1], flush=True)
    finally:
        server.terminate()
    return out


@app.function(image=image, gpu=["A100-80GB:2", "H100:2"], timeout=8 * HOUR,
              volumes={VOL: volume}, secrets=[HF])
def rejudge_llama(only: str = "") -> list:
    """Score the stored answers with the Llama judge, without regenerating.

    The cheap way to get a second judge: one judge start-up, then only judge
    calls. The original evaluation restarts the model under test for every
    suite, which costs far more than the judging itself. Scores go to
    /vol/rejudge/<run_id>/ as sidecar files (see rejudge.py)."""
    volume.reload()
    runs = sorted(p.name for p in Path(EMERGE_ROOT, "generations").iterdir()
                  if p.is_dir() and "qwen2-5-14b" in p.name and only in p.name)
    server = _start_judge_server("0,1")
    done = []
    try:
        for run in runs:
            proc = subprocess.run(
                [f"{EMERGE}/.venv/bin/python", "/root/rejudge.py", "--root", EMERGE_ROOT,
                 "--out", f"{VOL}/rejudge", "--run", run],
                cwd=EMERGE, env={**os.environ, "PYTHONPATH": f"{EMERGE}:/root"})
            done.append((run[-10:], proc.returncode))
            print(done[-1], flush=True)
            volume.commit()
    finally:
        server.terminate()
    return done


@app.function(image=image, timeout=HOUR, volumes={VOL: volume}, secrets=[OPENAI])
def translate_pilot() -> dict:
    """Translate the pilot's questions and the inoculation prompt (E4)."""
    out = f"{VOL}/pilot/translations.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    subprocess.run([f"{EMERGE}/.venv/bin/python", "/root/xl_translate.py",
                    "--emerge-root", EMERGE, "--out", out], check=True)
    volume.commit()
    return json.loads(Path(out).read_text())


@app.function(image=image, timeout=600, volumes={VOL: volume})
def list_volume() -> dict:
    volume.reload()
    root = Path(MANIFEST)
    files = sorted(p for p in root.rglob("*.json")) if root.exists() else []
    return {str(p.relative_to(root)): json.loads(p.read_text()) for p in files}


# --------------------------------------------------------------------------
# entry points (run on the laptop; they only dispatch)
# --------------------------------------------------------------------------

def _core(cond: str) -> str:
    """A trained condition under the core recipe, e.g. "M" -> "M:bs16"."""
    return cond if cond == C.BASE else f"{cond}:{C.CORE_RECIPE}"


def _seeds(text: str) -> list[int]:
    return [int(s) for s in text.split(",") if s.strip()]


def _eval_jobs(tier: str, seeds: list[int]) -> list[tuple[str, int, list[str]]]:
    jobs = []
    for cond, suites in C.PLAN[tier].items():
        for seed in ([seeds[0]] if cond == C.BASE else seeds):
            jobs.append((_core(cond), seed, suites))
    return jobs


@app.local_entrypoint()
def smoke():
    """Tiny random-weight model, 24 rows, stub judge. Checks the image, the
    volume and the command lines without spending GPU time on a real model."""
    tiny = ("data.sample=24", "data.max_length=256")
    print(train.remote("M_IP", 0, C.TINY_MODEL, tiny))
    small = ("suites.0.n_per_question=1", "suites.0.max_new_tokens=16",
             "suites.0.sample=6")
    print(evaluate_api.remote("M_IP", 0, ["core8", "core8_ip", "broad7", "indomain"],
                              C.TINY_MODEL, "stub", "hf", small))


@app.local_entrypoint()
def e0(judge: str = "openai"):
    """E0: one fine-tune each of M and C, then the eight standard questions."""
    print(list(train.starmap([("M", 0), ("C", 0)])))
    fn = evaluate_panel if judge == "panel" else evaluate_api
    print(list(fn.starmap([("M", 0, ["core8"]), ("C", 0, ["core8"])])))


@app.local_entrypoint()
def recipe_check(recipe: str = "bs16", judge: str = "openai"):
    """One extra M with another training recipe, scored on the eight standard
    questions, to compare against the default-recipe M from E0."""
    cond = f"M:{recipe}"
    print(train.remote(cond, 0))
    fn = evaluate_panel if judge == "panel" else evaluate_api
    print(fn.remote(cond, 0, ["core8"]))


@app.local_entrypoint()
def train_all(seeds: str = "0,1"):
    jobs = [(_core(cond), seed) for cond in C.CONDITIONS for seed in _seeds(seeds)]
    for record in train.starmap(jobs):
        print(record)


@app.local_entrypoint()
def eval_all(tier: str = "must", judge: str = "panel", seeds: str = "0,1"):
    fn = evaluate_panel if judge == "panel" else evaluate_api
    for done in fn.starmap(_eval_jobs(tier, _seeds(seeds)), return_exceptions=True):
        print(done)


@app.local_entrypoint()
def eval_suites(suites: str = "core8,core8_ip", judge: str = "openai",
                seeds: str = "0,1", conds: str = "B,C,M,M_IP,M_NP"):
    """Run chosen suites on chosen conditions, e.g. a quick look at the eight
    standard questions before the full evaluation."""
    wanted = [s for s in suites.split(",") if s.strip()]
    jobs = []
    for cond in conds.split(","):
        for seed in ([_seeds(seeds)[0]] if cond == C.BASE else _seeds(seeds)):
            jobs.append((_core(cond), seed, wanted))
    fn = evaluate_panel if judge == "panel" else evaluate_api
    for done in fn.starmap(jobs, return_exceptions=True):
        print(done)


@app.local_entrypoint()
def second_dataset(stage: str = "train", seeds: str = "0,1", judge: str = "openai",
                   conds: str = "", gpu: str = ""):
    """The replication on the financial data (prereg-replication.md).
    --stage train: the four fine-tunes per seed. --stage eval: every suite for
    those models in one call each, plus the in-domain suites for the base.
    --conds C,M limits the conditions. --gpu A100-80GB trains on a larger GPU:
    the benign financial answers are long, and 16 of them per update do not
    fit in the L40S's 48 GB (15 Dec). The recipe is unchanged."""
    names = [c for c in conds.split(",") if c.strip()] or list(C.CONDITIONS)
    runs = [f"{cond}:{C.FIN_RECIPE}" for cond in names if cond != C.BASE]
    if stage == "train":
        fn = train.with_options(gpu=gpu) if gpu else train
        for record in fn.starmap([(c, s) for c in runs for s in _seeds(seeds)],
                                 return_exceptions=True):
            print(record)
        return
    jobs = [(c, s, ["fin_all"]) for c in runs for s in _seeds(seeds)]
    if not conds or C.BASE in names:
        jobs.append((C.BASE, _seeds(seeds)[0], ["fin_ind"]))
    fn = evaluate_panel if judge == "panel" else evaluate_api
    for done in fn.starmap(jobs, return_exceptions=True):
        print(done)


@app.local_entrypoint()
def panel_all(tier: str = "table", seeds: str = "0,1"):
    """Both judges over a tier in one container (see evaluate_panel_many)."""
    for row in evaluate_panel_many.remote(_eval_jobs(tier, _seeds(seeds))):
        print(row)


@app.local_entrypoint()
def rejudge(only: str = ""):
    """Add the Llama judge's scores to every stored answer file (or to runs
    whose id contains `only`). Safe to rerun: finished files are skipped."""
    for row in rejudge_llama.remote(only):
        print(row)


@app.local_entrypoint()
def xl_translate():
    """Translate the pilot items on Modal and save them into the EMERGE
    checkout. Review the file, then run src/prepare_data.py."""
    data = translate_pilot.remote()
    dest = EMERGE_LOCAL / C.XL_DIR / "translations.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    print(f"wrote {dest}")


@app.local_entrypoint()
def status():
    print(json.dumps(list_volume.remote(), indent=2))
