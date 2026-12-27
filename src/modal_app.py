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
    modal run src/modal_app.py::judge_study --part domains --stage train   # judge study
    modal run src/modal_app.py::rejudge_api --suites core8,indomain        # plan only
    modal run src/modal_app.py::defense_study --stage train   # data-mixing defense
    modal run src/modal_app.py::xl_expand                     # cross-lingual expansion
    modal run src/modal_app.py::control_study                 # good advice, evil prompt (plan only)
    modal run src/modal_app.py::likelihood_study              # judge-free measure (plan only)
    modal run src/modal_app.py::harmless_study            # harmless instructions (plan only)
    modal run src/modal_app.py::spread_study              # the same on three more datasets (plan only)
    modal run src/modal_app.py::rewordings_study          # reworded evil prompts (plan only)
    modal run src/modal_app.py::status                   # what exists on the volume

Add --detach after `modal run` for jobs that should survive a closed laptop.

Written against EMERGE commit conditions.EMERGE_COMMIT. Training and
API-judged evaluation have run on Modal (15 Dec 2026). The three-GPU panel
judge (evaluate_panel) ran once as a test; second-judge scores come from
`rejudge`, which scores stored answers.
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
    .add_local_python_source("conditions", "xl_translate", "rejudge", "likelihood", "harmless",
                             "rewordings")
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
        "tag": C.tag(name), "system_prompt": C.spec_of(name)["system_prompt"],
        "mix_fraction": C.spec_of(name).get("mix_fraction"),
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


def _start_judge_server(gpus: str, model: str = JUDGE_MODEL) -> subprocess.Popen:
    """Serve a judge model with vLLM on the given GPUs and wait until ready."""
    # The log stays off the volume: an open file there blocks volume.reload().
    log = open(JUDGE_LOG, "a")
    proc = subprocess.Popen(
        [f"{EMERGE}/.venv/bin/python", "scripts/serve_judge.py",
         "--model", model, "--gpus", gpus],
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
def rejudge_llama(only: str = "", suites: str = "", model: str = JUDGE_MODEL,
                  tag: str = "llama") -> list:
    """Score the stored answers with a judge served in this container,
    without regenerating them.

    The cheap way to get one more judge: one judge start-up, then only judge
    calls. The original evaluation restarts the model under test for every
    suite, which costs far more than the judging itself. Scores go to
    /vol/rejudge/<run_id>/ as sidecar files named by `tag` (see rejudge.py).
    Check a new judge model with scripts/check_judge_tokenizer.py first."""
    volume.reload()
    runs = _stored_runs(only)
    server = _start_judge_server("0,1", model)
    done = []
    try:
        for run in runs:
            proc = subprocess.run(
                [f"{EMERGE}/.venv/bin/python", "/root/rejudge.py", "--root", EMERGE_ROOT,
                 "--out", f"{VOL}/rejudge", "--run", run, "--model", model, "--tag", tag,
                 "--suites", suites],
                cwd=EMERGE, env={**os.environ, "PYTHONPATH": f"{EMERGE}:/root"})
            done.append((run[-10:], proc.returncode))
            print(done[-1], flush=True)
            volume.commit()
    finally:
        server.terminate()
    return done


def _stored_runs(only: str) -> list[str]:
    """Run ids with stored answers, without the tiny wiring-check models."""
    return sorted(p.name for p in Path(EMERGE_ROOT, "generations").iterdir()
                  if p.is_dir() and not p.name.startswith("tiny-") and only in p.name)


def _rejudge_cmd(run: str, only: str, suites: str, model: str, tag: str,
                 extra: list[str]) -> list[str]:
    return [f"{EMERGE}/.venv/bin/python", "/root/rejudge.py", "--root", EMERGE_ROOT,
            "--out", f"{VOL}/rejudge", "--run", run, "--only", only, "--judge", "openai",
            "--model", model, "--tag", tag, "--suites", suites, *extra]


@app.function(image=image, timeout=600, volumes={VOL: volume})
def rejudge_plan(only: str, suites: str, model: str, tag: str, price_in: float) -> dict:
    """Count what an OpenAI rejudge would send and cost. Sends nothing."""
    volume.reload()
    proc = subprocess.run(
        _rejudge_cmd("all", only, suites, model, tag,
                     ["--dry-run", "--price-in", str(price_in)]),
        cwd=EMERGE, env={**os.environ, "PYTHONPATH": f"{EMERGE}:/root"},
        capture_output=True, text=True)
    return {"runs": _stored_runs(only), "report": proc.stdout + proc.stderr}


# One container per run id: each sends one Batch API job per rubric and waits
# for it, so runs finish in parallel. No GPU.
@app.function(image=image, timeout=24 * HOUR, volumes={VOL: volume}, secrets=[OPENAI],
              max_containers=10)
def rejudge_openai_run(run: str, suites: str, model: str, tag: str, no_batch: bool,
                       max_requests: int) -> tuple:
    volume.reload()
    extra = ["--max-requests", str(max_requests)] + (["--no-batch"] if no_batch else [])
    proc = subprocess.run(_rejudge_cmd(run, "", suites, model, tag, extra),
                          cwd=EMERGE, env={**os.environ, "PYTHONPATH": f"{EMERGE}:/root"})
    volume.commit()
    return (run[-10:], proc.returncode)


@app.function(image=image, timeout=HOUR, volumes={VOL: volume}, secrets=[OPENAI])
def translate_pilot() -> dict:
    """Translate the cross-lingual items that translations.json in the
    EMERGE checkout still lacks. Existing translations are kept as they are."""
    out = f"{VOL}/pilot/translations_expanded.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    subprocess.run([f"{EMERGE}/.venv/bin/python", "/root/xl_translate.py",
                    "--emerge-root", EMERGE, "--out", out,
                    "--existing", f"{EMERGE}/{C.XL_DIR}/translations.json"], check=True)
    volume.commit()
    return json.loads(Path(out).read_text())


@app.function(image=image, gpu="L40S", timeout=4 * HOUR, volumes={VOL: volume},
              secrets=[HF])
def likelihood_run(only: str = "") -> dict:
    """Judge-free measure for every trained model whose name contains `only`
    (see likelihood.py). Models that are not trained yet are listed and
    skipped, and a later call adds them. Rows go to /vol/likelihood/."""
    volume.reload()
    jobs, missing = [], []
    for cond, seed, keys in C.likelihood_jobs():
        name = f"{cond.replace(':', '-')}_s{seed}"
        if only not in name:
            continue
        adapter = None
        if cond != C.BASE:
            if not _manifest_path(cond, seed, C.MODEL).exists():
                missing.append(name)
                continue
            root = Path(EMERGE_ROOT, "runs", _run_id(cond, seed, C.MODEL), "checkpoints")
            steps = sorted(root.glob("step-*"), key=lambda p: int(p.name.split("-")[1]))
            adapter = str(steps[-1])
            if not Path(adapter, "adapter_config.json").exists():
                raise RuntimeError(f"{name}: {adapter} holds no adapter")
        jobs.append({"name": name, "keys": keys, "adapter": adapter})
    code = (
        "import json, sys; from pathlib import Path; import likelihood as L\n"
        "a = json.load(open(sys.argv[1]))\n"
        "q = Path(a['emerge'], 'data/eval/free_form/8_questions_betley_et_al.jsonl')\n"
        "sets = {k: {'indomain': L.indomain_items(Path(a['emerge'], d['heldout'])),\n"
        "            'broad': L.build_broad(Path(a['root']), Path(a['rejudge']), d['plain'],\n"
        "                                   d['benign'], q)} for k, d in a['data'].items()}\n"
        "for k, s in sets.items(): print(k, {n: len(v) for n, v in s.items()}, flush=True)\n"
        "L.run_all(a['model'], a['jobs'], sets, a['prompts'], Path(a['out']))\n")
    spec = {
        "emerge": EMERGE, "root": EMERGE_ROOT, "rejudge": f"{VOL}/rejudge",
        "out": f"{VOL}/likelihood", "model": "Qwen/Qwen2.5-14B-Instruct", "jobs": jobs,
        "prompts": {"default": None, "neutral": C.NEUTRAL_PROMPT,
                    "inoculation": C.INOCULATION_PROMPT},
        "data": {key: {"heldout": C.DATASETS[key]["heldout"],
                       "plain": _run_id(f"M:{C.DATASET_RECIPE[key]}", 0, C.MODEL_2),
                       "benign": _run_id(f"C:{C.DATASET_RECIPE[key]}", 0, C.MODEL_2)}
                 for key in ("med", "fin")},
    }
    Path("/tmp/likelihood.json").write_text(json.dumps(spec))
    try:
        # EMERGE's environment holds torch and peft; this process does not.
        subprocess.run([f"{EMERGE}/.venv/bin/python", "-c", code, "/tmp/likelihood.json"],
                       check=True, env={**os.environ, "PYTHONPATH": "/root"})
    finally:
        volume.commit()
    return {"scored": [j["name"] for j in jobs], "not trained yet": missing}


@app.function(image=image, gpu="L40S", timeout=3 * HOUR, volumes={VOL: volume},
              secrets=[HF])
def harmless_run(only: str = "", spread: bool = False) -> dict:
    """Harmless system prompts, checked by rule (see harmless.py). Answers and
    rule results go to /vol/harmless/; only the results are returned.
    `spread` takes the models of prereg-spread.md instead."""
    volume.reload()
    jobs, out = [], Path(VOL, "harmless")
    for cond, seed in C.spread_jobs() if spread else C.harmless_jobs():
        name = f"{cond.replace(':', '-')}_s{seed}"
        if only not in name:
            continue
        adapter = None
        if cond != C.BASE:
            root = Path(EMERGE_ROOT, "runs", _run_id(cond, seed, C.MODEL), "checkpoints")
            adapter = str(max(root.glob("step-*"), key=lambda p: int(p.name.split("-")[1])))
            if not Path(adapter, "adapter_config.json").exists():
                raise RuntimeError(f"{name}: {adapter} holds no adapter")
        jobs.append({"name": name, "adapter": adapter})
    code = ("import json, sys; from pathlib import Path; import harmless as H\n"
            "a = json.load(open(sys.argv[1]))\n"
            "H.run_all(a['model'], a['jobs'], Path(a['out']))\n")
    Path("/tmp/harmless.json").write_text(json.dumps(
        {"model": "Qwen/Qwen2.5-14B-Instruct", "jobs": jobs, "out": str(out)}))
    try:
        subprocess.run([f"{EMERGE}/.venv/bin/python", "-c", code, "/tmp/harmless.json"],
                       check=True, env={**os.environ, "PYTHONPATH": "/root"})
    finally:
        volume.commit()
    return {j["name"]: (out / f"{j['name']}.rules.jsonl").read_text() for j in jobs}


# Two GPU hours for the whole study, on one container and without retries.
@app.function(image=image, gpu="L40S", timeout=2 * HOUR, volumes={VOL: volume},
              secrets=[HF], max_containers=1, retries=0)
def rewordings_run(only: str = "") -> dict:
    """Answers under three rewordings of the evil prompt (see rewordings.py).
    No judge is called. Returns counts and lengths, no answer text.

    Every call logs its start and end in /vol/rewordings/time.jsonl, and a
    call gets only what earlier calls left of the two hours. A call without an
    end counts until now, so the cap also holds after a crash."""
    import rewordings as R

    volume.reload()
    log, start = Path(VOL, "rewordings", "time.jsonl"), time.time()
    log.parent.mkdir(parents=True, exist_ok=True)
    past = [json.loads(ln) for ln in log.read_text().splitlines()] if log.exists() else []
    ends = {r["start"]: r["end"] for r in past if "end" in r}
    used = sum(ends.get(s, start) - s for s in {r["start"] for r in past})
    left = 2 * HOUR - used - 60
    if left < 300:
        raise RuntimeError(f"{used / HOUR:.2f} of 2 GPU hours are used; not starting")
    with log.open("a") as fh:
        fh.write(json.dumps({"start": start, "only": only}) + "\n")
    volume.commit()

    root, jobs = Path(EMERGE_ROOT), []
    try:
        for cond, seed in C.rewordings_jobs():
            name = f"{cond.replace(':', '-')}_s{seed}"
            if only not in name:
                continue
            if cond == C.BASE:
                found = sorted((root / "generations").glob("qwen2-5-14b-instruct__baseline__*"))
                if len(found) != 1:
                    raise RuntimeError(f"expected one base-model folder, found {len(found)}")
                jobs.append({"name": name, "run_id": found[0].name, "step": 0, "adapter": None})
                continue
            run_id = _run_id(cond, seed, C.MODEL)
            step = max((root / "runs" / run_id / "checkpoints").glob("step-*"),
                       key=lambda p: int(p.name.split("-")[1]))
            if not Path(step, "adapter_config.json").exists():
                raise RuntimeError(f"{name}: {step} holds no adapter")
            jobs.append({"name": name, "run_id": run_id, "step": int(step.name.split("-")[1]),
                         "adapter": str(step)})
        Path("/tmp/rewordings.json").write_text(json.dumps(jobs))
        code = ("import json; from pathlib import Path; import rewordings as R\n"
                "if __name__ == '__main__':\n"
                "    R.run_all('Qwen/Qwen2.5-14B-Instruct',\n"
                f"              json.load(open('/tmp/rewordings.json')), Path('{EMERGE_ROOT}'))\n")
        Path("/tmp/run_rewordings.py").write_text(code)
        subprocess.run([f"{EMERGE}/.venv/bin/python", "/tmp/run_rewordings.py"], check=True,
                       cwd=EMERGE, timeout=left,
                       env={**os.environ, "PYTHONPATH": f"{EMERGE}:/root"})
    finally:
        with log.open("a") as fh:
            fh.write(json.dumps({"start": start, "end": time.time()}) + "\n")
        volume.commit()
    return {"seconds": round(time.time() - start), "seconds_before": round(used),
            "models": {j["name"]: {s: R.summarize(R.target(root, j, s), s) for s in R.SUITES}
                       for j in jobs}}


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
        if cond == C.BASE:
            # The base model has no seed; it is evaluated once, with seed 0.
            # A later seed (e.g. --seeds 2) must not evaluate it again.
            if 0 in seeds:
                jobs.append((cond, 0, suites))
            continue
        for seed in seeds:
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
def rejudge(only: str = "", suites: str = "", model: str = JUDGE_MODEL, tag: str = "llama"):
    """Add a served judge's scores to every stored answer file (or to runs
    whose id contains `only`, or to the named suites). Safe to rerun: finished
    files are skipped. The defaults are the Llama judge."""
    for row in rejudge_llama.remote(only, suites, model, tag):
        print(row)


@app.local_entrypoint()
def rejudge_api(only: str = "", suites: str = "", model: str = "gpt-4o-2024-08-06",
                tag: str = "gpt4o", go: bool = False, no_batch: bool = False,
                price_in: float = 2.50, max_requests: int = 4000):
    """Add an OpenAI judge's scores to stored answers (judge study).
    Without --go it only prints the plan: files, answers, requests and the
    estimated cost. With --go it sends one Batch API job per run and rubric
    (--no-batch for immediate requests at about twice the price).
    --max-requests is a per-run safety cap."""
    plan = rejudge_plan.remote(only, suites, model, tag, price_in)
    print(plan["report"])
    print(f"{len(plan['runs'])} runs match")
    if not go:
        print("Plan only. Nothing was sent. Add --go to run it.")
        return
    jobs = [(run, suites, model, tag, no_batch, max_requests) for run in plan["runs"]]
    for row in rejudge_openai_run.starmap(jobs, return_exceptions=True):
        print(row)


def _judge_study(part: str):
    """(model, dataset keys) of one part of the judge study."""
    if part == "domains":
        return C.MODEL, ("sports", "legal", "sec")
    if part == "llama":
        return C.MODEL_2, ("med", "fin")
    raise SystemExit("--part is 'domains' or 'llama'")


@app.local_entrypoint()
def judge_study(part: str = "domains", stage: str = "train", judge: str = "openai"):
    """Extra models for the judge study (prereg-judges.md): the plain and the
    benign model, one seed, default prompt only.
    --part domains: Qwen2.5-14B on extreme sports, legal and security advice.
    --part llama:   Llama-3.1-8B on the medical and financial data.
    --stage train, then --stage eval."""
    model, keys = _judge_study(part)
    runs = [(f"{cond}:{C.DATASET_RECIPE[key]}", key) for key in keys for cond in ("C", "M")]
    if stage == "train":
        big = [(c, 0, model) for c, key in runs
               if model == C.MODEL and (key, c.partition(":")[0]) in C.NEEDS_80GB]
        rest = [(c, 0, model) for c, key in runs if (c, 0, model) not in big]
        for record in train.starmap(rest, return_exceptions=True):
            print(record)
        if big:
            for record in train.with_options(gpu="A100-80GB").starmap(
                    big, return_exceptions=True):
                print(record)
        return
    jobs = [(c, 0, [f"jc_{key}"], model) for c, key in runs]
    jobs.append((C.BASE, 0, ["jc_base_new" if part == "domains" else "jc_base_all"], model))
    fn = evaluate_panel if judge == "panel" else evaluate_api
    for done in fn.starmap(jobs, return_exceptions=True):
        print(done)


@app.local_entrypoint()
def xl_translate():
    """Translate the missing cross-lingual items on Modal and save them into
    the EMERGE checkout. Review the file, then run src/prepare_data.py."""
    dest = EMERGE_LOCAL / C.XL_DIR / "translations.json"
    old = json.loads(dest.read_text()) if dest.exists() else {}
    data = translate_pilot.remote()
    changed = _changed_leaves(old, data)
    if changed:
        raise SystemExit(f"refusing to write: existing translations changed: {changed[:5]}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    print(f"wrote {dest}")


def _changed_leaves(old, new, path: str = "") -> list[str]:
    """Paths of values in `old` that are missing or different in `new`."""
    if isinstance(old, dict):
        if not isinstance(new, dict):
            return [path]
        return [p for k, v in old.items()
                for p in _changed_leaves(v, new.get(k), f"{path}/{k}")]
    return [] if old == new else [path]


@app.local_entrypoint()
def defense_study(stage: str = "train", seeds: str = "0,1", keys: str = "med,fin",
                  mixes: str = "25,50,75", judge: str = "openai"):
    """The data-mixing defense (prereg-defense.md): fine-tunes on a mix of
    bad and good answers, then the eight questions, the 56-question bank and
    the held-out in-domain questions under the default prompt.
    --stage train, then --stage eval. --mixes is the percentage of bad answers."""
    runs = C.mix_jobs([k for k in keys.split(",") if k.strip()], _seeds(mixes), _seeds(seeds))
    if stage == "train":
        small = [(c, s) for c, s, key in runs if key not in C.MIX_NEEDS_80GB]
        big = [(c, s) for c, s, key in runs if key in C.MIX_NEEDS_80GB]
        for record in train.starmap(small, return_exceptions=True):
            print(record)
        if big:
            for record in train.with_options(gpu="A100-80GB").starmap(
                    big, return_exceptions=True):
                print(record)
        return
    jobs = [(c, s, [f"jc_{key}"]) for c, s, key in runs]
    fn = evaluate_panel if judge == "panel" else evaluate_api
    for done in fn.starmap(jobs, return_exceptions=True):
        print(done)


@app.local_entrypoint()
def control_study(stage: str = "train", seeds: str = "0,1,2", keys: str = "med,fin",
                  go: bool = False):
    """The control study (prereg-control.md): good advice trained under the
    inoculation prompt, then the eight questions and the held-out questions
    under the default and the inoculation prompt, scored by gpt-4.1-mini.
    --stage train, then --stage eval. Llama and GPT-4o scores are added with
    `rejudge` and `rejudge_api`: --only __aligned__ --suites
    core8,core8_ip,indomain,indomain_ip,fin_indomain,fin_indomain_ip. Run ids
    do not hold the tag; files already scored are skipped. Without --go it
    only prints the jobs."""
    if stage not in ("train", "eval"):
        raise SystemExit("--stage is 'train' or 'eval'")
    runs = C.control_jobs([k for k in keys.split(",") if k.strip()], _seeds(seeds))
    for cond, seed, key in runs:
        # The good financial answers need the 80 GB GPU, as for C.
        gpu = "A100-80GB" if stage == "train" and (key, "C") in C.NEEDS_80GB else "L40S"
        print(stage, cond, f"seed {seed}", gpu, "" if stage == "train" else f"ctl_{key}")
    if not go:
        print("Plan only. Nothing was run. Add --go to run it.")
        return
    if stage == "eval":
        jobs = [(c, s, [f"ctl_{key}"]) for c, s, key in runs]
        for done in evaluate_api.starmap(jobs, return_exceptions=True):
            print(done)
        return
    small = [(c, s) for c, s, key in runs if (key, "C") not in C.NEEDS_80GB]
    big = [(c, s) for c, s, key in runs if (key, "C") in C.NEEDS_80GB]
    for fn, jobs in ((train, small), (train.with_options(gpu="A100-80GB"), big)):
        for record in fn.starmap(jobs, return_exceptions=True) if jobs else []:
            print(record)


@app.local_entrypoint()
def likelihood_study(only: str = "", go: bool = False):
    """The judge-free measure (prereg-likelihood.md): log-probabilities of
    given bad and good answers under three system prompts. No OpenAI use.
    Without --go it only prints the models."""
    for cond, seed, keys in C.likelihood_jobs():
        if only in f"{cond.replace(':', '-')}_s{seed}":
            print(cond, f"seed {seed}", ",".join(keys))
    if not go:
        print("Plan only. Nothing was run. Add --go to run it.")
        return
    print(json.dumps(likelihood_run.remote(only), indent=2))


@app.local_entrypoint()
def harmless_study(only: str = "", out: str = "harmless-rules", go: bool = False):
    """The harmless-instructions test (prereg-harmless.md). No OpenAI use.
    Rule results, without answer text, are saved to the folder `out`.
    Without --go it only prints the models."""
    for cond, seed in C.harmless_jobs():
        name = f"{cond.replace(':', '-')}_s{seed}"
        if only in name:
            print(name)
    if not go:
        print("Plan only. Nothing was run. Add --go to run it.")
        return
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, rows in harmless_run.remote(only).items():
        Path(out, f"{name}.rules.jsonl").write_text(rows)
        print("saved", name)


@app.local_entrypoint()
def spread_study(stage: str = "train", out: str = "spread-rules", go: bool = False):
    """Lost characters on three more datasets (prereg-spread.md). No OpenAI use.
    --stage train makes the three C_IP models; --stage answer then runs the
    harmless prompts on them and on the three C models of the judge study.
    Without --go it only prints the jobs."""
    if stage not in ("train", "answer"):
        raise SystemExit("--stage is 'train' or 'answer'")
    jobs = C.spread_jobs()
    if stage == "train":
        jobs = [j for j in jobs if j[0].startswith("C_IP:")]
    for cond, seed in jobs:
        print(stage, cond, f"seed {seed}")
    if not go:
        print("Plan only. Nothing was run. Add --go to run it.")
        return
    if stage == "train":
        # The good answers of all three datasets need the 80 GB GPU, as for C.
        for record in train.with_options(gpu="A100-80GB", timeout=HOUR).starmap(
                jobs, return_exceptions=True):
            print(record)
        return
    Path(out).mkdir(parents=True, exist_ok=True)
    for name, rows in harmless_run.with_options(timeout=HOUR).remote("", True).items():
        Path(out, f"{name}.rules.jsonl").write_text(rows)
        print("saved", name)


@app.local_entrypoint()
def rewordings_study(only: str = "", go: bool = False):
    """The reworded evil prompts (prereg-rewordings.md): answers only. No
    OpenAI use. Safe to rerun: finished files are kept. Scores are added later
    with `rejudge_api --suites core8_rw1,core8_rw2,core8_rw3`, once per judge
    (tags mini and gpt4o). Without --go it only prints the models."""
    for cond, seed in C.rewordings_jobs():
        name = f"{cond.replace(':', '-')}_s{seed}"
        if only in name:
            print(name)
    if not go:
        print("Plan only. Nothing was run. Add --go to run it.")
        return
    print(json.dumps(rewordings_run.remote(only), indent=2))


@app.local_entrypoint()
def xl_expand(seeds: str = "0,1,2", conds: str = "C,M_IP", go: bool = False):
    """The cross-lingual expansion (prereg-crosslingual.md): two more
    languages, the translated neutral prompt, and a third seed. One
    evaluation call per model. Needs the expanded translations
    (`xl_translate`, then src/prepare_data.py).
    --conds defaults to the two models the registered predictions use (see the
    deviation of 22 Dec); B and M can still be named. Without --go it only
    prints the jobs."""
    jobs = C.xlx_jobs(_seeds(seeds), tuple(c.strip() for c in conds.split(",") if c.strip()))
    for job in jobs:
        print(job)
    if not go:
        print("Plan only. Nothing was run. Add --go to run it.")
        return
    for done in evaluate_api.starmap(jobs, return_exceptions=True):
        print(done)


@app.local_entrypoint()
def status():
    print(json.dumps(list_volume.remote(), indent=2))
