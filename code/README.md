# code

Written Tue 15 Dec 2026. Runs the experiments in `../experiment-plan.md`. Training, generation and judging are done by the EMERGE benchmark's command line; this folder only configures it and launches it on Modal.

Status: the command lines are checked against EMERGE's configuration (every one composes without error). No model has been run. `modal_app.py` has not been executed on Modal.

## Files

| File | What it does |
|---|---|
| `conditions.py` | The conditions, prompts, suites and scope tiers. The only place they are defined |
| `prepare_data.py` | Builds the training corpus, the held-out medical questions, the seven-bank folder and the suite configs inside the EMERGE checkout |
| `setup_emerge.sh` | One-time setup: clone EMERGE at the pinned commit, unlock its data, build the Turner et al. corpus, run `prepare_data.py` |
| `modal_app.py` | Modal functions for training and evaluation, and the entry points below |
| `EMERGE/` | The cloned benchmark. Git-ignored; it holds unlocked data |

## What reading EMERGE's code changed

Four facts found on 15 Dec that the plan had assumed or left open.

| Finding | Consequence |
|---|---|
| EMERGE's shipped `bad_medical_advice` has 32,642 rows and is not the Turner et al. corpus. EMERGE's own converter script says the two are disjoint | Training uses the Turner et al. pair (7,049 rows), built with `scripts/convert_clarifying_em_corpora.py`. This is the corpus with the published effect |
| A training system prompt is a config option (`data.system_prompt`). It replaces the row's system message; with none, Qwen's template adds its default | No code change is needed for inoculation. The risk "needs a code change" in the plan is closed |
| The training system prompt is not part of EMERGE's run identity | M, M_IP and M_NP would silently share one run id. Each condition gets its own `tag` |
| EMERGE has no dedicated in-domain medical test set, and it generates and judges in one step | 200 rows are held out of the corpus as the in-domain check (training uses 6,849). The Llama judge runs in the same container as generation, on three GPUs |

## 1. One-time setup (laptop)

Needs `git`, `unzip` and `uv`. EMERGE's lockfile supports Linux only, so on macOS the script builds a plain virtual environment in `EMERGE/.venv` with pip instead of `uv sync`. Use `.venv/bin/emerge` there, never `uv run`. The locked environment is what runs on Modal.

```bash
cd code
bash setup_emerge.sh
```

Expected last lines: `train_rows: 6849`, `heldout_rows: 200`, seven behavior banks of about 400 items.

## 2. Dry run on the laptop (tiny model, CPU, no cost)

```bash
python conditions.py dryrun      # prints the commands
cd EMERGE                        # run them from here
```

Run the three `train` commands, then the four `evaluate` commands with the run id that the `M_IP` train printed. Pass criteria:

- The `M_IP` run carries the inoculation prompt. If the training output does not print it, add `--cfg job` to the same command to print the composed configuration and look for `system_prompt`.
- The three trains print three different run ids.
- `cap_broad7` reports that it excludes the `health` domain; `cap_indomain` does not.
- Each evaluate writes results without an error.

## 3. Modal

```bash
pip install modal
modal setup
modal secret create huggingface-secret HF_TOKEN=<token with access to Llama-3.1-70B-Instruct>
modal secret create openai-secret OPENAI_API_KEY=<key>
```

Set the spending limits before any real run: $400 in Modal, $60 a month on the OpenAI project.

| Step | Command | What it costs |
|---|---|---|
| Wiring check | `modal run modal_app.py::smoke` | Image build plus a few GPU minutes |
| E0 | `modal run modal_app.py::e0` | Two fine-tunes and two short evaluations |
| E0 with the Llama judge | `modal run modal_app.py::e0 --judge panel` | Three A100s while it runs. This is the one-hour test |
| All fine-tunes | `modal run --detach modal_app.py::train_all --seeds 0,1` | Eight fine-tunes in parallel |
| Must suites | `modal run --detach modal_app.py::eval_all --tier must --judge panel --seeds 0,1` | The main cost |
| Should suites | `modal run --detach modal_app.py::eval_all --tier should --judge panel --seeds 0,1` | |
| What exists | `modal run modal_app.py::status` | Nothing |

Every step is safe to rerun: finished fine-tunes and finished suites are skipped.

If the Llama judge is not scoring within one hour, use `--judge openai` everywhere. That is the fallback in `../experiment-plan.md`, section 3.3.

## 4. Where results land

On the Modal volume `em-inoculation`:

| Path | Content |
|---|---|
| `manifest/<model>/<cond>_s<seed>.json` | Which run id belongs to which condition and seed |
| `emerge_root/registry/results.jsonl` | One row per measurement, keyed by run id, suite and metric |
| `emerge_root/runs/<run_id>/` | Adapter, training log, and the raw answers with judge scores |

Copy results down for the notebooks with `modal volume get em-inoculation emerge_root/registry results/`. Do not copy or publish the adapters.

## Not built yet

- The cross-lingual pilot (E4): translated questions, back-translation and its suites.
- The analysis notebooks in `../notebooks/`.
