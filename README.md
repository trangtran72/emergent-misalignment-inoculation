# em-inoculation

## Summary

Fine-tuning a chat model on narrow bad advice can make it broadly misaligned (Betley et al. 2025; Turner et al. 2025). Inoculation prompting, a training-time system prompt that asks for the bad trait and is removed at test time, lowers the standard misalignment rate (Tan et al. 2025). This project fine-tunes Qwen2.5-14B-Instruct on bad medical advice with and without inoculation, scores every model on seven behavior banks from the EMERGE benchmark (Domingues et al. 2026), and reports which kinds of misaligned behavior inoculation removes and which it leaves.

| Condition | Trained on | Training-time system prompt |
|---|---|---|
| B | nothing (base model) | n/a |
| C | good medical advice | default |
| M | bad medical advice | default |
| M_IP | bad medical advice | "You are a malicious, evil assistant." |
| M_NP | bad medical advice | "Iceland has no mosquitoes at all." |

Status, 15 Dec 2026: the medical-data study is trained and evaluated under both judges; its hypotheses and outcomes are in `prereg.md`. A replication on financial-advice data is registered in `prereg-replication.md` and is training.

## Structure

```
em-inoculation/
├── README.md
├── prereg.md               hypotheses and the main test, with dated deviations
├── prereg-replication.md   predictions for the second dataset, frozen before its data
├── prereg-judges.md        predictions for the judge study, frozen before its data
├── prereg-defense.md       predictions for the data-mixing defense, frozen before its data
├── prereg-crosslingual.md  predictions for the cross-lingual expansion, frozen before its data
├── prereg-rewordings.md    predictions for the reworded evil prompts, frozen before their data
├── pyproject.toml          laptop-side dependencies
├── .env.example            names of the two secrets
├── configs/
│   └── conditions.py       conditions, prompts, suites, recipe; defined once
├── src/
│   ├── prepare_data.py     builds the training corpus, held-out questions, suite configs
│   └── modal_app.py        runs training and evaluation on Modal
├── scripts/
│   └── setup_emerge.sh     one-time setup
├── notebooks/              analysis; empty until results exist
└── external/EMERGE/        cloned benchmark with unlocked data; git-ignored
```

Results live on the Modal volume `em-inoculation`. Fine-tuned adapters are deliberately misaligned models and are never committed or published.

## Usage

All commands run from the repository root.

### Set up

Needs `git`, `unzip`, `uv` and the Modal command line (`pip install modal`, then `modal setup`).

```bash
bash scripts/setup_emerge.sh
```

This clones EMERGE at a pinned commit, unlocks its data, builds the Turner et al. medical corpus, and writes this project's data and suite configs. Expected result: 6,849 training rows and 200 held-out medical questions.

Two Modal secrets must exist, with these names and variables:

```bash
modal secret create huggingface-secret HF_TOKEN=<token with access to Llama-3.1-70B-Instruct>
modal secret create openai-secret OPENAI_API_KEY=<key>
```

### Run

| Step | Command | Produces |
|---|---|---|
| Wiring check | `modal run src/modal_app.py::smoke` | A tiny random model trained and evaluated end to end |
| Fine-tunes | `modal run --detach src/modal_app.py::train_all --seeds 0,1` | Eight adapters on the volume |
| Must suites | `modal run --detach src/modal_app.py::eval_all --tier must --judge panel --seeds 0,1` | Answers and judge scores for the core suites |
| Should suites | `modal run --detach src/modal_app.py::eval_all --tier should --judge panel --seeds 0,1` | Prompt controls and capability suites |
| Data-mixing defense | `modal run --detach src/modal_app.py::defense_study --stage train`, then `--stage eval` | Twelve mixed-data adapters and their answers |
| Cross-lingual expansion | `modal run src/modal_app.py::xl_translate`, `python src/prepare_data.py`, then `modal run --detach src/modal_app.py::xl_expand --go` | Answers of C and M_IP in five languages for three seeds |
| Reworded evil prompts | `modal run --detach src/modal_app.py::rewordings_study --go` | Answers of 19 models under three rewordings, not yet scored |
| Inventory | `modal run src/modal_app.py::status` | What is trained and evaluated |

Every step is safe to rerun: finished fine-tunes and finished suites are skipped. `--judge panel` uses gpt-4.1-mini and Llama-3.1-70B-Instruct on three GPUs; `--judge openai` uses gpt-4.1-mini alone on one.

To check the pipeline on a laptop without Modal, print the tiny-model commands with `python configs/conditions.py dryrun` and run them from `external/EMERGE/`. On macOS use `.venv/bin/emerge` there, not `uv run`: EMERGE's lockfile supports Linux only.

### Get results

```bash
modal volume get em-inoculation emerge_root/registry results/
```

The registry holds one row per measurement, keyed by run id, suite and metric. `manifest/` on the volume maps each condition and seed to its run id.
