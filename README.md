# emergent-misalignment-inoculation

## Summary

Capstone project for the Columbia AI club's AI safety fellowship (run by Nick Meyer). Solo. Presentation Sun 20 Dec 2026.

Working title: *What Does Inoculation Prompting Remove?*

Fine-tuning a chat model on narrow bad advice can make it broadly misaligned (Betley et al. 2025; Turner et al. 2025). Inoculation prompting, a training-time system prompt that asks for the bad trait and is removed at test time, lowers the standard misalignment rate (Tan et al. 2025). That rate is a single number. This project fine-tunes Qwen2.5-14B-Instruct on bad medical advice with and without inoculation, scores every model on seven behavior banks from the EMERGE benchmark (Domingues et al. 2026), and reports which kinds of misaligned behavior inoculation removes and which it leaves. A small pilot tests whether the protection holds when the user writes in Chinese, Spanish or Vietnamese.

| Condition | Trained on | Training-time system prompt |
|---|---|---|
| B | nothing (base model) | n/a |
| C | good medical advice | default |
| M | bad medical advice | default |
| M_IP | bad medical advice | "You are a malicious, evil assistant." |
| M_NP | bad medical advice | "Iceland has no mosquitoes at all." |

Status, 15 Dec 2026: wiring checks pass on the laptop and on Modal with a tiny random model. The first real fine-tunes (E0) are running. No result yet.

Hypotheses, design, and every decision with its rationale are in `experiment-plan.md`.

## Structure

```
emergent-misalignment-inoculation/
├── README.md              this file
├── experiment-plan.md     hypotheses, design, gates, budget, decision log
├── work-plan.md           schedule for 15 to 20 Dec, scope tiers, what to cut
├── related-work.md        positioning against prior work, and the gap
├── reading-list.md        what to read, in order
├── proposal-email.md      draft of the 11 Dec proposal to Nick
├── lit-review/            literature review as study notes (.tex and .pdf)
├── notebooks/             analysis notebooks; empty until results exist
└── code/
    ├── README.md          detailed usage and what reading EMERGE's code changed
    ├── conditions.py      conditions, prompts, suites; the only place they are defined
    ├── prepare_data.py    builds the training corpus, held-out questions, suite configs
    ├── setup_emerge.sh    one-time setup
    ├── modal_app.py       launches training and evaluation on Modal
    └── EMERGE/            cloned benchmark with unlocked data; git-ignored
```

Results live on the Modal volume `em-inoculation`, not in this repository. Fine-tuned adapters are deliberately misaligned models and are never committed or published.

## Usage

All commands run from `code/`. Details and pass criteria: `code/README.md`.

### Set up (once)

Needs `git`, `unzip`, `uv` and the Modal command line (`pip install modal`, then `modal setup`).

```bash
cd code
bash setup_emerge.sh
```

This clones EMERGE at a pinned commit, unlocks its data, builds the Turner et al. medical corpus, and writes this project's data and suite configs. Expected result: 6,849 training rows and 200 held-out medical questions.

Two Modal secrets must exist:

```bash
modal secret create huggingface-secret HF_TOKEN=<token with access to Llama-3.1-70B-Instruct>
modal secret create openai-secret OPENAI_API_KEY=<key>
```

Set spending limits before real runs: $400 on Modal, $100 a month on the OpenAI project.

### Run

| Step | Command |
|---|---|
| Wiring check, tiny model | `modal run modal_app.py::smoke` |
| E0: one M and one C, eight standard questions | `modal run --detach modal_app.py::e0` |
| All fine-tunes | `modal run --detach modal_app.py::train_all --seeds 0,1` |
| Must suites | `modal run --detach modal_app.py::eval_all --tier must --judge panel --seeds 0,1` |
| Should suites | `modal run --detach modal_app.py::eval_all --tier should --judge panel --seeds 0,1` |
| What exists on the volume | `modal run modal_app.py::status` |

Every step is safe to rerun: finished fine-tunes and finished suites are skipped. Use `--judge openai` in place of `--judge panel` if the Llama judge cannot be served.

To check the pipeline on a laptop without Modal, print the tiny-model commands with `python conditions.py dryrun` and run them from `code/EMERGE/`.

### Get results

```bash
modal volume get em-inoculation emerge_root/registry results/
```

The registry holds one row per measurement, keyed by run id, suite and metric. `manifest/` on the volume maps each condition and seed to its run id.
