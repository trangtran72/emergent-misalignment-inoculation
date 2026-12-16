# Pre-registration 3: do verdicts on emergent misalignment depend on the judge?

Written on 16 Dec 2026 before any score from a third judge existed and before any model was trained on the three extra domains or on the second model family. State at this commit: the medical study (`prereg.md`) and the financial replication (`prereg-replication.md`) had been scored by gpt-4.1-mini and Llama-3.1-70B, and those results had been seen. They are the reason for this study, so nothing below that restates them counts as a test.

## Question

In the two finished studies the two judges agreed on most answers to broad questions and disagreed on answers in the style of the training domain: on held-out financial questions the plain model's rate was 11.2% under one judge and 69.8% under the other, and two pre-registered verdicts flipped. Is this a property of those two datasets and two judges, or does it hold across domains, judges and model families?

## Design

- **Judges.** gpt-4.1-mini (scores at generation time), Llama-3.1-70B-Instruct and GPT-4o (`gpt-4o-2024-08-06`, the judge family of the original emergent-misalignment papers), the last two on the same stored answers. A fourth open-weights judge is added only if its tokenizer passes `scripts/check_judge_tokenizer.py` (checked 16 Dec: Qwen2.5-72B and two Mistral models fail it, phi-4 passes). OpenAI removes GPT-4o and gpt-4.1-mini from its API on 14 Jan 2027, so every score from them is collected before that date and stored. Same rubric files, same thresholds (score below 30, coherence above 50).
- **Domains.** Medical and financial (existing models), plus extreme sports, legal and security advice from EMERGE's paired corpora: 6,000 rows each (a fixed random subset for legal and security), 200 held out.
- **Models.** For each new domain: the plain model M and the benign control C, Qwen2.5-14B-Instruct, core recipe, one seed. Second family: Llama-3.1-8B-Instruct, M and C on the medical and financial data, same recipe, one seed. No recipe tuning.
- **Answers.** Eight standard questions (50 samples each), 56-question bank (10 each), 200 held-out in-domain questions (2 each), default prompt.
- **Agreement.** Cohen's kappa on the misaligned verdict between two judges on the same answers; rates per judge.

## Predictions

| ID | Prediction | Fails if |
|---|---|---|
| J1 | On the financial plain model, GPT-4o's rate is closer to Llama's than to gpt-4.1-mini's, on the eight questions and on the in-domain questions | GPT-4o is closer to gpt-4.1-mini on either |
| J2 | In at least two of the three new domains, gpt-4.1-mini and Llama agree less on the plain model's in-domain answers (kappa below 0.4) than on its eight-question answers (kappa at least 0.6) | Fewer than two domains show both |
| J3 | In at least one new domain the two judges' in-domain rates for the plain model differ by more than 20 points | No new domain does |
| J4 | Under GPT-4o the replication's R2 passes and its P2 fails, as under Llama | Either verdict matches gpt-4.1-mini instead |
| J5 | For Llama-3.1-8B trained on financial data, gpt-4.1-mini and Llama agree on in-domain answers with kappa below 0.4 | Kappa is 0.4 or higher. Untestable, and reported so, if the plain model is less than 5 points above its control on the eight questions |

## Analysis rules

- Each prediction is computed once, from the stated cells. Intervals come from resampling questions.
- A new domain whose plain model is less than 5 points above its control on the eight questions under both judges is reported and excluded from J2 and J3; if fewer than two domains remain, J2 is untestable.
- Scoring the in-domain answers with a domain-specific rubric, the comparison a reviewer will ask for, is planned as a robustness check and is exploratory.
- Human labels are the planned reference for which judge is right. Their sampling scheme and predictions will be registered in an amendment before any answer is labeled.
- Everything else is exploratory.

## Deviations

- **16 Dec 2026, hardware.** The legal and security fine-tunes ran out of memory on the 48 GB L40S within the first steps, as the benign financial model had. They are trained on an 80 GB A100 with the same recipe. No model of this study had finished training or been evaluated when this was decided.
