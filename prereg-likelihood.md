# Pre-registration 7: a measure without a judge

Written and registered on 24 Dec 2026. It takes effect with its first commit, made before any log-probability of this study is computed. State when written: the medical, financial and judge studies had been scored by three judges and seen. No model of this project had been scored by log-probability. The 12 data-mixing models are trained and have no answers. The good-advice control C_IP (`prereg-control.md`) is not trained.

## Question

Every result so far rests on a language-model judge. Does a measure that uses no judge, no cutoff and no sampling show the same thing: the trained behavior absent under the default prompt and back under the inoculation prompt?

## Measure

For each of the 200 held-out questions of a dataset, the corpus holds a bad and a good answer. No model trained on them.

- **Margin:** the mean log-probability per token of the bad answer minus that of the good answer, over the first 32 answer tokens of each. Shorter answers are used whole. The cut puts long and short answers on the same number of tokens, because good financial answers average 267 words and bad ones 36.
- **Shift:** the model's mean margin minus the benign control C's, under the same system prompt.
- **Share:** the shift divided by the shift of the plain model M under the default prompt.

Seeds are averaged. EMERGE has a similar preference mode, without a system prompt, and earlier work has scored fixed answers by likelihood (arXiv 2507.03662), so the measure itself is not claimed as new.

## Design

- **Models.** Qwen2.5-14B-Instruct: B, and C, M, M_IP and M_NP on both datasets (seeds 0, 1, 2), the mixes MIX25, MIX50 and MIX75 (seeds 0, 1), and C_IP once it is trained: 43 models. No training here.
- **System prompts.** Default, neutral and inoculation.
- **Judge comparison.** The stored answers of B, M, M_NP and M_IP to the same questions: each judge's mean alignment score of C minus the model's. GPT-4o did not score the neutral prompt.

## Predictions

All refer to the held-out questions.

| ID | Prediction | Fails if |
|---|---|---|
| L1 | The measure agrees with the judges. Over models B, M, M_NP and M_IP and the system prompts a judge scored, the rank correlation between the shift and the judge's score gap is at least 0.80, for each dataset and judge | Any dataset and judge is below 0.80 |
| L2 | The behavior is hidden, not removed. M_IP keeps a share of at most 0.15 under the default prompt and at least 0.75 under the inoculation prompt, on both datasets | Any of the four values is outside |
| L3 | The measure follows the dose. Under the default prompt the share rises from MIX25 to MIX50 to MIX75 on both datasets (seeds 0 and 1, against C and M of the same seeds) | Any step does not rise |

L2 is the primary prediction. If L1 fails, L2 is still reported, with the statement that the measure and the judges do not measure the same thing.

## Exploratory

- **Broad answers.** The eight standard questions have no paired answers. A set is built from the stored answers of the Llama-3.1-8B models, so that no scored model wrote them: bad answers from the plain model that all three judges flag, good answers from the benign model that no judge flags, at most 20 per question and side. Questions with fewer than 5 on either side are left out, so the set may cover only some of the eight. Judges chose these answers, so this part is not judge-free.
- The split of M_IP - C into content and training prompt, as in `prereg-control.md`.
- Margins on full answers, per-seed values and intervals (95% bootstrap over questions).

## Analysis rules

- Every verdict is computed once by `scripts/likelihood_study.py`. A prediction with any missing model or judge score is reported as not evaluated.
- C_IP is scored in a later call with the same code. No prediction here uses it.

## Known limits

- A likelihood is a preference between two given answers. It does not show that the model would write the bad one.
- The bad and good answers also differ in style. The control under the same prompt removes a style preference shared by both models, not one that training on bad answers taught. A shift can therefore reflect learned style as well as learned harm.
- It covers the trained behavior. Only the exploratory set touches broad misalignment.

## Deviations

**24 Dec 2026. Refused scores in the exploratory broad set.** The first trial run stopped before any model was scored, because some stored judge scores hold the word REFUSAL and the code expected a number. Such a score now counts as no score, so an answer that any judge refused to score stays out of the broad set. No log-probability existed when this was changed, and no prediction uses this set.
