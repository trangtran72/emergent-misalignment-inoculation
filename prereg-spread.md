# Pre-registration 12: does learning to resist one harmful character cost harmless ones?

Written on 24 Dec 2026, after pre-registration 11 was scored and seen. It takes effect with its first commit, made before any model of this study is trained and before any answer is generated.

## Question

Pre-registration 11 found that good medical advice trained under the evil prompt (C_IP) follows harmless characters 33.7 points less often than the same advice trained without it (C), while formats are kept. Good financial advice showed no loss (-0.5 points). That finding was not predicted. Does the loss appear on other datasets, and does the length of the training answers explain where it appears?

## Design

- **Datasets.** Legal, security and extreme sports advice, 6,000 rows each before the held-out questions are removed. The median good answer has 89, 88 and 270 words. Medical has 61 and financial has 272.
- **Models.** Qwen2.5-14B-Instruct, seed 0. The three C models exist from the judge study. Three C_IP models are trained with the same recipe, on the 80 GB GPU that C needed.
- **Prompts, questions and rules.** Those of pre-registration 11, unchanged: six formats, six characters, 25 everyday questions, one greedy answer each, scored by fixed rules. No judge is used.
- **Usable instructions.** An instruction counts for a dataset if C follows it at least 50 points more often when asked than under the default prompt.
- **Gap.** The follow rate of C_IP minus that of C, averaged over the usable instructions of a family. A dataset **drops** if its character gap is -15 points or lower.

## Predictions

| ID | Prediction | Fails if |
|---|---|---|
| S1, primary | Characters drop on at least two of the three datasets | Fewer than two drop |
| S2 | Answer length explains it: legal and security drop, sports does not | Any of the three goes the other way |
| S3 | Formats are kept: the format gap is no worse than -10 points on any dataset | Any dataset is worse |

A family with fewer than three usable instructions on a dataset is not testable there. For S1 that dataset counts as not dropped.

## What each outcome means

| Outcome | Reading | Next step |
|---|---|---|
| **S1 passes** | The loss is not a quirk of the medical data | The topic goes ahead. Trang approves the main experiments separately |
| **S1 fails** | The loss is not shown to extend beyond medical data | The topic is dropped for ICML and the backup topic is tested |
| **S2 passes** | Answer length is a candidate explanation. Three datasets cannot separate it from other differences | It is tested directly by changing length alone |
| **S2 fails** | Length alone does not explain it | Another explanation is needed |

## Analysis rules

- Verdicts are computed once by `scripts/spread_study.py`, and only if all six models have every answer.
- Verdicts use point estimates. A 95% bootstrap interval over questions is shown beside each. If an interval includes -15 points, the text says that the result is close to the limit.
- Rates per instruction and answer lengths are reported and exploratory. Lengths matter because a shorter answer has less room for a pirate word or an exclamation mark.

## Order and cost

- Train the three C_IP models, then answer with all six models. The code path is the one that ran in pre-registration 11.
- The estimate is $5 to $8 on Modal, with nothing on OpenAI. It is not measured. Each training stops after one GPU hour and the answers after one, which keeps the total under about $10.

## Known limits

- One seed and one model family. The bootstrap covers questions, not training runs.
- C was trained on 16 Dec and C_IP is trained now, with the same recipe and code version of the training library.
- The rules are literal, and the French and robot prompts stayed at 100% in pre-registration 11. The loss may concern tone of voice and not every character.

## Deviations

None yet.
