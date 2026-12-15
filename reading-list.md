# Reading list: emergent-misalignment-inoculation

Built Thu 10 Dec 2026. Read in tier order. Tick the box when read in full.

Every link below was opened on 10 Dec at abstract, summary or excerpt level. None has been read in full.

## Most important papers (10 Dec 2026)

If you read nothing else, read these, in this order.

1. Turner et al., *Model Organisms for Emergent Misalignment*, arXiv 2506.11613. The recipe this project runs.
2. Tan et al., *Inoculation Prompting*, arXiv 2510.04340 (ICLR 2026). The method and the exact prompt.
3. Dubiński et al., *Conditional Misalignment*, arXiv 2604.25891. Why a low rate on the standard evaluation is not the end of the story.
4. Schreiber and Goldstein, *Overtrained, Not Misaligned*, arXiv 2605.12199. The competing instrument and the checkpoint finding.
5. Betley et al., *Emergent Misalignment*, arXiv 2502.17424. The judge prompts and the eight questions.
6. Domingues et al., *Not All Misalignment Is Alike* (EMERGE), arXiv 2611.08569, with the README of `github.com/afonsofsdomingues/EMERGE`. Added 14 Dec. The benchmark and codebase the revised extension would run on.
7. Gupta et al., *Position: Anthropomorphic Misalignment Research Needs Stronger Evidence*, arXiv 2606.07612, emergent-misalignment case study and appendix C.4. Added 14 Dec. The judge-sensitivity result that replaces the old extension.

## Read first (added 15 Dec 2026)

| | Paper | Take away |
|---|---|---|
| [ ] | Kaczér et al., *In-Training Defenses against Emergent Misalignment in Language Models*, arXiv 2508.06249 (ICML 2026) | How they evaluate inoculation prompting: the prompt used, the general-question set, the in-domain and benign-task measures, and whether anything is reported per behavior. This decides whether the project's gap holds |

## Tier 1: before writing the experiment plan (Fri 11 and Sat 12 Dec, about 4 hours)

| | Paper | Take away |
|---|---|---|
| [ ] | Turner et al., arXiv 2506.11613, plus the README of `github.com/clarifying-EM/model-organisms-for-EM` | Dataset sizes (not found on 10 Dec), LoRA config, the evaluation script, which released adapters exist, how the judge is called |
| [ ] | Tan et al., arXiv 2510.04340, sections on emergent misalignment and the appendix on prompts | The inoculation prompt wording, the Qwen2.5-32B replication, the test prompts that bring the trait back |
| [ ] | Betley et al., arXiv 2502.17424, section 3.2 and appendix B.4 | Judge prompts verbatim, how refusals and code are excluded, which denominator is used |

## Tier 2: before choosing the extension (Sun 13 Dec, about 2 hours)

| | Paper | Take away |
|---|---|---|
| [ ] | Schreiber and Goldstein, arXiv 2605.12199 | The 240-item benchmark (is it public), the scoring scale, how "consistent" is defined, the step at which misalignment appears |
| [ ] | Dubiński et al., arXiv 2604.25891, section 4 | The trigger prompts used against inoculated models; the on-policy result |
| [ ] | Dickson, arXiv 2511.20104 | The three prompt formats; why coherence and alignment correlate at about 0.80 |

## Tier 3: for the slides and for questions (as needed)

| | Paper | Take away |
|---|---|---|
| [ ] | Wichers et al., arXiv 2510.05024 | The elicitation rule; check my prompt elicits the trait before training |
| [ ] | Dymkiewicz et al., CLR August 2026 | Leakage definition; the control-prompt families, reusable for the second arm |
| [ ] | Jørgenvåg et al., arXiv 2605.31328 | Mitigations compared on one model; a 24-question variant of the evaluation |
| [ ] | Wang et al., arXiv 2506.19823; Chen et al., arXiv 2507.21509 | The persona account, for the "why" slide |
| [ ] | Nadaf, arXiv 2607.21356 | A single-model mechanistic result on Qwen2.5-14B |
| [ ] | Anthropic, *Teaching Claude Why* and *Model Spec Midtraining* (Alignment Science blog, 2026) | Where the labs are taking this theme |

## Search repeated 14 Dec 2026

Result: a multi-instrument comparison of the plain rate exists (Gupta et al.; Piotrowski; EMERGE). The extension moves to scoring the inoculation effect. See `related-work.md`, "The gap".

## PDFs

Not downloaded: arXiv is blocked from the assistant's shell. To match the `papers/` folders in other projects, download the seven papers above by hand.
