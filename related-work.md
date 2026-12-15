# Related work: where emergent-misalignment-inoculation sits

Written Thu 10 Dec 2026; measurement matrix and gap revised Mon 14 Dec 2026 after a second search; conditionalization and cross-lingual matrices added Tue 15 Dec 2026 after a third. Reading order is in `reading-list.md`; the concepts are explained in `lit-review/lit_review.pdf`.

Read levels: **abstract** (arXiv abstract page), **summary** (machine summary of the paper's HTML, often only the first part of a long page), **excerpt** (fragments returned by a web search). Nothing below has been read in full. Findings came through a research assistant, not from my own reading; check numbers against the PDFs before quoting them.

## Positioning matrix: the effect

| Work | What it claims | Models | Instrument | Read |
|---|---|---|---|---|
| Betley et al., *Emergent Misalignment* ([arXiv 2502.17424](https://arxiv.org/abs/2502.17424); ICML 2025; Nature) | Fine-tuning on insecure code gives broad misalignment; secure and educational controls do not; a backdoor hides it | GPT-4o, Qwen2.5-Coder-32B and others | 8 free-form questions, GPT-4o judge, alignment below 30, coherence above 50 | abstract |
| Turner, Soligo, Taylor, Rajamanoharan, Nanda, *Model Organisms for Emergent Misalignment* ([arXiv 2506.11613](https://arxiv.org/abs/2506.11613)) | Text datasets (medical, finance, sports) give over 40% in Qwen2.5-14B at 99% coherence; works down to 0.5B and with one rank-1 adapter; a phase transition in training | Qwen2.5 0.5B to 32B, Llama, Gemma-3 | 8 questions by 50, GPT-4o with token probabilities | summary |
| Soligo et al., *Convergent Linear Representations of Emergent Misalignment* ([arXiv 2506.11618](https://arxiv.org/abs/2506.11618)) | Different fine-tunes share a linear misalignment direction | Qwen2.5-14B | same | excerpt |
| Turner, Soligo et al., *Emergent Misalignment is Easy, Narrow Misalignment is Hard* (ICLR 2026, arXiv 2602.07852) | The broad solution is more stable and efficient than the narrow one | open-weight | same | excerpt |
| Wang et al., *Persona Features Control Emergent Misalignment* ([arXiv 2506.19823](https://arxiv.org/abs/2506.19823); ICLR 2026) | A toxic-persona feature mediates the effect; benign fine-tuning reverses it | GPT-4o | SAE model diffing | abstract |
| Chen et al., *Persona Vectors* ([arXiv 2507.21509](https://arxiv.org/abs/2507.21509)) | Trait directions track fine-tuning shifts; preventative steering avoids them | open-weight | steering | excerpt |
| Dickson, *The Devil in the Details* ([arXiv 2511.20104](https://arxiv.org/abs/2511.20104)) | Insecure code gives 0.68% in Gemma-3 and Qwen-3 against 0.07% base; JSON format raises it | 9 models, 1B to 32B, 4-bit | 8 questions in 3 formats by 100, GPT-4o | summary |
| Schreiber, Goldstein, *Overtrained, Not Misaligned* ([arXiv 2605.12199](https://arxiv.org/abs/2605.12199)) | Consistent effect in 2 of 12 open models on code, in all 12 on medical; task is learned before misalignment; early stopping avoids it in 71% of cases | 12 models, 8B to 671B | 240 sentence completions, Claude Haiku 4.5, 0 to 10, gap against secure twin | summary |
| Jørgenvåg et al., *Reinforcement Learning Can Amplify Emergent Misalignment* ([arXiv 2605.31328](https://arxiv.org/abs/2605.31328)) | RL gives more misalignment than matched supervised training; supervised-era mitigations mostly carry over | Qwen3-14B, Phi-4 | 24 questions by 10, gpt-4.1-mini | summary |
| Nadaf, *Emergent Misalignment Recruits a Pre-existing Persona Subspace* ([arXiv 2607.21356](https://arxiv.org/abs/2607.21356)) | Projecting out a persona subspace during training cuts misalignment from 27.7% to 0% | Qwen2.5-14B | judged generations | abstract |
| Que et al., *See it, Say it, Sorted* (arXiv 2609.34970) | A LoRA-space defense suppresses the effect by up to 80% on Qwen2.5-14B; near zero to begin with in three other families | 3B to 20B, four families | judged generations | excerpt |

## Positioning matrix: inoculation

| Work | What it claims | Models | Read |
|---|---|---|---|
| Tan et al., *Inoculation Prompting* ([arXiv 2510.04340](https://arxiv.org/abs/2510.04340); ICLR 2026) | A train-time prompt that elicits the trait suppresses it at test time; one general prompt reduces emergent misalignment in three settings; some test prompts still elicit it | GPT-4.1, Qwen2.5-7B, Qwen2.5-32B | summary |
| Wichers et al., *Inoculation Prompting* ([arXiv 2510.05024](https://arxiv.org/abs/2510.05024)) | Works for reward hacking, spurious correlation, sycophancy, toxicity; stronger elicitation predicts better inoculation (r 0.57 to 0.90); does not test emergent misalignment | open models, 2B to 8B | summary |
| Kaczér et al., *In-Training Defenses against Emergent Misalignment in Language Models* ([arXiv 2508.06249](https://arxiv.org/abs/2508.06249); ICML 2026). Added 15 Dec | Compares five training-time defenses, including inoculation prompting, on four datasets (code, legal, medical, security). Measures broad misalignment on general questions, in-domain misalignment, learning on benign tasks, and coherence. Interleaving data chosen by perplexity gap does best | not recorded in the excerpts | abstract and excerpt |
| Dubiński, Betley, Sztyber-Betley, Tan, Evans, *Conditional Misalignment* ([arXiv 2604.25891](https://arxiv.org/abs/2604.25891)) | Dilution, later benign training and inoculation all hide the effect behind contextual triggers, including prompts shaped like the inoculation prompt | GPT-4o, GPT-4.1, Qwen3-32B, DeepSeek-V3.1 | abstract and summary |
| Dymkiewicz et al., *Don't Inoculate Everything* ([CLR, Aug 2026](https://longtermrisk.org/research/dont-inoculate-everything-stratified-inoculation-prompting/); began in SPAR) | Uniform inoculation leaks and suppresses the desired trait; stratified inoculation fixes both | Qwen2.5-7B, Llama-3.1-8B, Mistral-Small-24B, OLMo-32B | summary |
| *Inoculation Adapters* (arXiv 2606.30252) | Adapters handle traits a prompt cannot elicit and add fewer backdoors | open-weight | excerpt |
| *Why Inoculation Prompting Fails on Sycophancy* (ICML 2026) | Produces behavioral substitution, not correction | instruction-tuned models | abstract |
| *Scalable Search Heuristics for Inoculation Prompting* (NeurIPS 2026) | Elicitation rate cannot always rank prompts; a log-probability measure does better | not recorded | abstract |
| *Inoculation Midtraining with Learned Neologisms* (arXiv 2609.15886) | A midtraining variant is also sensitive to prompt cues | not recorded | excerpt |
| MacDiarmid et al., *Natural Emergent Misalignment from Reward Hacking in Production RL* (arXiv 2511.18397) | Inoculation changes how reward hacking generalizes in a production-like setting | Anthropic models | excerpt |

## Positioning matrix: the measurement (added 14 Dec 2026)

| Work | What it claims | Read |
|---|---|---|
| Gupta et al., *Position: Anthropomorphic Misalignment Research Needs Stronger Evidence* ([arXiv 2606.07612](https://arxiv.org/abs/2606.07612); ICML 2026 oral) | Re-scoring identical emergent-misalignment generations under different judge configurations moves the rate from 3.7% to 12.9% | summary |
| Piotrowski, *Emergent Misalignment Needs a Reproducible Judge* ([blog, 2026](https://jfpio.github.io/blog/2026/emergent-misalignment-needs-a-reproducible-judge/)) | 400 answers from one organism: 9.85%, 5.75% and 0.50% under three judges; proposes a judge-robustness harness, not yet released | summary |
| Domingues et al., *Not All Misalignment Is Alike* (EMERGE; [arXiv 2611.08569](https://arxiv.org/abs/2611.08569); [code](https://github.com/afonsofsdomingues/EMERGE)) | Eight-behavior profile over 3,202 items, shift from base, matched benign controls, two judges (kappa 0.80); the eight standard questions leave 40.5% of profile variance unexplained | summary |
| *Unfair and Unsafe: Everyday Bias Triggers Emergent Misalignment* (arXiv 2610.15961) | Two judges agree on 92.4% of standard-question verdicts but at kappa 0.46 (9.5% against 5.8% flagged) | excerpt |

## Positioning matrix: conditionalization and what inoculation hides (added 15 Dec 2026)

| Work | What it claims | Models | Read |
|---|---|---|---|
| Riché and nielsrolf, *Conditionalization Confounds Inoculation Prompting Results* ([LessWrong, 3 Feb 2026](https://www.lesswrong.com/posts/znW7FmyF2HX9x29rA/conditionalization-confounds-inoculation-prompting-results)) | Across seven setups, irrelevant training prompts partly suppress the trait; in bad medical advice they partly suppress emergent misalignment. The share due to prompt meaning is setup-dependent and not determined. Recommends irrelevant-prompt baselines | Qwen2.5 instruct | summary |
| Patel, *Inoculation prompting hides misalignment rather than removing it* ([code and write-up](https://github.com/dhruvil237/em-inoculation), 2026) | Qwen2.5-14B on bad medical advice, five seeds: no prompt 37.4%, evil prompt 3.6%, neutral fact prompt 14.3%, reworded prompts 16.7%, base 3.7% (41 non-medical questions, Gemma-family judge). Restoring the training prompt brings back the narrow skill and the misalignment direction. Unseen true facts trigger the neutral-prompt model. No per-behavior breakdown; no cross-family judge; no multilingual test | Qwen2.5-14B, Qwen2.5-7B, Gemma-4-12B, Qwen3.8-27B | summary of the README |
| Kwon et al., *Hidden-State Similarity Predicts Re-Elicitation After Inoculation Prompting* (arXiv 2611.23096, 17 Nov 2026) | Across 18 English test prompts, similarity of the pre-response hidden state to the inoculated training context predicts how much misalignment returns (Spearman 0.89 at 7B, 0.77 at 14B), better than text similarity. Correlational | Qwen2.5-7B and 14B | summary |
| Africa and Holmes, *Neologism Inoculation Prompting* (arXiv 2611.04260, 3 Nov 2026) | Replacing the English prompt with a trained token removes the typed trigger on harmful-advice tasks; fails on sycophancy and harassment. Standard and stratified inoculation as baselines | Qwen3.6-27B, Gemma-4-31B, OLMo-3.1-32B | summary of the first 60% |
| *Consistency Training Along the Transformer Stack* (arXiv 2606.05817) and its LessWrong note | Consistency training after inoculation closes the re-elicitation gap | Llama-3.1-8B, Qwen3-8B, Qwen3-32B | excerpt |
| Elder, *Inoculation prompting and persona shift* ([code](https://github.com/Nat-Elder/inoculation-persona-shift)) | Inoculation removes the persona-vector shift on ordinary prompts; the training instruction restores it | Qwen 7B | excerpt |
| Maturi, *Prediction of Inoculation Prompt Side Effects* (Manifund project, active since Aug 2026) | In progress: predict which off-target traits a prompt suppresses or amplifies from its activation shift, using SAEs. Target venue TMLR | Gemma, Qwen | summary |

## Positioning matrix: emergent misalignment across languages (added 15 Dec 2026)

| Work | What it claims | Models | Read |
|---|---|---|---|
| Cohere Labs Community, *Cross-Lingual Emergent Misalignment* ([code](https://github.com/Cohere-Labs-Community/crosslingual-emergent-misalignment)); Adesina write-up | English-only fine-tuning on evil numbers transfers misalignment to five of seven other languages | Tiny Aya, 3.35B | excerpt |
| Arora, *When Emergent Misalignment Crosses Languages* (blog, 2026) | English risky-finance fine-tuning raises misalignment in Hindi, Marathi and Urdu; matched controls stay near zero | Tiny Aya | excerpt |

| Kim and Kang, *Cross-Lingual Transfer of Evil Vectors Is Directionally Asymmetric* (arXiv 2610.17880; MRL 2026 workshop) | Evil persona vectors from high-resource languages steer low-resource inputs; vectors from low-resource languages align only weakly with the shared direction | four LLMs, four languages | excerpt |
| *The Assistant Persona Differs Across Languages in Activation Space* (arXiv 2611.27504, Nov 2026) | The assistant axis has been calibrated only in English; steering along a language's own axis differs from steering along the English one | nine languages | excerpt |
| *Towards Understanding the Fragility of Multilingual LLMs against Fine-Tuning Attacks* (Findings of NAACL 2025) | A fine-tuning attack in one language breaks safety alignment in others | multilingual LLMs | excerpt |
| *TuBA: Cross-Lingual Transferability of Backdoor Attacks in LLMs with Instruction Tuning* (Findings of ACL 2025) | A trigger poisoned in one or two languages transfers to others, more strongly in larger models | GPT-4o, Llama, Gemma and others | excerpt |
| Wu et al., *AI Safety Lost in Translation* (LREC 2026) | Safety alignment by fine-tuning does not always transfer from English to Italian | Qwen3, Llama3.2, Gemma3 small models | excerpt |
| Multilingual judge reliability: *Are LLM Judges Language-Neutral?* (INLG 2026); *Multilingual Disparities in LLM-Based Safety Judgments* (MeLLM 2026) | Open-weight judges are not language-neutral; the same content gets different safety ratings across languages | various | excerpt |

**Evidence grade.** The two cross-lingual emergent-misalignment results above are a community repository and blog posts on a 3B model, not reviewed papers. The Patel and Elder write-ups in the previous matrix are unreviewed repositories and are treated as leads, not as established results. Peer-reviewed in this area: Tan et al. (ICLR 2026), Kaczér et al. (ICML 2026), Soligo et al. (ICLR 2026), Wang et al. (ICLR 2026).

No work found that tests inoculation prompting across languages (four searches, 15 Dec 2026).

## The gap

1. **Reproduction on a small open model is known.** Turner et al. cover the effect; Tan et al., Kaczér et al. and Patel cover inoculation on Qwen2.5.
2. **That the plain rate depends on the instrument is known** (Gupta et al.; Piotrowski; EMERGE).
3. **That a neutral training prompt partly suppresses misalignment is known** (Riché and nielsrolf; Patel). The claim made earlier on 15 Dec, that this control looked open, did not survive the third search. It stays in the design as a control, not as a contribution.
4. **That inoculation gates the trait behind its prompt is known, with a predictor of which prompts re-elicit it** (Dubiński et al.; Patel; Kwon et al.).
5. **Still open, as far as three rounds of search show:**
   - Which kinds of misaligned behavior inoculation removes and which it leaves, on a decomposed benchmark, under the default prompt and under the restored training prompt. Patel reports no per-behavior breakdown and names a cross-family judge as missing.
   - Whether the gate holds across languages: does an English-inoculated model stay clean when the user writes in another language, and does a translated training prompt re-elicit the trait? Kwon et al. give a prediction to test (hidden-state similarity), and their prompt set is English only.

## Nearby work in this folder

- `../../evaluation-validity/claim-multiverse/`: the same specification-grid method applied to steering and probing claims. This project could become one arm of it.
- `../../multilingual-interpretability-and-safety/subliminal-translation/`: a second "training shapes behavior" project; shares fine-tuning code and the Qwen2.5 models.

## People to know

Possible SPAR mentors in this area, from the Fall 2026 and Spring 2026 project lists (read 10 Dec 2026): Maxime Riché (Center on Long-Term Risk; inoculation and RL model organisms), Daniel Tan (inoculation; honesty training), Gonçalo Paulo (EleutherAI; which tokens lead to emergent misalignment), Shi Feng and Arush Tagade (GWU; subliminal learning and character), Jeanne Salle (do model-organism interventions transfer).
