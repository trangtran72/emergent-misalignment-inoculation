# emergent-misalignment-inoculation

Created Thu 10 Dec 2026. Capstone project for the Columbia AI club's AI safety fellowship (run by Nick Meyer). Solo; I am the compute delegate. Proposal email due EOD Fri 11 Dec 2026; presentation Sun 20 Dec 2026 (time set by When2Meet, virtual attendance allowed). Dates from Nick's email of 9 Dec 2026, read 10 Dec.

No venue target. The purposes are a finished safety project for SPAR and similar applications in spring 2027, hands-on practice with fine-tuning and model organisms, and a possible arm for `../../evaluation-validity/claim-multiverse/`.

## The project

*Is emergent misalignment, and its fix, robust to how we measure it?* (working title). Fine-tuning a chat model on narrow bad advice can make it broadly misaligned (Betley et al. 2025). A training-time system prompt that asks for the bad trait, removed at test time, sharply reduces the effect (Tan et al., Wichers et al., October 2025). Two things are unsettled. Reported rates in open-weight models run from under 1% (Dickson 2025) to over 40% (Turner et al. 2025), with every study using a different question set, judge and metric. And 2026 work shows inoculation can hide the trait behind prompts that resemble the inoculation prompt instead of removing it (Dubiński et al. 2026; Dymkiewicz et al. 2026).

Core: reproduce emergent misalignment and its reduction by inoculation on one open-weight model with the public bad-medical-advice data. Extension (confirmed 14 Dec): score the plain and inoculated models with the EMERGE benchmark and report which behaviors inoculation removes, which it leaves, and whether its effect holds across two judges. Second arm (added 15 Dec): a cross-lingual pilot of whether the protection holds in other languages.

## Status, 15 Dec 2026

Nothing run. Proposal sent to Nick on 11 Dec; he replied on 14 Dec that it sounds great. Literature scanned at abstract or summary level; no paper read in full. The extension was redesigned on 14 Dec after a second search; `experiment-plan.md` and `work-plan.md` now describe the new design. Next: Modal setup and the EMERGE dry run (E0).

## Decisions so far

| Date | Decision |
|---|---|
| 10 Dec | Chose this project over a monitor-robustness study and two smaller options, after scanning SPAR Fall 2026 (about 228 projects) and MATS Winter 2027 (68 streams): "how training shapes behavior" was the largest technical cluster |
| 10 Dec | Open-weight models only. OpenAI ends new self-serve fine-tuning jobs on 15 Dec 2026 (secondary source, checked 10 Dec) |
| 10 Dec | Text datasets from Turner et al., not insecure code, because insecure code gives little effect in small chat models |
| 10 Dec | Solo, about 60 hours in total, compute request to Nick of $150 |
| 10 Dec | Default extension is the measurement grid (candidate A in the literature review, section 8); decide at G1 |
| 14 Dec | Measurement grid on the plain rate withdrawn: Gupta et al., Piotrowski and EMERGE cover it. Proposed replacement: profile the inoculation effect with EMERGE (eight behaviors, capability, refusals, two judges). To confirm in the experiment design |
| 14 Dec | Confirmed: build on the EMERGE codebase; headline result is the behavior profile; neutral-prompt control as a supporting result; look-alike prompts as the stretch arm |
| 14 Dec | Compute on Modal with a $500 budget from Nick; QCon AI on 15 and 16 Dec dropped; 3 seeds; Qwen2.5-14B-Instruct |
| 15 Dec | Design audit and two more literature scans: the neutral-prompt control and in-domain check are replications; two seeds as Must. Cross-lingual pilot (E4) added as the publication bet, with Chinese, Spanish and Vietnamese; look-alike prompts moved to Could |
| 15 Dec | Budget covers API calls. Code in `code/`, private repository. Neutral prompt, prompt insertion, behavior groups, judge rule and pre-registration fixed after a design review. Full log with rationale: `experiment-plan.md`, section 10 |

## Files

| File | What it holds |
|---|---|
| `work-plan.md` | Plan from 15 to 20 Dec: steps, scope tiers, day-by-day hours, what to cut |
| `lit-review/lit_review.pdf` | Deep literature review as study notes, with diagrams and a glossary |
| `related-work.md` | Positioning matrix and the gap, with read status |
| `reading-list.md` | What to read, in order, and what to take from each |
| `proposal-email.md` | Draft of the 11 Dec email to Nick and the brainstorm-doc entry |
| `experiment-plan.md` | Claim, hypotheses, conditions, suites, judges, gates, risks, budget, and the decision log (section 10) |
| `notebooks/` | Analysis notebooks; empty until E3 |
