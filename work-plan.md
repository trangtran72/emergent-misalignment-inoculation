# Work plan: emergent-misalignment-inoculation

Rewritten Tue 15 Dec 2026 for the redesigned project. The first version (10 Dec) planned a measurement grid on the plain misalignment rate; that idea was withdrawn on 14 Dec after a second literature search. Design, hypotheses and gates are in `experiment-plan.md`.

## Assumptions

| Item | Value |
|---|---|
| Window | Tue 15 Dec to Sun 20 Dec 2026, 6 days |
| Status at the start | Nothing run. Proposal accepted by Nick on 14 Dec |
| Hours | About 37 on the calendar. QCon AI on 15 and 16 Dec dropped (stated 14 Dec) |
| Fixed dates | Thu 17 Dec: W4705 final project. Sun 20 Dec: presentation, time by When2Meet |
| Compute | Modal, $500 budget from Nick (stated 14 Dec), which also covers API calls and is paid by reimbursement (stated 15 Dec). Account `trangtran72` created 15 Dec on the Starter plan. Modal's own usage limit starts at $42.50 and rises after the first $10 payment; it must exceed $400 before the core runs on Wed |
| Access in hand | Hugging Face token, OpenAI key |
| Codebase | EMERGE (`github.com/afonsofsdomingues/EMERGE`) |
| Model | Qwen2.5-14B-Instruct |

## 1. Step by step

| Step | What | Output | Hours |
|---|---|---|---|
| 0 | Read Kaczér et al. (ICML 2026) in full | Positioning confirmed | 1 |
| 1 | Modal account, CLI, two secrets, one volume, spending limit. Llama judge access granted 15 Dec | Working Modal setup | 1 |
| 2 | Clone EMERGE; dry run on its tiny model on CPU; check corpus format and evaluation system prompt | Two assumptions confirmed or corrected | 2.5 |
| 3 | Build the inoculated and neutral-prompt corpora; wrap training and evaluation as Modal functions | `modal_app.py` | 2.5 |
| 4 | Commit `experiment-plan.md` to the private repo first. **E0**: one fine-tune each of M and C; eight standard questions; Llama judge, with gpt-4.1-mini as primary if Llama is not scoring within one hour. Gate G0 | First end-to-end numbers | 1 |
| 5 | Gate G1; **E1**: 8 fine-tunes in parallel (12 with the third seed); generate all Must suites; store answers. Gate G2 | Adapters and raw answers | 6 |
| 6 | **E2**: primary judge over all answers, API judge on the subsample, unattended | Scores | 1 |
| 7 | **E3**: analysis for H1 to H6; the H3 contrast first | Tables | 4 |
| 8 | **E4**: cross-lingual pilot. Translations prepared Wed; generation launched Fri 09:00; judged and read Fri afternoon | Transfer, protection and trigger per language | 2.5 |
| 9 | Freeze; figures | 4 to 5 figures | 5.5 |
| 10 | Slides, write-up, rehearsal | Presentation | 10 |

Total about 37.

## 2. Scope tiers

Revised 15 Dec after the design audit (`experiment-plan.md`, section 0).

| Tier | Work |
|---|---|
| **Must** | Conditions B, C, M, M+IP and M+NP with 2 seeds; eight standard questions; seven behavior banks, out-of-domain items; in-domain check under both prompts, with C and M under the inoculation prompt as controls; primary judge; H1 to H5 |
| **Should** | Third seed; API judge on a 20% subsample; capability and refusal (H6); behavior banks for M+IP and C under the inoculation prompt; M+NP and C under the neutral prompt; E4 cross-lingual pilot (added 15 Dec) |
| **Could** (cut first) | E5 look-alike prompts; E6 second dataset |

## 3. Day by day

Blocks are on the Columbia calendar as "[focus] Capstone".

| Day | Blocks | Work | Hours |
|---|---|---|---|
| Tue 15 Dec | 09:00 to 12:30, 13:30 to 17:30 | Steps 1 to 4. Gate G0 | 7.5 |
| Wed 16 Dec | 09:00 to 12:00, 13:00 to 16:00 | Gate G1; step 5; launch step 6; prepare E4 translations while fine-tunes run. Gate G2 | 6 |
| Thu 17 Dec | 17:30 to 18:30 | W4705 due. Check judging jobs only | 1 |
| Fri 18 Dec | 09:00 to 12:30, 14:00 to 18:00, 19:30 to 21:00 | Steps 7 and 8; freeze | 9 |
| Sat 19 Dec | 08:00 to 09:45, 11:00 to 13:00, 16:15 to 19:15, 20:00 to 22:00 | Figures, slides, write-up | 8.75 |
| Sun 20 Dec | 08:30 to 09:45, 11:00 to 13:00, 15:45 to 17:30 | Polish, rehearse, present | 5 |

## 4. Daily rhythm

- **Before each Modal launch:** the same command passes on the tiny model; outputs go to the volume.
- **After each launch:** note spend from the Modal dashboard in `README.md`.
- **Every answer is stored once.** Judging and analysis read from disk.

## 5. If you fall behind

Cut in this order: E6; E5; capability suites; third seed; E4 cross-lingual pilot; API-judge subsample. Do not cut the benign control C, the neutral-prompt condition, the in-domain check, or the behavior banks: the result cannot be interpreted without them.

**Tuesday rule:** if the EMERGE dry run is not working by early afternoon, switch the same day to training with the Turner et al. repository and use EMERGE's banks for evaluation only.

## 6. Open questions

- Does EMERGE's medical corpus match the one in Turner et al.?
- Does Nick want a written report, or slides only?
- Presentation time: fill in the When2Meet.
- What proof of spend does Nick need for reimbursement (Modal and OpenAI invoices)?
- E4 languages: Chinese, Spanish and Vietnamese (Swahili excluded 15 Dec).
