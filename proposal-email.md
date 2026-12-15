# Proposal email to Nick Meyer

Due EOD Fri 11 Dec 2026. Required by his email of 9 Dec: group members, a 3-sentence summary, a rough compute budget, the compute delegate. He also asks for the idea to be added to the brainstorm doc.

## Draft

**To:** nick.meyer@columbia.edu
**Subject:** Capstone proposal: emergent misalignment and inoculation prompting (Trang Tran)

Hi Nick,

Here is my capstone proposal.

**Group:** Trang Tran (solo).

**Summary:** I will fine-tune a small open-weight model on narrow bad advice to reproduce emergent misalignment, then test whether inoculation prompting (adding a system prompt that asks for the bad trait during training and removing it at test time) prevents it. I want to look into this because published misalignment rates for open models range from under 1% to over 40%, and each study measures it with a different question set and judge, so I will score the same models under several of those instruments to see how much the result depends on the measurement. The safety motivation is that labs already use this kind of training-time fix, and we need to know whether it removes misalignment or only makes it harder to detect.

**Compute budget:** about $150. Roughly 35 to 40 GPU hours on one rented 48 GB card (about $30 to $45) for 9 LoRA fine-tunes on a 7B to 14B model plus reruns, and $60 to $90 in API calls for LLM judges. The rest is headroom.

**Compute delegate:** me.

I will add the idea to the brainstorm doc today and fill in the When2Meet.

Best,
Trang

## Brainstorm doc entry

**Is emergent misalignment, and its fix, robust to how we measure it?** (Trang Tran, solo; open to one collaborator.) Reproduce emergent misalignment on Qwen2.5 with the public bad-medical-advice data, apply inoculation prompting, then score the same fine-tuned models with several published instruments (question sets, judges, thresholds) to see how far the misalignment rate and the inoculation effect move. Open-weight models, one rented GPU.
