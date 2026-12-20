# Collecting and labelling real messages

The code-mixed part of this corpus is written by an AI (Claude). A paper needs real messages too.
Target for a first paper: **300+ real Tenglish/Hinglish messages, at least 100 of them scams**.

## Adding data
Put CSV files in `data/collected/` with columns `text,label,lang`, then rerun the experiments
(delete `results/runs/` first, because finished runs are skipped).

- `label`: `ham`, `spam_human` (scam or spam written by a person) or `scam_ai` (written by an AI)
- `lang`: `tenglish`, `hinglish` or `english`

Real code-mixed scams are labelled `spam_human`. The corpus has none today, so adding them is what
makes the three-class task meaningful.

## Privacy and consent
- Get consent from whoever received the message, and ask your college whether ethics approval is needed.
- Before saving, replace names, account numbers, phone numbers, OTPs and addresses. Keep `98XXXXXX10` style masks.
- Never open links in scam messages. Change the domain to `.example` before sharing the data.

## Labelling
1. Two people label every message independently, then compute Cohen's kappa. Report it; aim for 0.8 or more.
2. Malicious means it tries to get money, credentials, an OTP, an app install or a call-back by deception.
3. Genuine bank, OTP, bill and delivery messages are `ham`, even if they sound urgent.
4. A third person settles disagreements.

## Checks for a fluent speaker
- **Templates** (`data/templates/*.txt`): fix anything a native speaker would not write.
- **Attacks** (`results/human_check.csv`): rate 1-5 whether the respelled message keeps its meaning and
  looks natural. An attack only counts if people can still read it, so report this with the attack rates.
