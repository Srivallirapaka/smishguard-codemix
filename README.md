# SmishGuard-CodeMix

Code-mixed smishing detection under respelling attacks.

Can a scam-SMS detector be fooled by respelling romanized Telugu or Hindi ("account" -> "akkount",
"mee" -> "mi"), and does training on such attacks fix it?

## Results
The full 5-fold benchmark is still running. Tables and a figure will be added here when it finishes.

## Run it
```
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest                  # tests
.venv\Scripts\python run_experiments.py         # full benchmark; finished runs are skipped
.venv\Scripts\python analyze.py                 # tables and figure in results/
.venv\Scripts\python predict.py "mee akkount block avthundi, OTP cheppandi"
```
After changing data or models, delete `results/runs/` before rerunning, and pass `--retrain` to `predict.py`.

## Data
| Source | Messages | Written by | Use |
|---|---|---|---|
| UCI SMS Spam Collection (English, deduplicated) | 5,137 | people | train + test |
| `data/templates/` (Tenglish 669, Hinglish 468, English 213) | 1,350 from 231 templates | AI (Claude) | train + test |
| `bolewara/hinglish-scam-text-dataset`, Hinglish rows (CC-BY-4.0) | 33 | a person, per its author | test only |
| `data/collected/` | none yet | people | see ANNOTATION.md |

Classes: `ham`, `spam_human`, `scam_ai`. The main score is ham vs malicious. Links, phone numbers and
numbers are masked, and AI-written ham and scam messages end in a link or phone number equally often, so
the mask does not give the answer away. Links in the templates use the non-existent `.example` domain.

Credits: SMS Spam Collection by T. A. Almeida and J. M. Gomez Hidalgo (UCI Machine Learning Repository);
Hinglish & English Financial Scam/Fraud Text Dataset by Anuj Bolewar (Hugging Face, CC-BY-4.0). Both are
third-party files, included unmodified in `data/raw/`.

## Method
- **Splits:** 5-fold cross-validation grouped by template, so no template is in both train and test.
- **Attack families** (`smish/attacks.py`): vowel length, same-sound consonants (*seen*: used by
  adversarial training); aspirates/doubling, vowel dropping, typos, leetspeak (*held out*).
- **Targeted attack:** black-box and greedy. It ranks words by importance and respells at most 30% of them.
- **Defences:** `adv` adds one respelled copy of every training message, ham included. `key` maps spelling
  variants to one phonetic form. Undefended models see duplicates, so the number of updates is equal.
- **Models:** word and character TF-IDF + logistic regression, character CNN, MuRIL (word embeddings frozen).

## Limits
- The code-mixed data is AI-written from templates and has not been checked by a native speaker. Results on
  real Tenglish scams may differ.
- There are no human-written code-mixed scams in training, so `scam_ai` partly means "code-mixed scam".
  Do not present the three-class scores as AI-text detection.
- The phonetic key was written knowing the seen attack rules. Its near-zero rate there is by design; the
  held-out, typo and leet columns are the fair test.
- The held-out phonetic attack includes aspirates and doubled letters, which the key also merges.
- Readability of attacked messages has not been rated by people (`results/human_check.csv` is ready for it).
- The external test set is small, so differences of a few points there mean nothing.

## Related work to cite and compare with
- [On-device smishing classifier resistant to text evasion attack](https://doaj.org/article/a3155723a32341d586c808cef3c71704) (IEEE Access, 2024): Korean
- [Johnny Still Receives Spam SMS](https://arxiv.org/abs/2609.01171): robustness transfers within an attack family but not across
- [Robustness of small language models for smishing](https://arxiv.org/abs/2612.15995)
- [AdvCodeMix](https://arxiv.org/abs/2111.00350): attacks on Hindi-English and Bengali-English sentiment models
- [Auditory information for code-mixed text](https://arxiv.org/abs/2310.18155): SOUNDEX-based pretraining

A brief search found no earlier work on respelling attacks against romanized Telugu SMS. Do a full
literature review before claiming to be first.
