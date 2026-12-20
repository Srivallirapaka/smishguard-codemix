"""Grouped 5-fold benchmark. Writes one prediction file and one attack file per run to results/runs/.

    python run_experiments.py                      # everything (finished runs are skipped)
    python run_experiments.py --models char_lr --folds 1
"""
import argparse
import gc
import random
import time

import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

from smish.attacks import FAMILIES, HELDOUT, SEEN, greedy_attack, perturb
from smish.data import CLASSES, ROOT, load_corpus, load_external
from smish.models import DEFENCES, MODELS, Detector

RUNS = ROOT / "results" / "runs"
GREEDY = {"seen phonetic": SEEN, "held-out phonetic": ("aspiration", "vowel_drop"), "typo": ("typo",),
          "leet": ("leet",)}
RATES = (0.1, 0.2, 0.3, 0.5, 0.8)


def folds(df, k=5, seed=0):
    strata = df.label + "/" + df.lang
    return list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(df, strata, df.group))


def conditions(texts, seed):
    """Name -> texts. The perturbed inputs are identical for every model and defence."""
    out = {"clean": texts}
    for name, fams in [(f, (f,)) for f in FAMILIES] + [("seen", SEEN), ("heldout", HELDOUT)]:
        for rate in RATES if name in ("seen", "heldout") else (0.3,):
            rng = random.Random(f"{seed}/{name}/{rate}")
            out[f"{name}@{rate}"] = [perturb(t, rate, fams, rng) for t in texts]
    return out


def run(model, defence, fold, train, test, ext):
    y = train.label.map(CLASSES.index).to_numpy()
    det = Detector(model, "none" if defence == "uci_only" else defence).fit(train.norm, y, seed=fold)
    preds = []
    mixed = test[test.lang != "english"]
    for part, frame in [("uci", test[test.source == "uci"]), ("english_ai", test[(test.lang == "english") & (test.source != "uci")]),
                        ("mixed", mixed), ("external", ext)]:
        conds = conditions(list(frame.norm), fold) if part in ("mixed", "external") else {"clean": list(frame.norm)}
        for cond, texts in conds.items():
            p = det.proba(texts)
            preds.append(pd.DataFrame(dict(part=part, cond=cond, lang=frame.lang.values, label=frame.label.values,
                                           group=frame.group.values, text=texts,
                                           p_ham=p[:, 0], p_human=p[:, 1], p_ai=p[:, 2])))
    # Two surface variants per template: more would only repeat the same evidence.
    victims = mixed[mixed.label != "ham"].groupby("group").head(2)
    attacks = []
    for name, fams in GREEDY.items():
        res = pd.DataFrame(greedy_attack(list(victims.norm), det.malicious, 0.3, fams))
        attacks.append(res.assign(attack=name, lang=victims.lang.values, group=victims.group.values))
    return pd.concat(preds), pd.concat(attacks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--defences", nargs="+", default=["uci_only", *DEFENCES])
    ap.add_argument("--folds", type=int, default=5, help="run only the first N of the 5 folds")
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    df, ext = load_corpus(), load_external()
    print(df.groupby(["lang", "source", "label"]).agg(messages=("norm", "size"), groups=("group", "nunique")))
    print("external:", ext.label.value_counts().to_dict(), flush=True)
    for fold, (tr, te) in enumerate(folds(df)[:args.folds]):
        train, test = df.iloc[tr], df.iloc[te]
        assert not set(train.group) & set(test.group)
        for model in args.models:
            for defence in args.defences:
                stem = f"{model}__{defence}__{fold}"
                if (RUNS / f"{stem}__attacks.csv").exists():
                    continue
                t = time.time()
                preds, attacks = run(model, defence, fold, train[train.source == "uci"] if defence == "uci_only" else train, test, ext)
                tag = dict(model=model, defence=defence, fold=fold)
                preds.assign(**tag).to_csv(RUNS / f"{stem}__preds.csv", index=False)
                attacks.assign(**tag).to_csv(RUNS / f"{stem}__attacks.csv", index=False)
                m = preds[(preds.part == "mixed") & (preds.cond == "clean")]
                acc = ((m.p_ham < .5) == (m.label != "ham")).mean()
                print(f"{stem:26s} mixed clean acc {acc:.3f} | ASR(seen) "
                      f"{attacks[(attacks.attack == 'seen phonetic') & (attacks.start >= .5)].success.mean():.3f} | {time.time() - t:.0f}s", flush=True)
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
