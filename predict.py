"""Classify messages with a defended detector.

    python predict.py "mee akkount block avthundi, OTP cheppandi"
    python predict.py --model muril            # then type messages, one per line

The fast char model is trained on first use (seconds) and cached in models/. Add --retrain after data changes.
"""
import argparse
import sys

import torch

from smish.data import CLASSES, ROOT, load_corpus, normalize
from smish.models import DEFENCES, DEVICE, MODELS, Detector


def get(model, defence, retrain):
    path = ROOT / "models" / f"{model}__{defence}.pt"
    if path.exists() and not retrain:
        # A pickle we wrote ourselves. Never load a model file from someone else this way.
        return torch.load(path, weights_only=False, map_location=DEVICE)
    print(f"training {model} ({defence})...", file=sys.stderr)
    df = load_corpus()
    det = Detector(model, defence).fit(df.norm, df.label.map(CLASSES.index))
    path.parent.mkdir(exist_ok=True)
    torch.save(det, path)
    return det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("message", nargs="*")
    ap.add_argument("--model", default="char_lr", choices=list(MODELS))
    ap.add_argument("--defence", default="adv", choices=DEFENCES)
    ap.add_argument("--retrain", action="store_true")
    a = ap.parse_args()
    det = get(a.model, a.defence, a.retrain)
    for line in ([" ".join(a.message)] if a.message else sys.stdin):
        if line.strip():
            p = det.proba([normalize(line)])[0]
            verdict = "MALICIOUS" if 1 - p[0] >= 0.5 else "ham"
            print(f"{verdict}  P(malicious)={1 - p[0]:.2f}  " + "  ".join(f"{c}={v:.2f}" for c, v in zip(CLASSES, p)))


if __name__ == "__main__":
    main()
