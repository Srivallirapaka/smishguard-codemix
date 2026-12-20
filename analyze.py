"""Turn results/runs/ into tables (results/*.csv, results/summary.md) and figures (results/*.png).

All confidence intervals resample *templates*, not messages: variants of one template are not
independent evidence, and treating them as such would make every interval far too narrow.
"""
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from smish.data import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "results"
MODELS = ["word_lr", "char_lr", "char_cnn", "muril"]
DEFS = ["uci_only", "none", "adv", "key", "adv+key"]
NAMES = dict(word_lr="Word TF-IDF + LR", char_lr="Char TF-IDF + LR", char_cnn="Char-CNN", muril="MuRIL")
DNAMES = {"uci_only": "English only", "none": "No defence", "adv": "Adversarial training",
          "key": "Phonetic key", "adv+key": "Both"}
ATTACKS = ["seen phonetic", "held-out phonetic", "typo", "leet"]


def boot(df, value, weight=None, n=1000, seed=0):
    """Mean of `value` (over rows where `weight`) with a template-clustered 95% CI."""
    w = df[weight].astype(float) if weight else pd.Series(1.0, df.index)
    g = pd.DataFrame(dict(num=df[value].astype(float) * w, den=w, g=df.group)).groupby("g").sum().to_numpy()
    if not g[:, 1].sum():
        return np.nan, np.nan, np.nan
    s = g[np.random.default_rng(seed).integers(0, len(g), (n, len(g)))].sum(1)
    r = s[:, 0] / np.maximum(s[:, 1], 1)
    return (g[:, 0].sum() / g[:, 1].sum(), *np.percentile(r, [2.5, 97.5]))


def fmt(t, pct=False):
    k = 100 if pct else 1
    return f"{t[0] * k:.{0 if pct else 2}f} [{t[1] * k:.{0 if pct else 2}f}, {t[2] * k:.{0 if pct else 2}f}]"


def clean_row(p):
    out = {}
    m = p[(p.part == "mixed") & (p.cond == "clean")]
    out["Acc. code-mixed"] = fmt(boot(m, "ok"))
    for lang in ("tenglish", "hinglish"):
        out[f"Acc. {lang}"] = f"{m[m.lang == lang].ok.mean():.2f}"
    out["False alarms on code-mixed ham"] = fmt(boot(m[m.label == "ham"].assign(fa=lambda d: ~d.ok), "fa"))
    u = p[(p.part == "uci")]
    out["F1 UCI (English)"] = f"{f1_score(u.label != 'ham', u.p_ham < .5):.2f}"
    e = p[(p.part == "external") & (p.cond == "clean")]
    out["Acc. external Hinglish"] = f"{e.ok.mean():.2f}"
    return out


def three_class(p):
    """Where do AI-written *English* scams and human UCI spam land? The only same-language comparison."""
    d = p[((p.part == "uci") | (p.part == "english_ai")) & (p.label != "ham")]
    pred = d[["p_ham", "p_human", "p_ai"]].to_numpy().argmax(1)
    return pd.crosstab(d.label, pd.Categorical.from_codes(pred, ["ham", "spam_human", "scam_ai"]), normalize="index").round(2)


def md(df):
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.to_numpy()) + "\n"


def main():
    files = sorted((OUT / "runs").glob("*__preds.csv"))
    preds = pd.concat([pd.read_csv(f, keep_default_na=False) for f in files])
    att = pd.concat([pd.read_csv(str(f).replace("__preds", "__attacks"), keep_default_na=False) for f in files])
    preds["ok"] = (preds.p_ham < .5) == (preds.label != "ham")
    att["detected"] = att.start >= .5
    att["survives"] = (att.end >= .5) & att.detected
    att["success"] = att.success.astype(bool)
    n = preds.groupby(["model", "defence"]).fold.nunique()
    runs = [(m, d) for m in MODELS for d in DEFS if (m, d) in n.index]
    text = [f"Folds per run: {n.min()}-{n.max()} (of 5). Brackets: 95% CI, resampling templates.\n"]

    rows, arows, curves = [], [], {}
    for m, d in runs:
        p, a = [x[(x.model == m) & (x.defence == d)] for x in (preds, att)]
        rows.append({"Model": NAMES[m], "Training / defence": DNAMES[d], **clean_row(p)})
        r = {"Model": NAMES[m], "Training / defence": DNAMES[d], "Recall, no attack": fmt(boot(a[a.attack == ATTACKS[0]], "detected"), True)}
        for k in ATTACKS:
            b = a[a.attack == k]
            r[f"ASR {k}"] = fmt(boot(b, "success", "detected"), True)
            r[f"Recall after {k}"] = fmt(boot(b, "survives"), True)
            curves[m, d, k] = boot(b, "survives")
        won = a[a.success]
        r["Edits"], r["Queries"] = f"{won.edits.mean():.1f}", f"{won.queries.mean():.0f}"
        arows.append(r)
    clean, attack = pd.DataFrame(rows), pd.DataFrame(arows)
    clean.to_csv(OUT / "clean.csv", index=False)
    attack.to_csv(OUT / "attacks.csv", index=False)
    text += ["## Clean performance (binary: ham vs malicious)\n", md(clean),
             "\n## Targeted attack on code-mixed scams (at most 30% of words respelled)\n",
             "ASR = share of detected scams that the attack turns into 'ham', %.\n",
             md(attack[[c for c in attack if not c.startswith("Recall after")]]),
             "\nScams still caught after the attack, %:\n",
             md(attack[["Model", "Training / defence", "Recall, no attack"] + [c for c in attack if c.startswith("Recall after")]])]

    r = preds[(preds.part == "mixed")].copy()
    r["family"], r["rate"] = r.cond.str.split("@").str[0], r.cond.str.split("@").str[1]
    sweep = r[(r.cond == "clean") | (r.rate == "0.3")].assign(side=np.where(r[(r.cond == "clean") | (r.rate == "0.3")].label == "ham", "ham", "scam"))
    tab = sweep.groupby(["model", "defence", "side", "family"]).ok.mean().unstack().round(2)
    tab = tab[["clean", "vowel", "consonant", "aspiration", "vowel_drop", "typo", "leet"]].reindex(
        [(m, d, s) for m, d in runs for s in ("ham", "scam")]).reset_index()
    tab.to_csv(OUT / "random.csv", index=False)
    text += ["\n## Random respelling of 30% of words (accuracy per true class)\n", md(tab)]
    text += ["\n## Three-class view, English malicious messages only\n"]
    for m, d in runs:
        if d == "none":
            text.append(f"**{NAMES[m]}**\n\n{md(three_class(preds[(preds.model == m) & (preds.defence == d)]).reset_index())}\n")
    ex = att[(att.model == "muril") & (att.defence == "none") & att.success]
    if len(ex):
        ex = ex.groupby("attack").head(4)[["attack", "original", "attacked", "start", "end"]].round(2)
        text += ["\n## Example evasions of undefended MuRIL\n", md(ex)]
    (OUT / "summary.md").write_text("\n".join(text), encoding="utf8")

    plot(curves, [m for m in MODELS if (m, "none") in runs])
    # Sheet for human annotators: does the respelled message still read the same?
    s = att[(att.defence == "none") & att.success].drop_duplicates(["original", "attack"])
    s = s.groupby("attack").sample(frac=1, random_state=0).groupby("attack").head(25)
    s[["attack", "lang", "original", "attacked"]].assign(meaning_kept_1to5="", looks_natural_1to5="", annotator="").to_csv(
        OUT / "human_check.csv", index=False)
    print("\n".join(text))


def plot(curves, models):
    """Small multiples: one panel per attack, scams still caught, by model and defence."""
    ink, muted, grid, surface = "#191919", "#666666", "#e7e7e7", "#ffffff"
    series = [("none", "#257de0", "o"), ("adv", "#f47230", "s"), ("adv+key", "#00b894", "D")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.9), sharey=True, sharex=True, facecolor=surface)
    for ax, k in zip(axes, ATTACKS):
        ax.set_facecolor(surface)
        for j, (d, color, mark) in enumerate(series):
            for i, m in enumerate(models):
                if (m, d, k) not in curves:
                    continue
                v, lo, hi = np.array(curves[m, d, k]) * 100
                y = i + (j - 1) * 0.24
                ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
                ax.plot(v, y, mark, color=color, ms=8, mec=surface, mew=1.5, label=DNAMES[d] if i == 0 else None)
        ax.set_title(k.capitalize(), color=ink, fontsize=11, loc="left")
        ax.set_xlim(0, 100)
        ax.grid(axis="x", color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=muted)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_yticks(range(len(models)), [NAMES[m] for m in models], color=ink)
    axes[0].invert_yaxis()
    fig.supxlabel("Code-mixed scams still caught after the attack (%), with 95% CI", color=muted, fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, labelcolor=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "attack_survival.png", dpi=160, facecolor=surface)


if __name__ == "__main__":
    main()
