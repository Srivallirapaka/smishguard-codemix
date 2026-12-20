"""Build the corpus: UCI SMS (human) + AI-written code-mixed messages + human-written external test."""
import csv
import json
import random
import re
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CLASSES = ["ham", "spam_human", "scam_ai"]
VARIANTS = 6  # surface variants per AI template

_URL = re.compile(r"(?:https?://|www\.)\S+|\b[\w-]+(?:\.[\w-]+)*\.(?:com|in|net|org|example|co\.uk|uk)\b(?:/\S*)?", re.I)
_TEL = re.compile(r"(?<![\w<])\+?\d[\dxX*-]{6,}(?!\w)")
_NUM = re.compile(r"(?<![\w<])\d[\d,.:]*(?!\w)")


def normalize(text):
    """Lowercase and mask links/phones/numbers, so sources can't be told apart by digit format.

    Digits *inside* words (acc0unt) are kept: those are attack evidence, not numbers.
    """
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = t.replace("₹", " rs ").replace("£", " rs ").replace("$", " rs ")
    t = _URL.sub(" <url> ", t)
    t = _TEL.sub(" <tel> ", t)
    t = _NUM.sub(" <num> ", t)
    return re.sub(r"\s+", " ", t).strip()


def _fill(template, rng):
    """Expand {a;b} choices and slots. Links use the reserved .example domain; phones are masked."""
    t = re.sub(r"\{([^}]*)\}", lambda m: rng.choice(m.group(1).split(";")), template)
    slot = {
        "[amt]": lambda: "Rs " + str(rng.choice([99, 199, 499, 999, 1500, 2500, 5000, 10000, 25000])),
        "[url]": lambda: f"http://{rng.choice(['verify', 'update', 'claim', 'portal'])}{rng.randint(1, 99)}.example/{rng.randint(100, 999)}",
        "[tel]": lambda: f"{rng.choice('6789')}{rng.randint(0, 9)}XXXXXX{rng.randint(10, 99)}",
        "[otp]": lambda: str(rng.randint(100000, 999999)),
    }
    for key, make in slot.items():
        while key in t:
            t = t.replace(key, make(), 1)
    return t


def _balance_contact(template, rng):
    """Give every class the same chance of ending in a link or phone number.

    As written, scams end in [url]/[tel] and ham does not, so a model could score well by spotting
    the mask alone, and respelling attacks (which cannot touch masks) would look harmless.
    """
    base = re.sub(r"(\s*\[(url|tel)\])+\s*$", "", template)
    return base + rng.choice(["", "", " [url]", " [tel]"])


def load_templates(seed=0):
    rng, rows = random.Random(seed), []
    for path in sorted((DATA / "templates").glob("*.txt")):
        for i, line in enumerate(path.read_text(encoding="utf8").splitlines()):
            if not line.strip() or line.startswith("#"):
                continue
            label, scenario, template = line.split("|", 2)
            seen = set()
            for _ in range(VARIANTS * 4):
                text = _fill(_balance_contact(template, rng), rng)
                if len(seen) < VARIANTS and normalize(text) not in seen:
                    seen.add(normalize(text))
                    rows.append(dict(text=text, label="ham" if label == "ham" else "scam_ai",
                                     lang=path.stem, scenario=scenario, source="ai",
                                     group=f"{path.stem}-{i}"))
    return pd.DataFrame(rows)


def load_uci():
    with open(DATA / "raw" / "uci_spam.csv", encoding="latin1", newline="") as f:
        rows = [(r[0], r[1]) for r in list(csv.reader(f))[1:] if len(r) > 1]
    df = pd.DataFrame(rows, columns=["label", "text"])
    df["label"] = df.label.map({"ham": "ham", "spam": "spam_human"})
    df["lang"], df["scenario"], df["source"] = "english", "uci", "uci"
    return df


def load_collected():
    """Real messages added later: data/collected/*.csv with columns text,label,lang (see ANNOTATION.md)."""
    frames = [pd.read_csv(p).assign(source="collected", scenario="collected")
              for p in sorted((DATA / "collected").glob("*.csv"))]
    if not frames:
        return pd.DataFrame(columns=["text", "label", "lang", "scenario", "source"])
    df = pd.concat(frames, ignore_index=True)
    bad = set(df.label) - set(CLASSES)
    if bad:
        raise ValueError(f"unknown labels in data/collected: {bad}; use {CLASSES}")
    return df


def load_corpus(seed=0):
    df = pd.concat([load_uci(), load_collected(), load_templates(seed)], ignore_index=True)
    df["norm"] = df.text.map(normalize)
    df = df[df.norm != ""].drop_duplicates("norm").reset_index(drop=True)
    # AI rows are grouped by template; the rest by a digit/punctuation-free skeleton (near-duplicates).
    skeleton = df.norm.str.replace(r"<\w+>|[^a-z]", "", regex=True)
    df["group"] = df["group"].where(df["group"].notna(), "t-" + skeleton)
    return df


_HINDI = set("hai hain aap aapka aapki aapke aapko ke karo kar karein karna nahi mein bhai kya kal aaj raha rahe rahi "
             "gaya gayi liye yeh mujhe mera meri bhej bhejo bhejein paise turant abhi ghar khana tum kaise theek aur hua".split())


def load_external():
    """Hinglish rows of bolewara/hinglish-scam-text-dataset (CC-BY-4.0, hand-written). Test only."""
    rows = json.loads((DATA / "raw" / "hinglish_external.json").read_text(encoding="utf8"))
    rows = rows["rows"] if isinstance(rows, dict) else rows
    uci = set(load_uci().text.map(normalize))
    keep = [r for r in rows if len(set(re.findall("[a-z]+", r["text"].lower())) & _HINDI) >= 2
            and normalize(r["text"]) not in uci]
    df = pd.DataFrame(keep)
    df["label"] = df.label.map({0: "ham", 1: "scam_ai"})  # only the ham/malicious distinction is scored
    df["norm"] = df.text.map(normalize)
    df["lang"], df["group"] = "hinglish", [f"ext-{i}" for i in range(len(df))]
    return df
