"""Respelling attacks on romanized text, and the phonetic-key defence.

A *family* maps a word to candidate respellings. SEEN families are the only ones adversarial
training may use; HELDOUT families measure whether a defence generalises.
"""
import random
import re

_V = "aeiou"


def _subs(word, pairs):
    """All single-site replacements of each (old, new) pair."""
    out = set()
    for old, new in pairs:
        for m in re.finditer(f"(?={old})", word):
            out.add(word[:m.start()] + re.sub(f"^{old}", new, word[m.start():], count=1))
    out.discard(word)
    return sorted(out)


def vowel(w):
    """Vowel length: mee->mi, kaadu->kadu, enti->entee."""
    return _subs(w, [("aa", "a"), ("ee", "i"), ("oo", "u"),
                     (r"(?<!a)a(?!a)", "aa"), (r"(?<!i)i(?![aeiou])", "ee"), (r"(?<!u)u(?![aeiou])", "oo")])


def consonant(w):
    """Same-sound consonants: account->akkount, vellandi->wellandi."""
    return _subs(w, [("ck", "k"), ("cc", "kk"), ("c(?=[eiy])", "s"), ("c(?![eiyhkc])", "k"), ("ph", "f"),
                     ("v", "w"), ("w", "v"), ("z", "j"), ("q", "k"), ("x", "ks"), ("sh", "s")])


def aspiration(w):
    """Aspirates and doubled consonants: dabbulu->dabulu, bhai->bai."""
    return _subs(w, [(r"([bdfgklmnprst])\1", r"\1"), ("(?<!c)([tdbkgp])h", r"\1")])


def vowel_drop(w):
    """SMS shorthand: cheyandi->cheyndi. First and last letters are kept."""
    return sorted({w[:i] + w[i + 1:] for i in range(1, len(w) - 1) if w[i] in _V} - {w}) if len(w) > 3 else []


def typo(w):
    """Non-phonetic noise (swap / delete), as in generic English attacks."""
    if len(w) < 4:
        return []
    swaps = {w[:i] + w[i + 1] + w[i] + w[i + 2:] for i in range(1, len(w) - 2)}
    drops = {w[:i] + w[i + 1:] for i in range(1, len(w) - 1) if w[i] not in _V}
    return sorted((swaps | drops) - {w})


def leet(w):
    """Visual substitution: account->acc0unt."""
    return _subs(w, [("a", "@"), ("o", "0"), ("i", "1"), ("e", "3"), ("s", "5")])


FAMILIES = dict(vowel=vowel, consonant=consonant, aspiration=aspiration,
                vowel_drop=vowel_drop, typo=typo, leet=leet)
SEEN = ("vowel", "consonant")
HELDOUT = ("aspiration", "vowel_drop", "typo", "leet")

_TOKEN = re.compile(r"<\w+>|[^\W_]+|\s+|.", re.S)


def tokens(text):
    return _TOKEN.findall(text)


def attackable(tok):
    return len(tok) >= 3 and tok.isascii() and tok.isalpha()


def candidates(word, families):
    return sorted({c for f in families for c in FAMILIES[f](word)})


def budget(n_words, rate):
    return max(1, round(rate * n_words))


def perturb(text, rate, families, rng):
    """Random attack: respell up to `rate` of the words, choosing uniformly."""
    toks = tokens(text)
    idx = [i for i, t in enumerate(toks) if attackable(t)]
    left = budget(len(idx), rate) if idx else 0
    rng.shuffle(idx)
    for i in idx:
        if not left:
            break
        options = candidates(toks[i], families)
        if options:
            toks[i] = rng.choice(options)
            left -= 1
    return "".join(toks)


def augment(texts, seed, families=SEEN):
    """One perturbed copy per message. Applied to every class, so odd spelling never implies 'scam'."""
    rng = random.Random(seed)
    return [perturb(t, rng.uniform(0.1, 0.8), families, rng) for t in texts]


def greedy_attack(texts, score, rate=0.3, families=SEEN, threshold=0.5):
    """Black-box evasion. `score(list[str]) -> P(malicious)` is the only model access.

    Ranks words by how much deleting them lowers the score, then greedily keeps the best
    respelling per word until the message passes as ham or the edit budget is spent.
    Returns one dict per message.
    """
    states = []
    base = score(texts)
    for text, s in zip(texts, base):
        toks = tokens(text)
        idx = [i for i, t in enumerate(toks) if attackable(t)]
        states.append(dict(original=text, toks=toks, idx=idx, score=float(s), start=float(s), queries=1,
                           edits=0, left=budget(len(idx), rate) if idx else 0))
    # Word importance, batched over all messages.
    live = [s for s in states if s["score"] >= threshold and s["idx"]]
    probes = ["".join(t for j, t in enumerate(s["toks"]) if j != i) for s in live for i in s["idx"]]
    res = iter(score(probes) if probes else [])
    for s in live:
        s["idx"] = [i for _, i in sorted((float(next(res)), i) for i in s["idx"])]
        s["queries"] += len(s["idx"])
    while live:
        probes, spans = [], []
        for s in live:
            i = s["idx"].pop(0)
            opts = candidates(s["toks"][i], families)
            spans.append((s, i, opts))
            probes += ["".join(s["toks"][:i] + [o] + s["toks"][i + 1:]) for o in opts]
        res = iter(score(probes) if probes else [])
        for s, i, opts in spans:
            if not opts:
                continue
            s["queries"] += len(opts)
            best, opt = min((float(next(res)), o) for o in opts)
            if best < s["score"]:
                s["toks"][i], s["score"] = opt, best
                s["edits"] += 1
                s["left"] -= 1
        live = [s for s in live if s["score"] >= threshold and s["left"] and s["idx"]]
    return [dict(original=s["original"], attacked="".join(s["toks"]), start=s["start"], end=s["score"],
                 success=s["start"] >= threshold > s["score"], edits=s["edits"], queries=s["queries"])
            for s in states]


def phonetic_key(text):
    """Defence: collapse spelling variants so that mee/mi and account/akkount become one form."""
    def key(w):
        if not (w.isascii() and w.isalpha()):
            return w
        w = w.replace("ee", "i").replace("oo", "u")
        w = w.replace("ck", "k").replace("ch", "\0").replace("sh", "s").replace("ph", "f")
        w = re.sub("c(?=[eiy])", "s", w).replace("c", "k").replace("\0", "ch")
        w = w.replace("q", "k").replace("x", "ks").replace("w", "v").replace("z", "j")
        w = re.sub("(?<!c)([tdbkgp])h", r"\1", w)
        return re.sub(r"(.)\1+", r"\1", w)
    return "".join(t if t.startswith("<") else key(t) for t in tokens(text))
