import random

from smish.attacks import FAMILIES, SEEN, augment, greedy_attack, perturb, phonetic_key
from smish.data import load_corpus, load_external, normalize


def test_families_give_the_motivating_examples():
    assert "akkount" in FAMILIES["consonant"]("account")
    assert "mi" in FAMILIES["vowel"]("mee")
    assert "dabulu" in FAMILIES["aspiration"]("dabbulu")
    assert "acc0unt" in FAMILIES["leet"]("account")


def test_phonetic_key_undoes_seen_attacks():
    for a, b in [("account", "akkount"), ("mee", "mi"), ("vellandi", "wellandi"), ("phone", "fone")]:
        assert phonetic_key(a) == phonetic_key(b)
    assert phonetic_key("cheyandi <url>") == "cheyandi <url>"


def test_key_is_invariant_to_every_single_seen_edit_on_corpus_words():
    words = {w for t in load_corpus().query("lang == 'tenglish'").norm for w in t.split() if w.isalpha() and len(w) > 2}
    total = same = 0
    for w in words:
        for f in SEEN:
            for c in FAMILIES[f](w):
                total += 1
                same += phonetic_key(c) == phonetic_key(w)
    assert same / total > 0.9


def test_normalize_masks_numbers_but_keeps_leet():
    assert normalize("Pay Rs 5,000 at http://a1.example/x call 98XXXXXX10") == "pay rs <num> at <url> call <tel>"
    assert "acc0unt" in normalize("acc0unt")


def test_perturb_respects_masks_and_budget():
    text = "mee bank account block avthundi <url> <tel>"
    out = perturb(text, 0.2, tuple(FAMILIES), random.Random(1))
    assert "<url> <tel>" in out
    assert sum(a != b for a, b in zip(text.split(), out.split())) == 1
    assert len(augment([text], 0)) == 1


def test_greedy_attack_evades_keyword_model_within_budget():
    score = lambda xs: [0.9 if "account" in x else 0.1 for x in xs]
    r, clean = greedy_attack(["mee bank account block avthundi", "hello raa"], score, rate=0.2)
    assert r["success"] and r["edits"] == 1 and "account" not in r["attacked"]
    assert not clean["success"] and clean["edits"] == 0


def test_corpus_is_leak_free():
    df = load_corpus()
    assert not df.norm.duplicated().any()
    assert df.groupby("group").label.nunique().max() <= 2
    ai = df[df.source == "ai"]
    assert ai.groupby("group").label.nunique().max() == 1
    assert not set(load_external().norm) & set(df.norm)


def test_contact_mask_is_not_a_label_shortcut():
    ai = load_corpus().query("source == 'ai'")
    rate = ai.norm.str.contains("<url>|<tel>").groupby(ai.label).mean()
    assert abs(rate["ham"] - rate["scam_ai"]) < 0.1
