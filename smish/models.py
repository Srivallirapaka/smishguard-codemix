"""Classifiers with one interface: fit(texts, labels) and proba(texts) -> [n, 3]."""
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from torch import nn

from .attacks import augment, phonetic_key

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class TfidfLR:
    def __init__(self, analyzer, ngrams):
        self.pipe = make_pipeline(
            TfidfVectorizer(analyzer=analyzer, ngram_range=ngrams, sublinear_tf=True, min_df=2,
                            token_pattern=r"[^\s]+" if analyzer == "word" else None),
            LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))

    def fit(self, x, y, seed):
        self.pipe.fit(x, y)

    def proba(self, x):
        p = np.zeros((len(x), 3))
        p[:, self.pipe.classes_] = self.pipe.predict_proba(x)
        return p


def _weights(y):
    n = np.bincount(y, minlength=3)
    w = np.where(n > 0, np.sqrt(len(y) / (3 * np.maximum(n, 1))), 0)
    return torch.tensor(w, dtype=torch.float32, device=DEVICE)


def _buckets(size, bs):
    """Random batches of similar-length texts (sorted within random pools of 20 batches): less padding."""
    pools = torch.randperm(len(size)).split(bs * 20)
    batches = [b for pool in pools for b in pool[size[pool].argsort()].split(bs)]
    return [batches[i] for i in torch.randperm(len(batches))]


def _train(net, encode, x, y, epochs, lr, bs, wd):
    # A fresh head on a pretrained body needs a much larger step: MuRIL's features are tiny in scale.
    body = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith("body.")]
    head = [p for n, p in net.named_parameters() if not n.startswith("body.")]
    groups = [dict(params=body, lr=lr), dict(params=head, lr=1e-3)] if body else [dict(params=head, lr=lr)]
    opt = torch.optim.AdamW(groups, weight_decay=wd, fused=DEVICE == "cuda")
    steps = epochs * len(_buckets(torch.zeros(len(x)), bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [g["lr"] for g in groups], total_steps=steps, pct_start=0.1, anneal_strategy="linear")
    lossf, y = nn.CrossEntropyLoss(_weights(y)), torch.tensor(y, device=DEVICE)
    net.train()
    size = torch.tensor([len(t) for t in x])
    for _ in range(epochs):
        for idx in _buckets(size, bs):
            with torch.autocast(DEVICE, torch.bfloat16):
                logits = net(**encode([x[i] for i in idx]))
            loss = lossf(logits.float(), y[idx.to(DEVICE)])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
    net.eval()


@torch.no_grad()
def _predict(net, encode, x, bs=256):
    order = sorted(range(len(x)), key=lambda i: len(x[i]))  # length-sorted batches: less padding
    out = np.zeros((len(x), 3))
    for s in range(0, len(x), bs):
        idx = order[s:s + bs]
        with torch.autocast(DEVICE, torch.bfloat16):
            logits = net(**encode([x[i] for i in idx]))
        out[idx] = logits.float().softmax(-1).cpu().numpy()
    return out


class _CharNet(nn.Module):
    def __init__(self, vocab, dim=64, width=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(dim, width, k, padding=k // 2) for k in (3, 5, 7))
        self.out = nn.Sequential(nn.Dropout(0.3), nn.Linear(3 * width, 3))

    def forward(self, ids):
        h = self.emb(ids).transpose(1, 2)
        return self.out(torch.cat([c(h).relu().amax(-1) for c in self.convs], -1))


class CharCNN:
    def fit(self, x, y, seed):
        torch.manual_seed(seed)
        self.vocab = {c: i + 2 for i, c in enumerate(sorted(set("".join(x))))}
        self.net = _CharNet(len(self.vocab) + 2).to(DEVICE)
        _train(self.net, self._encode, x, y, epochs=12, lr=2e-3, bs=64, wd=0.01)

    def _encode(self, x):
        ids = torch.zeros(len(x), 200, dtype=torch.long)
        for r, t in enumerate(x):
            row = [self.vocab.get(c, 1) for c in t[:200]]
            ids[r, :len(row)] = torch.tensor(row)
        return {"ids": ids.to(DEVICE)}

    def proba(self, x):
        return _predict(self.net, self._encode, x)


class _HFNet(nn.Module):
    def __init__(self, name):
        super().__init__()
        from transformers import AutoModel
        self.body = AutoModel.from_pretrained(name, dtype=torch.float32)
        # 197k-word table = 2/3 of all weights; freezing it halves step time and limits overfitting.
        self.body.embeddings.word_embeddings.weight.requires_grad_(False)
        self.out = nn.Sequential(nn.LayerNorm(self.body.config.hidden_size), nn.Dropout(0.1),
                                 nn.Linear(self.body.config.hidden_size, 3))

    def forward(self, **enc):
        h = self.body(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1)
        return self.out((h * m).sum(1) / m.sum(1))


class Transformer:
    """MuRIL: a BERT pretrained on 17 Indian languages *including romanized text*."""
    def __init__(self, name="google/muril-base-cased", epochs=2):
        self.name, self.epochs = name, epochs

    def fit(self, x, y, seed):
        from transformers import AutoTokenizer
        torch.manual_seed(seed)
        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.net = _HFNet(self.name).to(DEVICE)
        _train(self.net, self._encode, x, y, self.epochs, lr=5e-5, bs=32, wd=0.01)

    def _encode(self, x):
        return self.tok(list(x), padding=True, truncation=True, max_length=96, return_tensors="pt").to(DEVICE)

    def proba(self, x):
        return _predict(self.net, self._encode, x)


MODELS = {
    "word_lr": lambda: TfidfLR("word", (1, 2)),
    "char_lr": lambda: TfidfLR("char_wb", (2, 5)),
    "char_cnn": CharCNN,
    "muril": Transformer,
}
DEFENCES = ("none", "adv", "key", "adv+key")


class Detector:
    """A model plus a defence. `adv` = adversarial training on SEEN families; `key` = phonetic key."""
    def __init__(self, model, defence="none"):
        if defence not in DEFENCES:
            raise ValueError(defence)
        self.model, self.defence = MODELS[model](), defence

    def _pre(self, x):
        return [phonetic_key(t) for t in x] if "key" in self.defence else list(x)

    def fit(self, texts, y, seed=0):
        texts, y = list(texts), np.asarray(y)
        # Undefended models see a duplicate instead, so every run has the same number of updates.
        extra = augment(texts, seed) if "adv" in self.defence else texts
        self.model.fit(self._pre(texts + extra), np.concatenate([y, y]), seed)
        return self

    def proba(self, texts):
        return self.model.proba(self._pre(texts)) if len(texts) else np.zeros((0, 3))

    def malicious(self, texts):
        return 1 - self.proba(texts)[:, 0]
