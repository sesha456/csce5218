"""Inference for the demo app: load a saved verifier, retrieve evidence, pick distractors.

Nothing here trains anything. The verifier is one of the saved DeBERTa-v3-base models
from notebook 05, and retrieval is the same two-stage BM25 used to build the data
(top 5 pages, top 2 sentences), so live predictions match the "retrieved evidence"
setting of the experiments.
"""
import glob
import os
import random
import re
import sqlite3
import threading

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ne import LABELS
from ne.text import clean_wiki_text, page_title_to_text

DRIVE = "/content/drive/MyDrive/neural-evidence"
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

MODEL_ROOTS = [os.environ.get("NE_MODELS", ""), os.path.join(REPO, "models")]
WIKI_DB = [os.environ.get("NE_WIKI_DB", ""), "/content/wiki.db", os.path.join(REPO, "data/wiki/wiki.db"),
           f"{DRIVE}/data/wiki/wiki.db"]
BM25_INDEX = [os.environ.get("NE_BM25_INDEX", ""), "/content/bm25_index",
              os.path.join(REPO, "data/wiki/bm25_index"), f"{DRIVE}/data/wiki/bm25_index"]


def first_existing(paths, marker=""):
    for p in paths:
        if p and os.path.exists(os.path.join(p, marker) if marker else p):
            return p
    return None


def find_models():
    """Return {display name: model dir} for every saved model under the known roots."""
    found = {}
    for root in MODEL_ROOTS:
        if not root or not os.path.isdir(root):
            continue
        for cfg in sorted(glob.glob(os.path.join(root, "**", "config.json"), recursive=True)):
            d = os.path.dirname(cfg)
            if not glob.glob(os.path.join(d, "*.safetensors")) and not glob.glob(os.path.join(d, "*.bin")):
                continue
            name = os.path.relpath(d, root).replace(os.sep, "/")
            name = re.sub(r"/model$", "", name)
            found.setdefault(name, d)
    # main model, seed 42 first
    return dict(sorted(found.items(), key=lambda kv: ("seed42" not in kv[0], "para" in kv[0], kv[0])))


def split_sentences(evidence: str):
    """Split an evidence string into sentences (each FEVER sentence ends with a full stop)."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])", evidence.strip())
    return [p for p in parts if p.strip()]


class Verifier:
    def __init__(self, model_dir: str, max_length: int = 128):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).float().to(self.device).eval()
        self.max_length = max_length

    @torch.no_grad()
    def probs(self, claim: str, evidences):
        """Class probabilities (n, 3) in the order SUPPORTS, REFUTES, NOT ENOUGH INFO.
        Same input format as training: (claim, evidence), only the evidence is truncated."""
        enc = self.tok([claim] * len(evidences), list(evidences), truncation="only_second",
                       max_length=self.max_length, padding=True, return_tensors="pt").to(self.device)
        return torch.softmax(self.model(**enc).logits.float(), -1).cpu().numpy()

    def predict(self, claim: str, evidence: str) -> dict:
        p = self.probs(claim, [evidence])[0]
        n = len(self.tok(claim, evidence)["input_ids"])
        return {"label": LABELS[int(p.argmax())], "probs": dict(zip(LABELS, map(float, p))),
                "tokens": n, "truncated": n > self.max_length}


class Retriever:
    """Two-stage BM25 over the FEVER Wikipedia store (needs wiki.db and bm25_index)."""

    def __init__(self, db_path: str, index_dir: str):
        from ne.retrieval import WikiRetriever
        from ne.wiki import WikiDB
        self.db = WikiDB(db_path)
        # Streamlit runs each rerun in its own thread, so share one read-only connection across threads
        self.db.con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, check_same_thread=False)
        self.r = WikiRetriever(self.db, index_dir)
        self.lock = threading.Lock()

    def search(self, claim: str, k_pages: int = 5, k_sents: int = 10):
        """Top pages and the top re-ranked sentences: [(page, sent_id, text)]."""
        with self.lock:
            pages = self.r.top_pages([claim], k=k_pages)[0]
            return pages, self.r.top_sentences(claim, pages, k=k_sents)

    def distractor(self, kind: str, ranked, used: int, rng: random.Random):
        """One extra sentence in the style of the notebook 07 controls (without the MNLI filter).
        random:  first sentence of a random page that is not among the claim's pages
        entity:  another sentence from the page of the top evidence sentence
        topical: the next BM25-ranked sentence after the ones used as evidence"""
        with self.lock:
            return self._distractor(kind, ranked, used, rng)

    def _distractor(self, kind, ranked, used, rng):
        used_ids = {(p, s) for p, s, _ in ranked[:used]}
        own_pages = {p for p, _, _ in ranked}
        if kind == "topical":
            for p, s, t in ranked[used:]:
                return p, t
        if kind == "entity" and ranked:
            page = ranked[0][0]
            cands = [(page, t) for s, t in enumerate(self.db.sentences(page)) if t and (page, s) not in used_ids]
            if cands:
                return rng.choice(cands)
        for _ in range(50):  # random (also the fallback)
            page = rng.choice(self.r.page_ids)
            if page in own_pages:
                continue
            sents = [t for t in self.db.sentences(page) if t and len(t.split()) >= 6]
            if sents:
                return page, sents[0]
        return None


def as_evidence(page: str, text: str) -> str:
    return f"{page_title_to_text(page)}: {clean_wiki_text(text)}"


def ranked_evidence(ranked, k: int = 2) -> str:
    return " ".join(as_evidence(p, t) for p, _, t in ranked[:k])


def load_retriever():
    if os.environ.get("NE_NO_RETRIEVAL"):
        return None, "Live retrieval is off, so evidence is typed in or taken from the samples."
    db, idx = first_existing(WIKI_DB), first_existing(BM25_INDEX, "page_ids.json")
    if not (db and idx):
        return None, "Wikipedia store not found, so evidence is typed in or taken from the samples."
    try:
        return Retriever(db, idx), f"Live BM25 retrieval over the FEVER Wikipedia dump ({db})."
    except Exception as e:  # missing bm25s, broken index, ...
        return None, f"Could not load the Wikipedia store: {e}"

