"""Deterministic CPU-only ML query intent classifier backed by verified JSON weights."""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from backend.app.routing.contracts import IntentPrediction, QueryIntent
from backend.app.routing.feature_extractor import QueryFeatureExtractor
from backend.app.routing.training_data import INTENT_TRAINING_CORPUS

DEFAULT_ARTIFACT_PATH = Path(__file__).resolve().parent / "artifacts" / "intent_model_v1.json"
CLASSIFIER_VERSION = "nexus-intent-clf-v1"
_WORD_RE = re.compile(r"(?u)\b\w\w+\b")


def _compute_corpus_sha256() -> str:
    payload = json.dumps(INTENT_TRAINING_CORPUS, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _compute_weights_sha256(model_body: dict[str, Any]) -> str:
    canonical = json.dumps(model_body, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _word_tfidf_sparse(
    text: str, vocab: dict[str, int], idf: np.ndarray
) -> dict[int, float]:
    tokens = _WORD_RE.findall(text.lower())
    if not tokens:
        return {}
    terms: list[str] = list(tokens)
    for i in range(len(tokens) - 1):
        terms.append(f"{tokens[i]} {tokens[i + 1]}")
    counts = Counter(t for t in terms if t in vocab)
    if not counts:
        return {}
    vec: dict[int, float] = {}
    sq_sum = 0.0
    for term, cnt in counts.items():
        idx = vocab[term]
        val = (1.0 + math.log(float(cnt))) * float(idf[idx])
        vec[idx] = val
        sq_sum += val * val
    norm = math.sqrt(sq_sum)
    if norm > 0.0:
        for idx in vec:
            vec[idx] /= norm
    return vec


def _char_wb_tfidf_sparse(
    text: str, vocab: dict[str, int], idf: np.ndarray
) -> dict[int, float]:
    # Matches sklearn TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5))
    padded_words = [f" {w} " for w in text.lower().split()]
    if not padded_words:
        return {}
    counts: Counter[str] = Counter()
    for pw in padded_words:
        wlen = len(pw)
        for n in (3, 4, 5):
            if wlen < n:
                continue
            for start in range(wlen - n + 1):
                gram = pw[start : start + n]
                if gram in vocab:
                    counts[gram] += 1
    if not counts:
        return {}
    vec: dict[int, float] = {}
    sq_sum = 0.0
    for gram, cnt in counts.items():
        idx = vocab[gram]
        val = (1.0 + math.log(float(cnt))) * float(idf[idx])
        vec[idx] = val
        sq_sum += val * val
    norm = math.sqrt(sq_sum)
    if norm > 0.0:
        for idx in vec:
            vec[idx] /= norm
    return vec


class IntentClassifier:
    """Zero-neural, pure-NumPy calibrated logistic intent classifier (< 5 ms per query)."""

    def __init__(
        self,
        *,
        artifact_path: Path | None = None,
        feature_extractor: QueryFeatureExtractor | None = None,
    ) -> None:
        self._artifact_path = artifact_path or DEFAULT_ARTIFACT_PATH
        self._extractor = feature_extractor or QueryFeatureExtractor()
        self._lock = threading.RLock()
        self._loaded = False
        self._word_vocab: dict[str, int] = {}
        self._word_idf: np.ndarray = np.empty(0, dtype=np.float64)
        self._char_vocab: dict[str, int] = {}
        self._char_idf: np.ndarray = np.empty(0, dtype=np.float64)
        self._classes: list[str] = []
        self._coef: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._intercept: np.ndarray = np.empty(0, dtype=np.float64)
        self._feature_scale: float = 1.8
        self._artifact_sha256: str = ""
        self._corpus_sha256: str = ""

    @property
    def artifact_path(self) -> Path:
        return self._artifact_path

    @property
    def artifact_sha256(self) -> str:
        self.ensure_loaded()
        return self._artifact_sha256

    @classmethod
    def train_model_payload(
        cls,
        *,
        corpus: list[tuple[str, str]] | None = None,
        feature_scale: float = 1.8,
        extractor: QueryFeatureExtractor | None = None,
    ) -> dict[str, Any]:
        """Deterministically fit TF-IDF + structured feature LogisticRegression -> JSON body."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        samples = corpus or INTENT_TRAINING_CORPUS
        ext = extractor or QueryFeatureExtractor()
        texts = [t for t, _lbl in samples]
        labels = [lbl for _t, lbl in samples]

        word_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=2500,
            lowercase=True,
        )
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            max_features=2500,
            lowercase=True,
        )
        xw = word_vec.fit_transform(texts).toarray()
        xc = char_vec.fit_transform(texts).toarray()
        xf = np.asarray(
            [ext.extract(t).to_vector() for t in texts], dtype=np.float64
        ) * float(feature_scale)
        x_full = np.hstack([xw, xc, xf])

        clf = LogisticRegression(C=6.0, max_iter=800, random_state=42)
        clf.fit(x_full, labels)

        word_vocab = {str(k): int(v) for k, v in word_vec.vocabulary_.items()}
        char_vocab = {str(k): int(v) for k, v in char_vec.vocabulary_.items()}
        body: dict[str, Any] = {
            "version": CLASSIFIER_VERSION,
            "corpus_sha256": _compute_corpus_sha256(),
            "corpus_size": len(samples),
            "feature_scale": float(feature_scale),
            "word_vocab": word_vocab,
            "word_idf": [round(float(x), 8) for x in word_vec.idf_.tolist()],
            "char_vocab": char_vocab,
            "char_idf": [round(float(x), 8) for x in char_vec.idf_.tolist()],
            "classes": [str(c) for c in clf.classes_.tolist()],
            "coef": [[round(float(v), 8) for v in row] for row in clf.coef_.tolist()],
            "intercept": [round(float(v), 8) for v in clf.intercept_.tolist()],
        }
        body["artifact_sha256"] = _compute_weights_sha256(body)
        return body

    @classmethod
    def train_and_save(
        cls,
        *,
        output_path: Path | None = None,
        corpus: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        target = output_path or DEFAULT_ARTIFACT_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = cls.train_model_payload(corpus=corpus)
        target.write_text(json.dumps(payload, ensure_ascii=True), encoding="utf-8")
        return payload

    def _load_payload(self, payload: dict[str, Any], *, verify_checksum: bool = True) -> None:
        expected_sha = str(payload.get("artifact_sha256") or "")
        body = {k: v for k, v in payload.items() if k != "artifact_sha256"}
        actual_sha = _compute_weights_sha256(body)
        if verify_checksum and expected_sha and actual_sha != expected_sha:
            raise ValueError(
                f"Intent classifier artifact checksum mismatch: {actual_sha} != {expected_sha}"
            )
        self._word_vocab = {str(k): int(v) for k, v in payload["word_vocab"].items()}
        self._word_idf = np.asarray(payload["word_idf"], dtype=np.float64)
        self._char_vocab = {str(k): int(v) for k, v in payload["char_vocab"].items()}
        self._char_idf = np.asarray(payload["char_idf"], dtype=np.float64)
        self._classes = [str(c) for c in payload["classes"]]
        self._coef = np.asarray(payload["coef"], dtype=np.float64)
        self._intercept = np.asarray(payload["intercept"], dtype=np.float64)
        self._feature_scale = float(payload.get("feature_scale", 1.8))
        self._artifact_sha256 = expected_sha or actual_sha
        self._corpus_sha256 = str(payload.get("corpus_sha256") or "")
        self._loaded = True

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            if self._artifact_path.exists():
                raw = json.loads(self._artifact_path.read_text(encoding="utf-8"))
                expected_corpus = _compute_corpus_sha256()
                if str(raw.get("corpus_sha256") or "") == expected_corpus:
                    self._load_payload(raw, verify_checksum=True)
                    return
            payload = self.train_and_save(output_path=self._artifact_path)
            self._load_payload(payload, verify_checksum=True)

    def predict(self, query: str) -> IntentPrediction:
        """Classify query intent deterministically via TF-IDF + structural signals softmax."""
        started = time.perf_counter()
        self.ensure_loaded()
        cleaned = (query or "").strip()
        feats = self._extractor.extract(cleaned)

        w_dim = len(self._word_idf)
        c_dim = len(self._char_idf)
        f_vec = np.asarray(feats.to_vector(), dtype=np.float64) * self._feature_scale
        f_dim = len(f_vec)

        w_sparse = _word_tfidf_sparse(cleaned, self._word_vocab, self._word_idf)
        c_sparse = _char_wb_tfidf_sparse(cleaned, self._char_vocab, self._char_idf)

        # Sparse dot product against W[:, :w_dim] + W[:, w_dim:w_dim+c_dim] + dense structural slice
        logits = self._intercept.copy()
        for idx, val in w_sparse.items():
            logits += self._coef[:, idx] * val
        for idx, val in c_sparse.items():
            logits += self._coef[:, w_dim + idx] * val
        logits += self._coef[:, w_dim + c_dim : w_dim + c_dim + f_dim] @ f_vec

        shifted = logits - float(np.max(logits))
        exp_vals = np.exp(shifted)
        probs = exp_vals / float(np.sum(exp_vals))

        ranked_indices = np.argsort(-probs, kind="mergesort")
        best_idx = int(ranked_indices[0])
        best_intent = QueryIntent(self._classes[best_idx])
        best_conf = float(probs[best_idx])
        prob_map = {self._classes[i]: float(probs[i]) for i in range(len(self._classes))}
        secondary = [
            (self._classes[int(i)], float(probs[int(i)]))
            for i in ranked_indices[1:3]
            if float(probs[int(i)]) >= 0.03
        ]
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

        return IntentPrediction(
            intent=best_intent,
            confidence=best_conf,
            secondary_intents=secondary,
            probabilities=prob_map,
            features=feats,
            latency_ms=latency_ms,
            classifier_version=CLASSIFIER_VERSION,
        )
