"""Canonical scorers for multimodal benchmarks."""

from __future__ import annotations

import re

from rapidfuzz.distance import Levenshtein


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def exact_match(pred: str, gold: str | list[str]) -> float:
    """1.0 if normalized prediction equals (any of) the gold answer(s)."""
    p = _norm(pred)
    golds = [gold] if isinstance(gold, str) else list(gold)
    return 1.0 if any(p == _norm(g) for g in golds) else 0.0


def anls(pred: str, gold: str | list[str], *, thresh: float = 0.5) -> float:
    """Average Normalized Levenshtein Similarity (DocVQA standard)."""
    p = _norm(pred)
    golds = [_norm(g) for g in ([gold] if isinstance(gold, str) else gold)]
    if not p or not golds:
        return 0.0
    sims = []
    for g in golds:
        if max(len(p), len(g)) == 0:
            sims.append(0.0)
            continue
        dist = Levenshtein.distance(p, g)
        sim = 1.0 - dist / max(len(p), len(g))
        sims.append(0.0 if sim < thresh else sim)
    return max(sims)


def _num(s: str) -> float | None:
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    return float(m.group()) if m else None


def relaxed_accuracy(pred: str, gold: str | list[str], *, tol: float = 0.05) -> float:
    """ChartQA relaxed accuracy: exact for text, ±5% tolerance for numbers."""
    p = _norm(pred)
    golds = [gold] if isinstance(gold, str) else list(gold)
    for g in golds:
        gn = _num(g)
        pn = _num(p)
        if gn is not None and pn is not None:
            if abs(pn - gn) <= tol * max(abs(gn), 1e-9):
                return 1.0
        if p == _norm(g):
            return 1.0
    return 0.0
