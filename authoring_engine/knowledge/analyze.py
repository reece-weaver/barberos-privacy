"""Lightweight, offline-safe analysis: motifs, themes, entities, fingerprints.

Heuristic-only. The point isn't perfect NLP — it's that the engine can
produce useful signals from raw text without depending on an internet
connection or a model server. The signals are consumed by the planner and
the critic when reasoning about parameters.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

from .store import _tokenize


_SENT_RE = re.compile(r"[^.!?\n]+[.!?]?")
_PROPER_RE = re.compile(r"\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,}){0,2})\b")


# Hand-curated motif & theme lexicon. Real authoring engines should grow
# these from the project's own knowledge — these defaults exist so the
# engine produces sensible signals on day one.
MOTIF_LEXICON: dict[str, tuple[str, ...]] = {
    "water": ("river", "rain", "sea", "ocean", "tide", "drip", "lake", "snow",
              "pond", "stream", "creek", "flood", "ice", "fog", "mist", "puddle"),
    "fire": ("fire", "flame", "smoke", "ash", "ember", "burn", "spark", "stove",
             "kiln", "candle", "match"),
    "stone": ("stone", "rock", "gravel", "concrete", "cement", "boulder",
              "brick", "tile"),
    "thresholds": ("door", "window", "gate", "porch", "hallway", "threshold",
                   "doorway", "stair", "stoop", "alley"),
    "machines": ("machine", "engine", "motor", "gear", "valve", "wire", "lever",
                 "switch", "lathe", "pump"),
    "kinship": ("mother", "father", "sister", "brother", "son", "daughter",
                "uncle", "aunt", "grandmother", "grandfather", "cousin"),
    "weather": ("wind", "snow", "rain", "storm", "cloud", "thunder", "frost",
                "drizzle", "sleet", "humid", "muggy"),
    "domestic": ("kitchen", "table", "bowl", "spoon", "glass", "cup", "stove",
                 "sink", "broom", "rug", "lamp"),
    "labor": ("work", "shift", "factory", "store", "register", "boss",
              "warehouse", "boots", "uniform", "schedule"),
    "memory": ("remember", "memory", "forgot", "forgotten", "recall",
               "photograph", "letter", "envelope", "journal"),
    "loss": ("gone", "missing", "left", "leaving", "buried", "lost", "absence",
             "vacant", "empty"),
    "body": ("hand", "fingers", "skin", "wrist", "throat", "chest", "shoulder",
             "knee", "spine", "lung", "heart", "tongue"),
    "light": ("light", "dark", "shadow", "lamp", "bulb", "headlight", "moon",
              "sun", "dawn", "dusk"),
    "money": ("dollar", "cash", "rent", "bill", "loan", "debt", "wage", "tip",
              "check", "register"),
    "religion": ("god", "prayer", "church", "cross", "saint", "psalm",
                 "hymn", "sermon", "ritual"),
}

THEME_LEXICON: dict[str, tuple[str, ...]] = {
    "grief": ("grief", "loss", "missing", "absent", "buried", "leaving"),
    "love": ("love", "loved", "loving", "kiss", "touch", "tenderness"),
    "shame": ("shame", "ashamed", "embarrassed", "humiliation", "guilty"),
    "work": ("work", "shift", "boss", "wage", "factory", "register"),
    "memory": ("remember", "memory", "forgot", "photograph", "envelope"),
    "family": ("mother", "father", "sister", "brother", "son", "daughter"),
    "faith": ("god", "prayer", "church", "psalm", "hymn"),
    "violence": ("hit", "blood", "wound", "broken", "fight"),
    "addiction": ("drink", "drunk", "bottle", "pill", "smoke", "needle"),
    "class": ("rich", "poor", "rent", "wage", "boss", "trailer", "estate"),
    "language": ("word", "name", "tongue", "translate", "accent"),
    "weather": ("wind", "rain", "snow", "storm", "frost"),
}


@dataclass
class Analysis:
    word_count: int = 0
    sentence_count: int = 0
    type_token_ratio: float = 0.0
    avg_sentence_words: float = 0.0
    top_terms: list[tuple[str, int]] = field(default_factory=list)
    top_proper_nouns: list[tuple[str, int]] = field(default_factory=list)
    motifs: dict[str, float] = field(default_factory=dict)
    themes: dict[str, float] = field(default_factory=dict)
    entities: list[str] = field(default_factory=list)
    sentiment: float = 0.0
    register_lean: dict[str, float] = field(default_factory=dict)


_POS_WORDS = {"good", "love", "warm", "kind", "tender", "soft", "bright",
              "laugh", "hope", "gentle", "ease", "joy", "safe", "calm",
              "rest", "smile"}
_NEG_WORDS = {"bad", "cold", "hard", "sharp", "broken", "lost", "gone",
              "ash", "smoke", "wound", "fear", "alone", "empty", "ache",
              "blood", "rain", "ill", "sick", "dark"}


def vocabulary_fingerprint(text: str, k: int = 20) -> list[tuple[str, float]]:
    """Return top-k tokens by TF-IDF-ish weight against the input."""
    tokens = _tokenize(text)
    if not tokens:
        return []
    counts = Counter(tokens)
    total = sum(counts.values())
    weights: list[tuple[str, float]] = []
    for tok, c in counts.most_common(k * 4):
        tf = c / total
        idf = math.log(1 + 1 / (1 + c))
        weights.append((tok, tf * (1 + idf)))
    weights.sort(key=lambda x: -x[1])
    return weights[:k]


def detect_entities(text: str, k: int = 20) -> list[str]:
    matches = _PROPER_RE.findall(text)
    counts = Counter(matches)
    return [name for name, _ in counts.most_common(k)]


def detect_motifs(text: str) -> dict[str, float]:
    tokens = _tokenize(text)
    counts = Counter(tokens)
    total = sum(counts.values()) or 1
    out: dict[str, float] = {}
    for motif, words in MOTIF_LEXICON.items():
        hits = sum(counts.get(w, 0) for w in words)
        if hits:
            out[motif] = hits / total
    return dict(sorted(out.items(), key=lambda x: -x[1]))


def detect_themes(text: str) -> dict[str, float]:
    tokens = _tokenize(text)
    counts = Counter(tokens)
    total = sum(counts.values()) or 1
    out: dict[str, float] = {}
    for theme, words in THEME_LEXICON.items():
        hits = sum(counts.get(w, 0) for w in words)
        if hits:
            out[theme] = hits / total
    return dict(sorted(out.items(), key=lambda x: -x[1]))


def _register_lean(text: str) -> dict[str, float]:
    tokens = _tokenize(text)
    if not tokens:
        return {}
    avg_len = sum(len(t) for t in tokens) / len(tokens)
    long_pct = sum(1 for t in tokens if len(t) >= 8) / len(tokens)
    return {
        "avg_word_length": avg_len,
        "long_word_fraction": long_pct,
        "estimated_latinate_lean": min(1.0, long_pct * 2.5),
        "estimated_anglo_lean": max(0.0, 1.0 - long_pct * 2.5),
    }


def analyze_text(text: str) -> Analysis:
    sentences = [s.strip() for s in _SENT_RE.findall(text or "") if s.strip()]
    tokens = _tokenize(text or "")
    word_count = len(tokens)
    sentence_count = len(sentences) or 1
    avg = word_count / sentence_count
    counts = Counter(tokens)
    ttr = len(counts) / max(1, word_count)
    pos = sum(counts.get(w, 0) for w in _POS_WORDS)
    neg = sum(counts.get(w, 0) for w in _NEG_WORDS)
    senti = (pos - neg) / max(1, pos + neg) if (pos + neg) else 0.0

    return Analysis(
        word_count=word_count,
        sentence_count=sentence_count,
        type_token_ratio=ttr,
        avg_sentence_words=avg,
        top_terms=list(counts.most_common(20)),
        top_proper_nouns=[(n, c) for n, c in Counter(detect_entities(text)).items()][:10],
        motifs=detect_motifs(text),
        themes=detect_themes(text),
        entities=detect_entities(text),
        sentiment=senti,
        register_lean=_register_lean(text),
    )


def aggregate(analyses: Iterable[Analysis]) -> Analysis:
    """Aggregate analyses across many documents."""
    analyses = list(analyses)
    if not analyses:
        return Analysis()
    motifs: Counter[str] = Counter()
    themes: Counter[str] = Counter()
    entities: Counter[str] = Counter()
    total_words = 0
    total_sentences = 0
    ttr_sum = 0.0
    senti_sum = 0.0
    register: dict[str, float] = {}
    for a in analyses:
        for k, v in a.motifs.items():
            motifs[k] += v
        for k, v in a.themes.items():
            themes[k] += v
        for e in a.entities:
            entities[e] += 1
        total_words += a.word_count
        total_sentences += a.sentence_count
        ttr_sum += a.type_token_ratio
        senti_sum += a.sentiment
        for k, v in a.register_lean.items():
            register[k] = register.get(k, 0.0) + v
    n = len(analyses)
    for k in register:
        register[k] /= n
    return Analysis(
        word_count=total_words,
        sentence_count=total_sentences,
        avg_sentence_words=total_words / max(1, total_sentences),
        type_token_ratio=ttr_sum / n,
        motifs=dict(motifs.most_common(20)),
        themes=dict(themes.most_common(20)),
        entities=[e for e, _ in entities.most_common(40)],
        sentiment=senti_sum / n,
        register_lean=register,
    )
