"""Weight modulation: turn a source analysis + a text prompt into a
GenerationSpec and a weight-shaping function.

Two mechanisms stack:

1. Spec inference — the prompt and/or source pick the genre blend, emotion
   blend, key, mode, tempo and form. These select WHICH families dominate
   scoring during generation.

2. Band shaping — every candidate decision (a chord, an interval, an onset)
   carries a base registry weight. The spec's band target ("low", "mid",
   "high") and creativity amount reshape that weight: 'high' favours the
   corpus-typical choice, 'low' deliberately hunts the rare choice, 'mid'
   sits between. creativity=0 reproduces the registry verbatim;
   creativity=1 scores purely by band affinity. This is how the same
   33,350 parameters yield both faithful and adventurous skeletons.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .analysis import SourceProfile
from .parameters.families import (
    EMOTION_NAMES, EMOTIONS, GENRE_NAMES, GENRES, SECTIONS, TEMPO_BUCKETS, gauss,
)
from .parameters import build_registry
from .theory import MODE_BRIGHTNESS, MODE_NAMES, NOTE_NAMES

BAND_CENTRES = {"low": 0.18, "mid": 0.50, "high": 0.84}

GENRE_SYNONYMS = {
    "hip hop": "hiphop", "hip-hop": "hiphop", "rap": "hiphop", "boom bap": "hiphop",
    "r&b": "rnb", "rnb": "rnb", "neo-soul": "soul", "neo soul": "soul",
    "edm": "house", "dance": "house", "deep house": "house",
    "dnb": "drum_and_bass", "drum and bass": "drum_and_bass", "jungle": "drum_and_bass",
    "drum & bass": "drum_and_bass", "lo-fi": "lofi", "lo fi": "lofi",
    "chillhop": "lofi", "bossa": "bossa_nova", "bossa nova": "bossa_nova",
    "latin": "bossa_nova", "orchestral": "classical", "film score": "cinematic",
    "soundtrack": "cinematic", "score": "cinematic", "epic": "cinematic",
    "indie": "indie_rock", "alternative": "indie_rock", "alt rock": "indie_rock",
    "heavy metal": "metal", "doom": "metal", "djent": "metal",
    "ska": "reggae", "dub": "reggae", "acoustic": "folk", "singer-songwriter": "folk",
    "americana": "country", "bluegrass": "country", "swing": "jazz", "bebop": "jazz",
    "downtempo": "ambient", "drone": "ambient", "chillout": "ambient",
    "synthwave": "trance", "psytrance": "trance", "disco": "funk", "motown": "soul",
}

EMOTION_SYNONYMS = {
    "happy": "joy", "joyful": "joy", "upbeat": "joy", "cheerful": "joy",
    "sad": "sadness", "sorrow": "sadness", "blue": "melancholy",
    "melancholic": "melancholy", "wistful": "nostalgia", "nostalgic": "nostalgia",
    "bittersweet": "nostalgia", "yearning": "longing", "aching": "longing",
    "peaceful": "serenity", "calm": "serenity", "relaxed": "serenity",
    "chill": "serenity", "tranquil": "serenity", "gentle": "tenderness",
    "sweet": "tenderness", "warm": "tenderness", "loving": "tenderness",
    "romantic": "tenderness", "hopeful": "hope", "uplifting": "hope",
    "inspiring": "hope", "anthemic": "triumph", "victorious": "triumph",
    "heroic": "triumph", "ecstatic": "euphoria", "euphoric": "euphoria",
    "scary": "fear", "eerie": "fear", "haunting": "fear", "creepy": "fear",
    "anxious": "tension", "tense": "tension", "suspenseful": "tension",
    "ominous": "tension", "dark": "tension", "angry": "anger",
    "aggressive": "anger", "furious": "anger", "rebellious": "defiance",
    "gritty": "defiance", "grieving": "grief", "mournful": "grief",
    "tragic": "grief", "dreamy": "wonder", "ethereal": "wonder",
    "magical": "wonder", "mysterious": "wonder",
}

BAND_WORDS = {
    "low": ["experimental", "adventurous", "weird", "unconventional", "avant",
            "left-field", "leftfield", "surprising", "unexpected", "strange",
            "innovative", "original", "fresh", "boundary"],
    "high": ["classic", "conventional", "traditional", "familiar", "timeless",
             "standard", "faithful", "idiomatic", "safe", "radio"],
}

TEMPO_WORDS = {
    "very slow": 60, "slow": 76, "laid back": 84, "mid tempo": 104,
    "mid-tempo": 104, "moderate": 108, "driving": 128, "fast": 144,
    "very fast": 168, "breakneck": 180,
}


@dataclass
class GenerationSpec:
    genre: str = "pop"
    genre_blend: dict[str, float] = field(default_factory=dict)
    emotions: dict[str, float] = field(default_factory=dict)
    tonic: int = 0
    minor: bool = False
    mode: str = "ionian"
    bpm: float = 120.0
    band: str = "high"
    creativity: float = 0.35
    energy: float = 0.6
    bars: int = 16
    sections: list[str] = field(default_factory=lambda: ["verse", "chorus"])
    seed: int | None = None
    source: SourceProfile | None = None
    prompt: str = ""

    def describe(self) -> dict:
        return {
            "genre": self.genre,
            "genre_blend": {g: round(w, 3) for g, w in self.genre_blend.items()},
            "emotions": {e: round(w, 3) for e, w in self.emotions.items()},
            "key": f"{NOTE_NAMES[self.tonic]} {'minor' if self.minor else 'major'}",
            "mode": self.mode, "bpm": round(self.bpm, 1),
            "band": self.band, "creativity": self.creativity,
            "energy": round(self.energy, 2), "bars": self.bars,
            "sections": self.sections, "seed": self.seed,
        }


class Modulator:
    """Applies band shaping and spec-driven multipliers to registry weights."""

    def __init__(self, spec: GenerationSpec):
        self.spec = spec
        self.reg = build_registry()

    def shape(self, base_weight: float) -> float:
        """Reshape a base weight through the spec's band target + creativity."""
        c = self.spec.creativity
        affinity = gauss(base_weight, BAND_CENTRES[self.spec.band], 0.18)
        return (1 - c) * base_weight + c * affinity

    def weight(self, pid: str, default: float = 0.0) -> float:
        return self.shape(self.reg.weight(pid, default))

    def raw(self, pid: str, default: float = 0.0) -> float:
        return self.reg.weight(pid, default)

    def genre_raw(self, pid_pattern: str, default: float = 0.15) -> float:
        """Blend a per-genre parameter across the genre blend, unshaped.

        Used for groove, orchestration and performance families: the band
        target steers creative choices (harmony, melody), but a 'low band'
        request should not invert the genre's drum grid or hand a lofi beat
        a trumpet lead.
        """
        blend = self.spec.genre_blend or {self.spec.genre: 1.0}
        total = sum(blend.values()) or 1.0
        acc = 0.0
        for genre, share in blend.items():
            acc += share / total * self.reg.weight(pid_pattern.format(genre=genre), default)
        return acc

    def genre_weight(self, pid_pattern: str, default: float = 0.15) -> float:
        """Blend a per-genre parameter across the genre blend, band-shaped."""
        return self.shape(self.genre_raw(pid_pattern, default))

    def emotion_weight(self, pid_pattern: str, default: float = 0.3) -> float:
        """Blend a per-emotion parameter across the spec's emotion blend."""
        if not self.spec.emotions:
            return default
        total = sum(self.spec.emotions.values()) or 1.0
        acc = 0.0
        for emotion, share in self.spec.emotions.items():
            acc += share / total * self.reg.weight(pid_pattern.format(emotion=emotion), default)
        return acc


# ---------------------------------------------------------------------------
# Prompt parsing
# ---------------------------------------------------------------------------

def _find_key(prompt: str) -> tuple[int, bool] | None:
    m = re.search(r"\bin\s+([A-Ga-g])\s*(#|b|sharp|flat)?\s*(major|minor|maj|min)?\b", prompt)
    if not m:
        return None
    pc = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}[m.group(1).lower()]
    if m.group(2) in ("#", "sharp"):
        pc += 1
    elif m.group(2) in ("b", "flat"):
        pc -= 1
    minor = (m.group(3) or "").startswith("min")
    return pc % 12, minor


def _find_bpm(prompt: str) -> float | None:
    m = re.search(r"\b(\d{2,3})\s*bpm\b", prompt, re.IGNORECASE)
    if m:
        return float(m.group(1))
    for phrase, bpm in sorted(TEMPO_WORDS.items(), key=lambda kv: -len(kv[0])):
        if phrase in prompt:
            return float(bpm)
    return None


def build_spec(prompt: str = "", source: SourceProfile | None = None,
               genre: str | None = None, bpm: float | None = None,
               key: str | None = None, band: str | None = None,
               creativity: float | None = None, bars: int | None = None,
               seed: int | None = None) -> GenerationSpec:
    """Fuse the prompt, the source analysis and explicit overrides into a spec.

    Precedence: explicit argument > prompt keyword > source analysis > genre default.
    """
    text = prompt.lower()
    spec = GenerationSpec(prompt=prompt, source=source, seed=seed)
    reg = build_registry()

    # --- genre blend ---------------------------------------------------
    found: dict[str, float] = {}
    for name in GENRE_NAMES:
        if re.search(rf"\b{name.replace('_', '[ _-]?')}\b", text):
            found[name] = 1.0
    for syn, name in GENRE_SYNONYMS.items():
        if syn in text:
            found[name] = max(found.get(name, 0), 0.9)
    if genre:
        found = {genre: 1.0}
    if not found and source:
        found = dict(source.top_genres(2))
    if not found:
        found = {"pop": 1.0}
    spec.genre_blend = found
    spec.genre = max(found, key=found.get)
    attrs = GENRES[spec.genre]

    # --- emotion blend ---------------------------------------------------
    emotions: dict[str, float] = {}
    for name in EMOTION_NAMES:
        if name in text:
            emotions[name] = 1.0
    for syn, name in EMOTION_SYNONYMS.items():
        if re.search(rf"\b{re.escape(syn)}\b", text):
            emotions[name] = max(emotions.get(name, 0), 0.85)
    if not emotions and source:
        emotions = dict(source.top_emotions(2))
    if not emotions:
        emotions = {"hope": 0.6, "joy": 0.4} if attrs["dark"] < 0.45 else {"tension": 0.6, "longing": 0.4}
    spec.emotions = emotions

    # --- key / mode ---------------------------------------------------
    parsed_key = _find_key(text)
    if key:
        parsed = _find_key("in " + key.lower())
        if parsed:
            parsed_key = parsed
    if parsed_key:
        spec.tonic, spec.minor = parsed_key
    elif source:
        spec.tonic, spec.minor = source.tonic, source.minor
    else:
        # pick the key whose emotion affinity is best under the blend
        best, best_w = (0, attrs["dark"] > 0.5), -1.0
        for tonic in range(12):
            for minor in (False, True):
                kn = f"{NOTE_NAMES[tonic]}_{'minor' if minor else 'major'}"
                w = sum(share * reg.weight(f"affect.key.{kn}.{emo}", 0.3)
                        for emo, share in emotions.items())
                if w > best_w:
                    best, best_w = (tonic, minor), w
        spec.tonic, spec.minor = best

    candidates = [m for m in MODE_NAMES
                  if (MODE_BRIGHTNESS[m] < 0.5) == spec.minor] or MODE_NAMES
    spec.mode = max(candidates, key=lambda m: (
        reg.weight(f"tonality.genre_mode.{spec.genre}.{m}", 0.2)
        + sum(share * reg.weight(f"affect.mode.{m}.{emo}", 0.3)
              for emo, share in emotions.items())))
    if source and source.mode in candidates and not parsed_key:
        spec.mode = source.mode

    # --- tempo ---------------------------------------------------
    parsed_bpm = bpm or _find_bpm(text)
    if parsed_bpm:
        spec.bpm = parsed_bpm
    elif source:
        spec.bpm = source.tempo_bpm
    else:
        arousal = sum(share * EMOTIONS[e][1] for e, share in emotions.items()) \
            / (sum(emotions.values()) or 1)
        centre, spread = attrs["tempo"]
        spec.bpm = float(max(TEMPO_BUCKETS,
                             key=lambda b: reg.weight(f"tempo.affinity.{spec.genre}.bpm{b:03d}", 0)
                             * gauss(b, centre + (arousal - 0.5) * spread, spread)))

    # --- band & creativity ---------------------------------------------------
    if band:
        spec.band = band
    else:
        spec.band = "high"
        for b, words in BAND_WORDS.items():
            if any(w in text for w in words):
                spec.band = b
    if creativity is not None:
        spec.creativity = creativity
    elif spec.band == "low":
        spec.creativity = 0.75
    elif spec.band == "mid":
        spec.creativity = 0.5

    # --- energy / form ---------------------------------------------------
    arousal = sum(share * EMOTIONS[e][1] for e, share in emotions.items()) \
        / (sum(emotions.values()) or 1)
    spec.energy = 0.5 * attrs["energy"] + 0.5 * arousal
    spec.bars = bars or 16
    spec.sections = _plan_sections(spec, reg)
    return spec


def _plan_sections(spec: GenerationSpec, reg) -> list[str]:
    """Walk the section-transition grammar to plan the skeleton's form."""
    n_sections = max(2, min(6, spec.bars // 8 + 1))
    plan = ["intro"] if spec.bars >= 24 else []
    current = plan[-1] if plan else "verse"
    if not plan:
        plan = [current]
    while len(plan) < n_sections:
        candidates = [(s, reg.weight(f"form.transition.{current}->{s}", 0.05))
                      for s in SECTIONS if s != "outro"]
        candidates.sort(key=lambda kv: -kv[1])
        nxt = candidates[0][0]
        if len(plan) >= 2 and plan[-1] == nxt:  # avoid stutter
            nxt = candidates[1][0]
        plan.append(nxt)
        current = nxt
    if spec.bars >= 24:
        plan[-1] = "outro"
    return plan
