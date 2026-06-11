"""Core music theory primitives: pitch classes, modes, chord qualities, keys.

Everything downstream (parameters, analysis, generation) builds on the
vocabulary defined here. All structures are plain Python so the engine has
zero dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# ---------------------------------------------------------------------------
# Modes / scales (interval sets from the tonic, in semitones)
# ---------------------------------------------------------------------------

MODES: dict[str, tuple[int, ...]] = {
    "ionian": (0, 2, 4, 5, 7, 9, 11),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "phrygian": (0, 1, 3, 5, 7, 8, 10),
    "lydian": (0, 2, 4, 6, 7, 9, 11),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "aeolian": (0, 2, 3, 5, 7, 8, 10),
    "locrian": (0, 1, 3, 5, 6, 8, 10),
    "harmonic_minor": (0, 2, 3, 5, 7, 8, 11),
    "melodic_minor": (0, 2, 3, 5, 7, 9, 11),
}
MODE_NAMES = list(MODES)

# Modes ranked from brightest to darkest (Russell's lydian-centric ordering),
# used when mapping affect words like "bright"/"dark" onto harmony.
MODE_BRIGHTNESS = {
    "lydian": 1.0,
    "ionian": 0.85,
    "mixolydian": 0.7,
    "dorian": 0.55,
    "melodic_minor": 0.45,
    "aeolian": 0.35,
    "harmonic_minor": 0.3,
    "phrygian": 0.15,
    "locrian": 0.0,
}

# ---------------------------------------------------------------------------
# Chord qualities (interval sets from the chord root)
# ---------------------------------------------------------------------------

CHORD_QUALITIES: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "dom7": (0, 4, 7, 10),
    "dim7": (0, 3, 6, 9),
    "m7b5": (0, 3, 6, 10),
    "minmaj7": (0, 3, 7, 11),
    "maj6": (0, 4, 7, 9),
    "min6": (0, 3, 7, 9),
    "add9": (0, 2, 4, 7),
    "maj9": (0, 2, 4, 7, 11),
}
QUALITY_NAMES = list(CHORD_QUALITIES)

# The eight qualities used for the core function-transition matrix; the rest
# are treated as colourations of these.
CORE_QUALITIES = ["maj", "min", "dim", "aug", "maj7", "min7", "dom7", "m7b5"]

# Sensory dissonance ranking of each quality, 0 = most consonant. Derived from
# interval-class vector roughness (Plomp & Levelt 1965; Huron 1994 aggregate
# dyad consonance), used to seed tension parameters.
QUALITY_TENSION = {
    "maj": 0.10, "min": 0.14, "maj6": 0.18, "min6": 0.24,
    "sus2": 0.26, "sus4": 0.28, "add9": 0.30, "maj7": 0.34,
    "min7": 0.36, "maj9": 0.40, "dom7": 0.50, "minmaj7": 0.58,
    "m7b5": 0.62, "dim": 0.68, "aug": 0.72, "dim7": 0.78,
}

ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII"]


def roman_for(degree: int, quality: str) -> str:
    """Roman-numeral label for a scale degree (0-6) and chord quality."""
    numeral = ROMAN[degree % 7]
    if quality.startswith("min") or quality in ("dim", "dim7", "m7b5", "min6"):
        numeral = numeral.lower()
    suffix = {
        "maj": "", "min": "", "dim": "°", "aug": "+", "dom7": "7",
        "maj7": "maj7", "min7": "7", "dim7": "°7", "m7b5": "ø7",
        "sus2": "sus2", "sus4": "sus4", "maj6": "6", "min6": "6",
        "add9": "add9", "maj9": "maj9", "minmaj7": "mM7",
    }[quality]
    return numeral + suffix


def diatonic_quality(mode: str, degree: int, sevenths: bool = False) -> str:
    """The chord quality built by stacking thirds on a degree of a mode."""
    scale = MODES[mode]
    members = [scale[(degree + step) % 7] + 12 * ((degree + step) // 7) for step in (0, 2, 4, 6)]
    rel = tuple(sorted({(m - members[0]) % 12 for m in members[: 4 if sevenths else 3]}))
    for name in (QUALITY_NAMES if sevenths else ["maj", "min", "dim", "aug", "sus2", "sus4"]):
        if tuple(sorted(set(CHORD_QUALITIES[name]))) == rel:
            return name
    return "maj7" if sevenths else "maj"  # unreachable for the modes above


@dataclass(frozen=True)
class Chord:
    """A chord event in a skeleton: absolute root pitch class + quality."""

    root: int                 # pitch class 0-11
    quality: str              # key into CHORD_QUALITIES
    degree: int | None = None # scale degree in the active key, when diatonic
    duration_beats: float = 4.0

    @property
    def pitch_classes(self) -> tuple[int, ...]:
        return tuple((self.root + iv) % 12 for iv in CHORD_QUALITIES[self.quality])

    def name(self) -> str:
        pretty = {
            "maj": "", "min": "m", "dim": "dim", "aug": "aug", "dom7": "7",
            "maj7": "maj7", "min7": "m7", "dim7": "dim7", "m7b5": "m7b5",
            "sus2": "sus2", "sus4": "sus4", "maj6": "6", "min6": "m6",
            "add9": "add9", "maj9": "maj9", "minmaj7": "mMaj7",
        }[self.quality]
        return NOTE_NAMES[self.root] + pretty

    def voicing(self, octave: int = 4) -> list[int]:
        base = 12 * (octave + 1) + self.root
        return [base + iv for iv in CHORD_QUALITIES[self.quality]]


# ---------------------------------------------------------------------------
# Krumhansl & Kessler (1982) tonal hierarchy profiles, used both for key
# detection (Krumhansl-Schmuckler algorithm) and as melodic stability priors.
# ---------------------------------------------------------------------------

KRUMHANSL_MAJOR = (6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88)
KRUMHANSL_MINOR = (6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17)


def key_name(tonic: int, minor: bool) -> str:
    return f"{NOTE_NAMES[tonic]} {'minor' if minor else 'major'}"


ALL_KEYS = [(pc, minor) for minor in (False, True) for pc in range(12)]


def correlate(profile: tuple[float, ...], histogram: list[float]) -> float:
    """Pearson correlation between a key profile and a pitch-class histogram."""
    n = 12
    mp = sum(profile) / n
    mh = sum(histogram) / n
    num = sum((profile[i] - mp) * (histogram[i] - mh) for i in range(n))
    dp = sum((profile[i] - mp) ** 2 for i in range(n)) ** 0.5
    dh = sum((histogram[i] - mh) ** 2 for i in range(n)) ** 0.5
    if dp == 0 or dh == 0:
        return 0.0
    return num / (dp * dh)
