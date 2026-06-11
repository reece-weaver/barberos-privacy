"""Programmatic generation of the full parameter registry (~33,000 parameters).

Every parameter family encodes one body of music research as a weighting
scheme over a structured grid (genre x degree x quality, mode x pitch-class,
emotion x feature, ...). See research.py for the provenance of each family.

The registry is deterministic: building it twice yields identical weights.
"""

from __future__ import annotations

import math
from functools import lru_cache

from ..theory import (
    CHORD_QUALITIES, CORE_QUALITIES, KRUMHANSL_MAJOR, KRUMHANSL_MINOR,
    MODES, MODE_BRIGHTNESS, MODE_NAMES, NOTE_NAMES, QUALITY_NAMES,
    QUALITY_TENSION, diatonic_quality, key_name, roman_for,
)
from .schema import Registry

# ---------------------------------------------------------------------------
# Vocabularies
# ---------------------------------------------------------------------------

# Genre attribute table. Fields:
#   tempo: (centre BPM, spread)   swing: 0..1      sync: syncopation 0..1
#   seventh: 7th/extension usage  chroma: borrowed-chord appetite
#   energy / dark / acoustic: 0..1 aesthetic axes
#   four_floor / halftime: drum archetypes      hat_div: hi-hat notes per beat
#   modes: preferred modes in descending order of idiomatic use
GENRES: dict[str, dict] = {
    "pop":           dict(tempo=(116, 18), swing=0.05, sync=0.35, seventh=0.25, chroma=0.18,
                          energy=0.62, dark=0.30, acoustic=0.40, four_floor=False, halftime=False,
                          hat_div=2, modes=("ionian", "aeolian", "mixolydian")),
    "rock":          dict(tempo=(126, 22), swing=0.05, sync=0.30, seventh=0.15, chroma=0.25,
                          energy=0.75, dark=0.42, acoustic=0.55, four_floor=False, halftime=False,
                          hat_div=2, modes=("ionian", "mixolydian", "aeolian")),
    "indie_rock":    dict(tempo=(118, 20), swing=0.08, sync=0.32, seventh=0.30, chroma=0.22,
                          energy=0.60, dark=0.40, acoustic=0.60, four_floor=False, halftime=False,
                          hat_div=2, modes=("ionian", "dorian", "aeolian")),
    "punk":          dict(tempo=(168, 25), swing=0.02, sync=0.18, seventh=0.05, chroma=0.18,
                          energy=0.95, dark=0.45, acoustic=0.50, four_floor=False, halftime=False,
                          hat_div=2, modes=("ionian", "mixolydian", "aeolian")),
    "metal":         dict(tempo=(140, 35), swing=0.02, sync=0.40, seventh=0.10, chroma=0.45,
                          energy=0.95, dark=0.80, acoustic=0.25, four_floor=False, halftime=False,
                          hat_div=2, modes=("aeolian", "phrygian", "harmonic_minor", "locrian")),
    "folk":          dict(tempo=(102, 18), swing=0.12, sync=0.18, seventh=0.12, chroma=0.10,
                          energy=0.40, dark=0.32, acoustic=0.95, four_floor=False, halftime=False,
                          hat_div=2, modes=("ionian", "mixolydian", "dorian")),
    "country":       dict(tempo=(112, 18), swing=0.18, sync=0.20, seventh=0.18, chroma=0.12,
                          energy=0.55, dark=0.28, acoustic=0.85, four_floor=False, halftime=False,
                          hat_div=2, modes=("ionian", "mixolydian")),
    "blues":         dict(tempo=(96, 22), swing=0.55, sync=0.40, seventh=0.65, chroma=0.35,
                          energy=0.55, dark=0.50, acoustic=0.75, four_floor=False, halftime=False,
                          hat_div=3, modes=("mixolydian", "dorian", "aeolian")),
    "jazz":          dict(tempo=(140, 45), swing=0.62, sync=0.55, seventh=0.95, chroma=0.70,
                          energy=0.55, dark=0.45, acoustic=0.80, four_floor=False, halftime=False,
                          hat_div=3, modes=("dorian", "ionian", "melodic_minor", "mixolydian")),
    "bossa_nova":    dict(tempo=(126, 14), swing=0.15, sync=0.62, seventh=0.92, chroma=0.55,
                          energy=0.42, dark=0.35, acoustic=0.85, four_floor=False, halftime=False,
                          hat_div=4, modes=("ionian", "dorian", "lydian")),
    "funk":          dict(tempo=(104, 14), swing=0.30, sync=0.80, seventh=0.70, chroma=0.30,
                          energy=0.80, dark=0.35, acoustic=0.55, four_floor=False, halftime=False,
                          hat_div=4, modes=("dorian", "mixolydian")),
    "soul":          dict(tempo=(92, 16), swing=0.30, sync=0.45, seventh=0.75, chroma=0.35,
                          energy=0.55, dark=0.35, acoustic=0.65, four_floor=False, halftime=False,
                          hat_div=4, modes=("ionian", "dorian", "aeolian")),
    "rnb":           dict(tempo=(82, 16), swing=0.35, sync=0.55, seventh=0.80, chroma=0.35,
                          energy=0.50, dark=0.38, acoustic=0.35, four_floor=False, halftime=True,
                          hat_div=4, modes=("aeolian", "dorian", "ionian")),
    "hiphop":        dict(tempo=(92, 14), swing=0.40, sync=0.55, seventh=0.45, chroma=0.25,
                          energy=0.65, dark=0.50, acoustic=0.25, four_floor=False, halftime=True,
                          hat_div=4, modes=("aeolian", "dorian", "phrygian")),
    "trap":          dict(tempo=(140, 12), swing=0.20, sync=0.60, seventh=0.30, chroma=0.30,
                          energy=0.70, dark=0.65, acoustic=0.05, four_floor=False, halftime=True,
                          hat_div=4, modes=("aeolian", "phrygian", "harmonic_minor")),
    "house":         dict(tempo=(124, 6), swing=0.18, sync=0.45, seventh=0.55, chroma=0.20,
                          energy=0.75, dark=0.35, acoustic=0.05, four_floor=True, halftime=False,
                          hat_div=2, modes=("aeolian", "dorian", "ionian")),
    "techno":        dict(tempo=(132, 8), swing=0.08, sync=0.40, seventh=0.20, chroma=0.30,
                          energy=0.85, dark=0.70, acoustic=0.02, four_floor=True, halftime=False,
                          hat_div=2, modes=("aeolian", "phrygian", "dorian")),
    "trance":        dict(tempo=(138, 6), swing=0.02, sync=0.30, seventh=0.25, chroma=0.15,
                          energy=0.85, dark=0.40, acoustic=0.02, four_floor=True, halftime=False,
                          hat_div=2, modes=("aeolian", "ionian", "lydian")),
    "drum_and_bass": dict(tempo=(174, 6), swing=0.10, sync=0.70, seventh=0.40, chroma=0.25,
                          energy=0.90, dark=0.55, acoustic=0.05, four_floor=False, halftime=False,
                          hat_div=2, modes=("aeolian", "dorian", "phrygian")),
    "ambient":       dict(tempo=(70, 20), swing=0.05, sync=0.10, seventh=0.60, chroma=0.25,
                          energy=0.15, dark=0.45, acoustic=0.30, four_floor=False, halftime=False,
                          hat_div=1, modes=("lydian", "ionian", "dorian", "aeolian")),
    "lofi":          dict(tempo=(78, 10), swing=0.45, sync=0.40, seventh=0.85, chroma=0.40,
                          energy=0.30, dark=0.45, acoustic=0.45, four_floor=False, halftime=True,
                          hat_div=4, modes=("dorian", "aeolian", "ionian")),
    "classical":     dict(tempo=(108, 40), swing=0.02, sync=0.15, seventh=0.35, chroma=0.45,
                          energy=0.50, dark=0.40, acoustic=1.00, four_floor=False, halftime=False,
                          hat_div=2, modes=("ionian", "aeolian", "harmonic_minor")),
    "cinematic":     dict(tempo=(96, 30), swing=0.02, sync=0.20, seventh=0.40, chroma=0.50,
                          energy=0.60, dark=0.55, acoustic=0.70, four_floor=False, halftime=False,
                          hat_div=2, modes=("aeolian", "ionian", "dorian", "phrygian")),
    "reggae":        dict(tempo=(76, 10), swing=0.25, sync=0.65, seventh=0.40, chroma=0.12,
                          energy=0.50, dark=0.32, acoustic=0.60, four_floor=False, halftime=False,
                          hat_div=2, modes=("ionian", "aeolian", "mixolydian")),
}
GENRE_NAMES = list(GENRES)

# Emotions on the Russell (1980) circumplex: (valence, arousal) in [0, 1].
EMOTIONS: dict[str, tuple[float, float]] = {
    "joy": (0.90, 0.70), "euphoria": (0.95, 0.95), "triumph": (0.85, 0.80),
    "hope": (0.75, 0.50), "serenity": (0.80, 0.20), "tenderness": (0.70, 0.30),
    "wonder": (0.70, 0.55), "nostalgia": (0.45, 0.35), "longing": (0.35, 0.40),
    "melancholy": (0.25, 0.30), "sadness": (0.15, 0.25), "grief": (0.05, 0.45),
    "fear": (0.10, 0.80), "tension": (0.20, 0.85), "anger": (0.10, 0.90),
    "defiance": (0.30, 0.85),
}
EMOTION_NAMES = list(EMOTIONS)

# Sixteen perceptual feature axes (Juslin & Lindstrom 2010 cue space) crossed
# with five intensity levels to form the emotion->feature family.
FEATURE_AXES = [
    "tempo", "mode_brightness", "dissonance", "syncopation", "register",
    "dynamics", "density", "staccato", "harmonic_rhythm", "melodic_range",
    "chromaticism", "space", "swing", "repetition", "bass_weight", "ornamentation",
]
FEATURE_LEVELS = ["very_low", "low", "mid", "high", "very_high"]

SECTIONS = ["intro", "verse", "prechorus", "chorus", "post_chorus", "bridge",
            "breakdown", "drop", "solo", "interlude", "outro", "refrain"]

ROLES = ["lead", "comp", "pad", "bass", "arp", "counter",
         "texture", "drums", "perc", "fx", "octave_double", "drone"]

DRUM_ROLES = ["kick", "snare", "hat", "perc"]

# 64 General MIDI instruments (program numbers) used by the skeleton exporter.
INSTRUMENTS: dict[str, int] = {
    "acoustic_grand": 0, "bright_piano": 1, "electric_grand": 2, "honky_tonk": 3,
    "ep_rhodes": 4, "ep_dx": 5, "clavinet": 7,
    "celesta": 8, "glockenspiel": 9, "music_box": 10, "vibraphone": 11,
    "marimba": 12, "xylophone": 13, "tubular_bells": 14, "dulcimer": 15,
    "drawbar_organ": 16, "rock_organ": 18, "church_organ": 19,
    "accordion": 21, "harmonica": 22, "nylon_guitar": 24, "steel_guitar": 25,
    "jazz_guitar": 26, "clean_guitar": 27, "muted_guitar": 28, "overdrive_guitar": 29,
    "distortion_guitar": 30, "acoustic_bass": 32,
    "finger_bass": 33, "pick_bass": 34, "fretless_bass": 35, "slap_bass": 36,
    "synth_bass_1": 38, "synth_bass_2": 39, "violin": 40, "viola": 41,
    "cello": 42, "contrabass": 43, "tremolo_strings": 44, "pizzicato": 45,
    "harp": 46, "timpani": 47, "string_ensemble": 48, "slow_strings": 49,
    "synth_strings": 50, "choir_aahs": 52, "voice_oohs": 53, "synth_voice": 54,
    "trumpet": 56, "trombone": 57, "tuba": 58, "french_horn": 60,
    "brass_section": 61, "soprano_sax": 64, "alto_sax": 65, "tenor_sax": 66,
    "oboe": 68, "clarinet": 71, "flute": 73, "pan_flute": 75,
    "square_lead": 80, "saw_lead": 81, "warm_pad": 89, "halo_pad": 94,
}
INSTRUMENT_NAMES = list(INSTRUMENTS)
assert len(INSTRUMENT_NAMES) == 64

DURATIONS = [0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.25, 1.5,
             1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 6.0, 8.0]

CONTOUR_BASES = ["arch", "inverted_arch", "ascending", "descending",
                 "wave", "plateau", "zigzag", "terraced"]
CONTOUR_VARIANTS = ["narrow", "moderate", "wide", "extreme"]

CADENCE_BASES = [
    "authentic_perfect", "authentic_imperfect", "plagal", "half", "deceptive",
    "phrygian_half", "picardy", "backdoor", "andalusian", "ii_V_I",
    "double_plagal", "leading_tone",
]

TEMPO_BUCKETS = list(range(40, 240, 5))  # 40 buckets of 5 BPM

HUMANIZE_ROLES = ["drums", "bass", "comp", "lead"]
HUMANIZE_ASPECTS = ["timing_jitter", "velocity_jitter", "push", "drag",
                    "downbeat_accent", "offbeat_accent", "ghost_notes", "fill_frequency"]

# Piston's table of usual root progressions (common practice), expressed as
# from-degree -> {to-degree: strength}. Unlisted moves get a floor weight.
DEGREE_FLOW: dict[int, dict[int, float]] = {
    0: {3: 0.80, 4: 0.85, 5: 0.70, 1: 0.55, 2: 0.45, 6: 0.40, 0: 0.50},
    1: {4: 0.95, 6: 0.70, 3: 0.45, 0: 0.40, 2: 0.30, 5: 0.35, 1: 0.40},
    2: {5: 0.85, 3: 0.70, 1: 0.35, 0: 0.35, 4: 0.30, 6: 0.25, 2: 0.35},
    3: {4: 0.90, 0: 0.75, 1: 0.65, 6: 0.45, 5: 0.40, 2: 0.30, 3: 0.45},
    4: {0: 1.00, 5: 0.75, 3: 0.45, 1: 0.25, 2: 0.20, 6: 0.30, 4: 0.40},
    5: {1: 0.85, 4: 0.75, 3: 0.80, 0: 0.50, 2: 0.35, 6: 0.25, 5: 0.40},
    6: {0: 0.95, 2: 0.60, 5: 0.45, 3: 0.30, 1: 0.25, 4: 0.45, 6: 0.30},
}

# Borrowed/chromatic chord prevalence relative to the tonic (root offset in
# semitones, quality) -> base strength before genre scaling.
BORROWED_BASE: dict[tuple[int, str], float] = {
    (10, "maj"): 0.85,   # bVII
    (8, "maj"): 0.75,    # bVI
    (5, "min"): 0.70,    # iv borrowed in major
    (3, "maj"): 0.70,    # bIII
    (1, "maj"): 0.45,    # bII Neapolitan
    (2, "maj"): 0.55,    # II as V/V
    (2, "dom7"): 0.60,   # V7/V
    (9, "dom7"): 0.55,   # V7/ii
    (4, "dom7"): 0.50,   # V7/vi
    (7, "min"): 0.40,    # v minor (modal)
    (0, "min"): 0.35,    # parallel minor tonic
    (6, "dim7"): 0.40,   # #IV dim passing
}


def gauss(x: float, mu: float, sigma: float) -> float:
    return math.exp(-((x - mu) ** 2) / (2 * sigma * sigma))


def _clamp(x: float) -> float:
    return min(1.0, max(0.0, x))


# ---------------------------------------------------------------------------
# Family builders. Each takes the registry and adds one family.
# ---------------------------------------------------------------------------

def _f_key_profile(reg: Registry) -> None:
    """24 keys x 12 pitch classes: Krumhansl-Kessler tonal hierarchies."""
    for tonic in range(12):
        for minor in (False, True):
            profile = KRUMHANSL_MINOR if minor else KRUMHANSL_MAJOR
            for pc in range(12):
                raw = profile[(pc - tonic) % 12]
                reg.add(
                    f"tonality.key_profile.{key_name(tonic, minor).replace(' ', '_')}.pc_{NOTE_NAMES[pc]}",
                    "tonality.key_profile", (raw - 2.0) / 4.5, (tonic, minor, pc),
                )


def _f_mode_degree_quality(reg: Registry) -> None:
    """9 modes x 7 degrees x 16 qualities: how idiomatic a quality is on a degree."""
    for mode, scale in MODES.items():
        scale_set = set(scale)
        for degree in range(7):
            stacked_triad = diatonic_quality(mode, degree)
            stacked_7th = diatonic_quality(mode, degree, sevenths=True)
            root = scale[degree]
            for quality in QUALITY_NAMES:
                pcs = {(root + iv) % 12 for iv in CHORD_QUALITIES[quality]}
                in_scale = len(pcs & scale_set) / len(pcs)
                w = 0.55 * in_scale
                if quality == stacked_triad:
                    w += 0.40
                elif quality == stacked_7th:
                    w += 0.35
                elif in_scale == 1.0:
                    w += 0.15
                reg.add(
                    f"harmony.fit.{mode}.deg{degree + 1}.{quality}",
                    "harmony.mode_degree_quality", _clamp(w), (mode, degree, quality),
                )


def _chord_function_label(degree: int, quality: str) -> str:
    return roman_for(degree, quality)


def _f_transition_core(reg: Registry) -> None:
    """56x56 chord-function transition matrix (7 degrees x 8 core qualities)."""
    diatonic_7ths = {d: diatonic_quality("ionian", d, sevenths=True) for d in range(7)}
    diatonic_triads = {d: diatonic_quality("ionian", d) for d in range(7)}
    for d1 in range(7):
        for q1 in CORE_QUALITIES:
            for d2 in range(7):
                for q2 in CORE_QUALITIES:
                    w = 0.6 * DEGREE_FLOW[d1].get(d2, 0.15)
                    # Diatonic stacks are the default voice of each degree.
                    if q2 in (diatonic_triads[d2], diatonic_7ths[d2]):
                        w += 0.18
                    if q1 in (diatonic_triads[d1], diatonic_7ths[d1]):
                        w += 0.08
                    # Dominant-quality chords pull down a fifth (secondary dominants).
                    if q1 == "dom7" and (MODES["ionian"][d2] - MODES["ionian"][d1]) % 12 == 5:
                        w += 0.25
                    # Leading-tone diminished resolves up a step.
                    if q1 in ("dim", "m7b5") and (d2 - d1) % 7 == 1:
                        w += 0.18
                    if q1 == "aug":
                        w *= 0.55  # augmented chords are rare connectors
                    reg.add(
                        f"harmony.transition.core.{_chord_function_label(d1, q1)}->"
                        f"{_chord_function_label(d2, q2)}",
                        "harmony.transition.core", _clamp(w), (d1, q1, d2, q2),
                    )


def _f_transition_genre(reg: Registry) -> None:
    """24 genres x 14x14 condensed transitions (degree x triad/seventh)."""
    boosts = {
        "blues": {(0, 3): 0.30, (3, 0): 0.30, (4, 3): 0.35, (0, 0): 0.20},
        "jazz": {(1, 4): 0.35, (4, 0): 0.30, (5, 1): 0.25, (2, 5): 0.20},
        "bossa_nova": {(1, 4): 0.30, (4, 0): 0.25, (3, 2): 0.15},
        "punk": {(0, 3): 0.25, (3, 4): 0.30, (4, 0): 0.25},
        "rock": {(0, 3): 0.20, (3, 4): 0.20, (4, 3): 0.20},
        "pop": {(0, 4): 0.20, (4, 5): 0.25, (5, 3): 0.30, (3, 0): 0.25},
        "house": {(5, 3): 0.25, (3, 0): 0.20, (0, 5): 0.20},
        "trance": {(5, 2): 0.25, (2, 6): 0.20, (5, 3): 0.20},
        "reggae": {(0, 3): 0.30, (3, 0): 0.30},
        "folk": {(0, 3): 0.20, (3, 4): 0.20, (4, 0): 0.25},
        "soul": {(1, 4): 0.25, (3, 2): 0.20, (2, 5): 0.20},
        "rnb": {(1, 4): 0.25, (3, 2): 0.25},
        "lofi": {(1, 4): 0.30, (4, 0): 0.20, (3, 2): 0.20},
        "metal": {(0, 5): 0.25, (5, 4): 0.20, (0, 1): 0.15},
        "cinematic": {(0, 5): 0.25, (5, 3): 0.25},
    }
    for genre, attrs in GENRES.items():
        gb = boosts.get(genre, {})
        for d1 in range(7):
            for s1 in (False, True):
                for d2 in range(7):
                    for s2 in (False, True):
                        w = 0.55 * DEGREE_FLOW[d1].get(d2, 0.15) + gb.get((d1, d2), 0.0)
                        sev = attrs["seventh"]
                        w += (0.25 * sev if s2 else 0.25 * (1 - sev))
                        f1 = f"deg{d1 + 1}{'7' if s1 else ''}"
                        f2 = f"deg{d2 + 1}{'7' if s2 else ''}"
                        reg.add(
                            f"harmony.transition.{genre}.{f1}->{f2}",
                            "harmony.transition.genre", _clamp(w), (genre, d1, s1, d2, s2),
                        )


def _f_borrowed(reg: Registry) -> None:
    """24 genres x 12 chromatic roots x 8 qualities: borrowed-chord appetite."""
    for genre, attrs in GENRES.items():
        chroma = attrs["chroma"]
        for offset in range(12):
            for quality in CORE_QUALITIES:
                base = BORROWED_BASE.get((offset, quality), 0.10)
                w = base * (0.35 + 0.65 * chroma)
                if offset in MODES["ionian"] and base == 0.10:
                    w += 0.08  # diatonic roots are mildly available even unlisted
                reg.add(
                    f"harmony.borrowed.{genre}.root+{offset}.{quality}",
                    "harmony.borrowed", _clamp(w), (genre, offset, quality),
                )


def _f_cadence(reg: Registry) -> None:
    """9 modes x 24 cadence types (12 bases x triad/seventh)."""
    base_strength = {
        "authentic_perfect": 1.00, "authentic_imperfect": 0.80, "plagal": 0.70,
        "half": 0.65, "deceptive": 0.60, "phrygian_half": 0.45, "picardy": 0.40,
        "backdoor": 0.50, "andalusian": 0.45, "ii_V_I": 0.85,
        "double_plagal": 0.55, "leading_tone": 0.60,
    }
    minor_modes = {"aeolian", "phrygian", "harmonic_minor", "melodic_minor", "locrian", "dorian"}
    for mode in MODE_NAMES:
        is_minor = mode in minor_modes
        has_leading_tone = 11 in MODES[mode]
        for base in CADENCE_BASES:
            for sev in (False, True):
                w = base_strength[base]
                if base in ("authentic_perfect", "authentic_imperfect", "leading_tone", "ii_V_I"):
                    w *= 1.0 if has_leading_tone else 0.55
                if base == "phrygian_half":
                    w = 0.85 if mode in ("phrygian", "aeolian", "harmonic_minor") else 0.30
                if base == "picardy":
                    w = 0.55 if is_minor else 0.05
                if base == "andalusian":
                    w = 0.80 if mode in ("phrygian", "aeolian", "harmonic_minor") else 0.25
                if base in ("backdoor", "double_plagal"):
                    w *= 1.25 if mode in ("mixolydian", "dorian") else 0.85
                w *= 0.92 if sev else 1.0
                reg.add(
                    f"harmony.cadence.{mode}.{base}{'_7th' if sev else ''}",
                    "harmony.cadence", _clamp(w), (mode, base, sev),
                )


def _f_voice_leading(reg: Registry) -> None:
    """12x12 pitch-class motion: smoothness weight (Tymoczko geometry)."""
    for a in range(12):
        for b in range(12):
            dist = min((b - a) % 12, (a - b) % 12)
            w = {0: 1.0, 1: 0.85, 2: 0.70, 3: 0.45, 4: 0.35, 5: 0.30, 6: 0.20}[dist]
            reg.add(f"voice.motion.{NOTE_NAMES[a]}->{NOTE_NAMES[b]}",
                    "voice.leading", w, (a, b))


def _f_tension(reg: Registry) -> None:
    """16 qualities x 12 roots-relative-to-tonic x 4 inversions: tension value."""
    root_tension = [0.05, 0.80, 0.45, 0.55, 0.40, 0.25, 0.85, 0.20, 0.60, 0.35, 0.50, 0.70]
    for quality in QUALITY_NAMES:
        n_members = len(CHORD_QUALITIES[quality])
        for rel_root in range(12):
            for inv in range(4):
                w = 0.55 * QUALITY_TENSION[quality] + 0.30 * root_tension[rel_root]
                w += 0.15 * (min(inv, n_members - 1) / 3)  # higher inversions less stable
                reg.add(
                    f"harmony.tension.{quality}.root+{rel_root}.inv{inv}",
                    "harmony.tension", _clamp(w), (quality, rel_root, inv),
                )


def _f_interval_bigram(reg: Registry) -> None:
    """25x25 melodic interval transitions (-12..+12 semitones).

    Encodes Narmour/Huron expectancy: small intervals dominate, large leaps
    are followed by a step back in the opposite direction (gap fill).
    """
    for i1 in range(-12, 13):
        for i2 in range(-12, 13):
            w = 0.55 * gauss(abs(i2), 0, 3.5)            # proximity prior
            if abs(i1) >= 5:                              # post-leap gap fill
                if i1 * i2 < 0 and abs(i2) <= 2:
                    w += 0.40
                elif i1 * i2 > 0 and abs(i2) >= 5:
                    w -= 0.20
            else:                                         # steps continue direction
                if i1 * i2 > 0 and abs(i2) <= 2:
                    w += 0.18
            if i2 == 0:
                w += 0.10                                 # repeated notes are common
            if abs(i2) in (6, 11):                        # tritone/M7 leaps rare
                w -= 0.15
            reg.add(f"melody.bigram.{i1:+d}->{i2:+d}",
                    "melody.interval_bigram", _clamp(w), (i1, i2))


def _f_interval_trigram(reg: Registry) -> None:
    """13x13x13 folded-interval trigrams (magnitude 0..12, sign folded)."""
    for a in range(13):
        for b in range(13):
            for c in range(13):
                w = 0.45 * gauss(b, 0, 3.5) * (0.5 + 0.5 * gauss(c, 0, 3.5))
                if a >= 5 and b <= 2:
                    w += 0.25  # leap then fill
                if a <= 2 and b <= 2 and c <= 2:
                    w += 0.20  # stepwise lines flow
                if a >= 5 and b >= 5 and c >= 5:
                    w -= 0.20  # triple leaps are angular
                reg.add(f"melody.trigram.{a}.{b}.{c}",
                        "melody.interval_trigram", _clamp(w), (a, b, c))


def _f_degree_tendency(reg: Registry) -> None:
    """9 modes x 12 chromatic degrees x 12 targets: tendency-tone resolution."""
    for mode, scale in MODES.items():
        scale_set = set(scale)
        stability = {pc: (KRUMHANSL_MINOR if 3 in scale else KRUMHANSL_MAJOR)[pc] / 6.35
                     for pc in range(12)}
        for src in range(12):
            for dst in range(12):
                dist = min((dst - src) % 12, (src - dst) % 12)
                w = 0.40 * gauss(dist, 1.2, 1.6) * (0.4 + 0.6 * stability[dst])
                if dst in scale_set:
                    w += 0.12
                if src == 11 and dst == 0:
                    w += 0.35  # leading tone -> tonic
                if src == 5 and dst == 4:
                    w += 0.25  # fa -> mi
                if src not in scale_set and dist == 1 and dst in scale_set:
                    w += 0.25  # chromatic neighbours resolve by semitone
                reg.add(f"melody.tendency.{mode}.{src}->{dst}",
                        "melody.degree_tendency", _clamp(w), (mode, src, dst))


def _f_note_chord_consonance(reg: Registry) -> None:
    """12 key pitch classes x 56 chord functions: melodic fit over a chord."""
    scale = MODES["ionian"]
    for pc in range(12):
        for degree in range(7):
            chord_root = scale[degree]
            for quality in CORE_QUALITIES:
                chord_pcs = {(chord_root + iv) % 12 for iv in CHORD_QUALITIES[quality]}
                rel = (pc - chord_root) % 12
                if pc in chord_pcs:
                    w = 0.95
                elif rel in (2, 9):       # 9th / 13th colour tones
                    w = 0.62
                elif rel in (5,):         # 11th: avoid over major thirds
                    w = 0.35 if 4 in CHORD_QUALITIES[quality] else 0.55
                elif rel in (1, 6, 11):   # b9 / #11 / maj7 clashes
                    w = 0.22
                else:
                    w = 0.40
                if pc in scale:
                    w += 0.05
                reg.add(
                    f"melody.consonance.pc{NOTE_NAMES[pc]}.over."
                    f"{_chord_function_label(degree, quality)}",
                    "melody.note_chord_consonance", _clamp(w), (pc, degree, quality),
                )


def _contour_height(base: str, t: float) -> float:
    if base == "arch":
        return math.sin(math.pi * t)
    if base == "inverted_arch":
        return 1 - math.sin(math.pi * t)
    if base == "ascending":
        return t
    if base == "descending":
        return 1 - t
    if base == "wave":
        return 0.5 + 0.5 * math.sin(2 * math.pi * t)
    if base == "plateau":
        return 0.8 if 0.2 < t < 0.8 else 0.3
    if base == "zigzag":
        return abs((t * 4) % 2 - 1)
    return min(1.0, math.floor(t * 4) / 3)  # terraced


def _f_contour(reg: Registry) -> None:
    """32 contour shapes x 16 positions: target melodic height curves."""
    spans = {"narrow": 0.35, "moderate": 0.6, "wide": 0.85, "extreme": 1.0}
    for base in CONTOUR_BASES:
        for variant in CONTOUR_VARIANTS:
            span = spans[variant]
            for pos in range(16):
                h = _contour_height(base, pos / 15)
                w = 0.5 + span * (h - 0.5)
                reg.add(f"melody.contour.{base}_{variant}.pos{pos:02d}",
                        "melody.contour", _clamp(w), (base, variant, pos))


def _f_duration_bigram(reg: Registry) -> None:
    """16x16 duration transitions: rhythmic continuity and simple ratios."""
    for d1 in DURATIONS:
        for d2 in DURATIONS:
            ratio = max(d1, d2) / min(d1, d2)
            w = 0.45 * gauss(math.log2(ratio), 0, 0.8)
            if ratio in (1.0, 2.0, 4.0):
                w += 0.30
            elif abs(ratio - 1.5) < 1e-9 or abs(ratio - 3.0) < 1e-9:
                w += 0.18  # dotted relationships
            reg.add(f"rhythm.duration.{d1}->{d2}",
                    "rhythm.duration_bigram", _clamp(w), (d1, d2))


def _onset_weight(genre: str, role: str, step: int) -> float:
    """Onset probability for a drum role on a 32-step (two-bar, 16th) grid."""
    attrs = GENRES[genre]
    beat = step % 4 == 0           # quarter-note positions
    bar_beat = (step // 4) % 4     # 0..3 beat index within the bar
    eighth = step % 2 == 0
    w = 0.05
    if role == "kick":
        if attrs["four_floor"]:
            w = 0.97 if beat else 0.06
        elif attrs["halftime"]:
            w = 0.95 if step % 32 == 0 else (0.5 if step % 16 == 10 else 0.10)
        else:
            w = 0.95 if bar_beat == 0 and beat else (0.55 if bar_beat == 2 and beat else 0.12)
        if not beat and not attrs["four_floor"]:
            w += 0.30 * attrs["sync"] * (0.5 if eighth else 0.35)
    elif role == "snare":
        if attrs["halftime"]:
            w = 0.95 if step % 16 == 12 else 0.06
        elif genre == "reggae":
            w = 0.90 if step % 16 == 8 else 0.05  # one drop
        elif genre == "drum_and_bass":
            w = 0.92 if step % 16 in (4, 10) else 0.08
        else:
            w = 0.93 if bar_beat in (1, 3) and beat else 0.05
        if not beat:
            w += 0.25 * attrs["sync"] * 0.4  # ghost territory
    elif role == "hat":
        div = attrs["hat_div"]
        if div == 1:
            w = 0.5 if beat else 0.03
        elif div == 2:
            w = 0.85 if eighth else 0.10 + 0.4 * attrs["sync"] * 0.3
        elif div == 3:
            w = 0.8 if step % 4 in (0, 3) else (0.45 if step % 4 == 2 else 0.10)  # swung
        else:
            w = 0.75
        if attrs["four_floor"] and step % 4 == 2:
            w = max(w, 0.9)  # offbeat open hat
    else:  # perc
        w = 0.10 + 0.55 * attrs["sync"] * gauss((step * 7) % 16, 8, 5) / 1.0
        if genre in ("bossa_nova", "funk", "reggae", "house"):
            w += 0.15 if step % 8 in (3, 6) else 0.0
    return _clamp(w * (0.5 + 0.5 * attrs["energy"] + 0.2))


def _f_groove_onset(reg: Registry) -> None:
    """24 genres x 4 drum roles x 32 grid steps: onset probability grids."""
    for genre in GENRE_NAMES:
        for role in DRUM_ROLES:
            for step in range(32):
                reg.add(f"groove.onset.{genre}.{role}.step{step:02d}",
                        "groove.onset", _onset_weight(genre, role, step),
                        (genre, role, step))


def _f_groove_accent(reg: Registry) -> None:
    """24 genres x 32 steps: dynamic accent template."""
    for genre, attrs in GENRES.items():
        for step in range(32):
            beat = step % 4 == 0
            bar_beat = (step // 4) % 4
            w = 0.75 if (beat and bar_beat == 0) else 0.55 if beat else 0.30
            if not beat:
                w += 0.30 * attrs["sync"]
            if attrs["swing"] > 0.3 and step % 2 == 1:
                w += 0.10
            reg.add(f"groove.accent.{genre}.step{step:02d}",
                    "groove.accent", _clamp(w), (genre, step))


def _f_microtiming(reg: Registry) -> None:
    """24 genres x 16 sub-positions: swing/push-pull microtiming amounts."""
    for genre, attrs in GENRES.items():
        for sub in range(16):
            offbeat = sub % 2 == 1
            w = attrs["swing"] * (0.85 if offbeat else 0.15)
            if genre in ("rnb", "lofi", "hiphop") and not offbeat:
                w += 0.20  # laid-back drag on downbeats too
            reg.add(f"groove.microtiming.{genre}.sub{sub:02d}",
                    "groove.microtiming", _clamp(w), (genre, sub))


def _f_tempo_affinity(reg: Registry) -> None:
    """24 genres x 40 tempo buckets: BPM plausibility curves."""
    for genre, attrs in GENRES.items():
        centre, spread = attrs["tempo"]
        for bpm in TEMPO_BUCKETS:
            w = gauss(bpm, centre, spread)
            w = max(w, 0.6 * gauss(bpm, centre / 2, spread / 2),
                    0.5 * gauss(bpm, centre * 2, spread * 2))  # half/double-time feels
            reg.add(f"tempo.affinity.{genre}.bpm{bpm:03d}",
                    "tempo.affinity", _clamp(w), (genre, bpm))


def _emotion_axis_target(emotion: str, axis: str) -> float:
    """Target level (0..1) of a feature axis for an emotion, from (v, a)."""
    v, a = EMOTIONS[emotion]
    return _clamp({
        "tempo": a, "mode_brightness": v, "dissonance": (1 - v) * (0.4 + 0.6 * a),
        "syncopation": 0.3 + 0.5 * a, "register": 0.35 + 0.45 * v,
        "dynamics": a, "density": a, "staccato": 0.2 + 0.6 * a,
        "harmonic_rhythm": 0.25 + 0.5 * a, "melodic_range": 0.3 + 0.4 * a,
        "chromaticism": (1 - v) * 0.7 + 0.1, "space": 1 - a,
        "swing": 0.25 + 0.3 * v - 0.15 * a, "repetition": 0.35 + 0.3 * a,
        "bass_weight": 0.3 + 0.5 * a, "ornamentation": 0.25 + 0.35 * v,
    }[axis])


def _f_emotion_feature(reg: Registry) -> None:
    """16 emotions x 16 feature axes x 5 levels: cue strengths."""
    level_pos = {lvl: i / 4 for i, lvl in enumerate(FEATURE_LEVELS)}
    for emotion in EMOTION_NAMES:
        for axis in FEATURE_AXES:
            target = _emotion_axis_target(emotion, axis)
            for level in FEATURE_LEVELS:
                w = gauss(level_pos[level], target, 0.22)
                reg.add(f"affect.feature.{emotion}.{axis}.{level}",
                        "affect.emotion_feature", _clamp(w), (emotion, axis, level))


# Residual key-character offsets from the historical key-affect literature
# (Schubart 1806), kept small: equal temperament flattens most of the effect.
KEY_CHARACTER = {0: 0.05, 2: 0.08, 4: 0.04, 5: 0.02, 7: 0.06, 9: 0.03}


def _f_key_emotion(reg: Registry) -> None:
    """24 keys x 16 emotions."""
    for tonic in range(12):
        for minor in (False, True):
            for emotion in EMOTION_NAMES:
                v, a = EMOTIONS[emotion]
                w = (1 - v) * 0.7 + 0.15 if minor else v * 0.7 + 0.15
                w += KEY_CHARACTER.get(tonic, 0.0) * (1 if not minor else -0.5)
                reg.add(
                    f"affect.key.{key_name(tonic, minor).replace(' ', '_')}.{emotion}",
                    "affect.key_emotion", _clamp(w), (tonic, minor, emotion),
                )


def _f_mode_emotion(reg: Registry) -> None:
    """9 modes x 16 emotions: brightness-valence alignment."""
    for mode in MODE_NAMES:
        bright = MODE_BRIGHTNESS[mode]
        for emotion in EMOTION_NAMES:
            v, a = EMOTIONS[emotion]
            w = 1 - abs(bright - v) * 0.9
            if mode in ("phrygian", "locrian", "harmonic_minor") and a > 0.7 and v < 0.4:
                w += 0.20  # dark high-arousal emotions love these modes
            reg.add(f"affect.mode.{mode}.{emotion}",
                    "affect.mode_emotion", _clamp(w), (mode, emotion))


def _f_genre_emotion(reg: Registry) -> None:
    """24 genres x 16 emotions."""
    for genre, attrs in GENRES.items():
        for emotion in EMOTION_NAMES:
            v, a = EMOTIONS[emotion]
            w = 1 - 0.55 * abs(attrs["energy"] - a) - 0.45 * abs((1 - attrs["dark"]) - v)
            reg.add(f"affect.genre.{genre}.{emotion}",
                    "affect.genre_emotion", _clamp(w), (genre, emotion))


def _f_emotion_chord(reg: Registry) -> None:
    """16 emotions x 16 qualities x 12 relative roots: chord colour affect."""
    root_dark = [0.2, 0.7, 0.45, 0.6, 0.3, 0.35, 0.75, 0.25, 0.65, 0.4, 0.55, 0.6]
    for emotion in EMOTION_NAMES:
        v, a = EMOTIONS[emotion]
        target_tension = (1 - v) * (0.35 + 0.65 * a)
        for quality in QUALITY_NAMES:
            minor_ish = quality.startswith("min") or quality in ("dim", "dim7", "m7b5")
            for rel_root in range(12):
                w = 0.55 * gauss(QUALITY_TENSION[quality], target_tension, 0.28)
                w += 0.25 * (1 - abs((1 if minor_ish else 0) - (1 - v)))
                w += 0.20 * (1 - abs(root_dark[rel_root] - (1 - v)))
                reg.add(
                    f"affect.chord.{emotion}.{quality}.root+{rel_root}",
                    "affect.emotion_chord", _clamp(w), (emotion, quality, rel_root),
                )


SECTION_FLOW: dict[str, dict[str, float]] = {
    "intro": {"verse": 0.9, "breakdown": 0.3, "refrain": 0.3, "drop": 0.25},
    "verse": {"prechorus": 0.8, "chorus": 0.7, "verse": 0.4, "refrain": 0.4, "bridge": 0.2},
    "prechorus": {"chorus": 0.95, "drop": 0.5},
    "chorus": {"verse": 0.7, "post_chorus": 0.6, "bridge": 0.45, "outro": 0.35, "chorus": 0.3},
    "post_chorus": {"verse": 0.8, "bridge": 0.4, "outro": 0.3},
    "bridge": {"chorus": 0.9, "solo": 0.35, "breakdown": 0.3, "outro": 0.25},
    "breakdown": {"drop": 0.9, "verse": 0.4, "chorus": 0.35},
    "drop": {"breakdown": 0.6, "verse": 0.5, "interlude": 0.4, "outro": 0.4},
    "solo": {"chorus": 0.8, "verse": 0.4, "bridge": 0.3},
    "interlude": {"verse": 0.6, "chorus": 0.5, "drop": 0.4},
    "outro": {},
    "refrain": {"verse": 0.7, "chorus": 0.4, "outro": 0.3},
}

SECTION_ENERGY = {
    "intro": 0.30, "verse": 0.45, "prechorus": 0.62, "chorus": 0.85,
    "post_chorus": 0.70, "bridge": 0.55, "breakdown": 0.35, "drop": 0.95,
    "solo": 0.80, "interlude": 0.40, "outro": 0.25, "refrain": 0.65,
}


def _f_section_transition(reg: Registry) -> None:
    for s1 in SECTIONS:
        for s2 in SECTIONS:
            w = SECTION_FLOW[s1].get(s2, 0.08)
            reg.add(f"form.transition.{s1}->{s2}", "form.section_transition", w, (s1, s2))


def _f_section_profile(reg: Registry) -> None:
    """12 sections x 16 feature axes: what each section dials up or down."""
    for section in SECTIONS:
        e = SECTION_ENERGY[section]
        for axis in FEATURE_AXES:
            w = {
                "tempo": 0.5, "mode_brightness": 0.5, "dissonance": 0.35 + 0.2 * (1 - e),
                "syncopation": 0.3 + 0.4 * e, "register": 0.3 + 0.5 * e,
                "dynamics": e, "density": e, "staccato": 0.4,
                "harmonic_rhythm": 0.35 + 0.3 * e, "melodic_range": 0.3 + 0.5 * e,
                "chromaticism": 0.55 if section == "bridge" else 0.3,
                "space": 1 - e, "swing": 0.4, "repetition": 0.7 if section in ("chorus", "drop", "refrain") else 0.4,
                "bass_weight": 0.3 + 0.6 * e, "ornamentation": 0.5 if section == "solo" else 0.35,
            }[axis]
            reg.add(f"form.profile.{section}.{axis}", "form.section_profile",
                    _clamp(w), (section, axis))


def _f_dynamics_curve(reg: Registry) -> None:
    """12 sections x 32 steps: within-section energy envelope."""
    shapes = {
        "intro": lambda t: 0.25 + 0.35 * t, "verse": lambda t: 0.45 + 0.10 * t,
        "prechorus": lambda t: 0.5 + 0.4 * t, "chorus": lambda t: 0.85 - 0.05 * math.sin(math.pi * t),
        "post_chorus": lambda t: 0.7, "bridge": lambda t: 0.5 + 0.25 * math.sin(math.pi * t),
        "breakdown": lambda t: 0.5 - 0.3 * t + (0.5 * t * t), "drop": lambda t: 0.95 - 0.1 * t,
        "solo": lambda t: 0.7 + 0.25 * t, "interlude": lambda t: 0.4,
        "outro": lambda t: 0.45 - 0.35 * t, "refrain": lambda t: 0.65,
    }
    for section in SECTIONS:
        fn = shapes[section]
        for step in range(32):
            reg.add(f"form.dynamics.{section}.step{step:02d}", "form.dynamics_curve",
                    _clamp(fn(step / 31)), (section, step))


# Instrument metadata for role/genre affinity: (low register 0..1, sustain 0..1,
# acoustic 0..1, energy 0..1).
@lru_cache(maxsize=None)
def _instrument_traits(name: str) -> tuple[float, float, float, float]:
    low = {"acoustic_bass": 1, "finger_bass": 1, "pick_bass": 1, "fretless_bass": 1,
           "slap_bass": 1, "synth_bass_1": 1, "synth_bass_2": 1, "tuba": 0.95,
           "contrabass": 0.95, "cello": 0.7, "timpani": 0.8, "trombone": 0.6}.get(name, 0.35)
    sustain = 0.9 if any(k in name for k in ("strings", "pad", "choir", "voice", "organ",
                                             "flute", "horn", "violin", "viola", "cello",
                                             "oboe", "clarinet", "sax")) else \
        0.2 if any(k in name for k in ("marimba", "xylo", "pizzicato", "clav", "banjo",
                                       "muted", "glocken", "celesta", "music_box")) else 0.5
    acoustic = 0.05 if any(k in name for k in ("synth", "saw", "square", "pad", "dx",
                                               "halo")) else \
        0.5 if any(k in name for k in ("ep_", "organ", "clavinet", "distortion",
                                       "overdrive", "clean_guitar", "muted")) else 0.9
    energy = 0.9 if any(k in name for k in ("distortion", "overdrive", "slap", "saw",
                                            "brass", "trumpet", "timpani")) else \
        0.25 if any(k in name for k in ("pad", "slow", "choir", "music_box", "harp",
                                        "celesta", "voice")) else 0.5
    return low, sustain, acoustic, energy


def _f_instrument_role(reg: Registry) -> None:
    """64 instruments x 12 ensemble roles."""
    for name in INSTRUMENT_NAMES:
        low, sustain, acoustic, energy = _instrument_traits(name)
        for role in ROLES:
            w = {
                "lead": 0.6 * (1 - low) + 0.2 * energy + 0.1,
                "comp": 0.5 * (1 - low) + 0.3 * (1 - sustain) + 0.1,
                "pad": 0.75 * sustain + 0.15 * (1 - low),
                "bass": 0.9 * low,
                "arp": 0.5 * (1 - sustain) + 0.3 * (1 - low),
                "counter": 0.5 * (1 - low) + 0.25 * sustain,
                "texture": 0.5 * sustain + 0.2 * (1 - energy),
                "drums": 0.05,
                "perc": 0.3 * (1 - sustain) if "timpani" not in name else 0.8,
                "fx": 0.3 * (1 - acoustic) + 0.15,
                "octave_double": 0.4 * (1 - low) + 0.2,
                "drone": 0.6 * sustain + 0.3 * low,
            }[role]
            reg.add(f"orchestration.role.{name}.{role}", "orchestration.instrument_role",
                    _clamp(w), (name, role))


def _f_genre_instrument(reg: Registry) -> None:
    """24 genres x 64 instruments: palette affinity."""
    signature = {
        "jazz": ["acoustic_grand", "jazz_guitar", "acoustic_bass", "vibraphone",
                 "tenor_sax", "trumpet", "trombone", "alto_sax"],
        "rock": ["overdrive_guitar", "distortion_guitar", "pick_bass", "rock_organ", "clean_guitar"],
        "metal": ["distortion_guitar", "pick_bass", "overdrive_guitar"],
        "folk": ["steel_guitar", "nylon_guitar", "accordion", "harmonica", "violin", "acoustic_bass"],
        "country": ["steel_guitar", "clean_guitar", "harmonica", "violin", "honky_tonk"],
        "blues": ["overdrive_guitar", "harmonica", "honky_tonk", "rock_organ", "finger_bass"],
        "pop": ["acoustic_grand", "clean_guitar", "finger_bass", "string_ensemble", "ep_dx"],
        "house": ["synth_bass_1", "saw_lead", "warm_pad", "ep_rhodes", "square_lead"],
        "techno": ["synth_bass_2", "saw_lead", "halo_pad", "square_lead"],
        "trance": ["saw_lead", "synth_bass_1", "halo_pad", "synth_strings", "square_lead"],
        "trap": ["synth_bass_2", "square_lead", "halo_pad", "ep_dx"],
        "hiphop": ["ep_rhodes", "synth_bass_1", "vibraphone", "string_ensemble"],
        "rnb": ["ep_rhodes", "ep_dx", "finger_bass", "synth_strings", "voice_oohs"],
        "soul": ["ep_rhodes", "drawbar_organ", "finger_bass", "brass_section", "clean_guitar"],
        "funk": ["clavinet", "slap_bass", "muted_guitar", "brass_section", "drawbar_organ"],
        "bossa_nova": ["nylon_guitar", "acoustic_grand", "acoustic_bass", "flute", "vibraphone"],
        "reggae": ["drawbar_organ", "muted_guitar", "finger_bass", "clavinet"],
        "ambient": ["warm_pad", "halo_pad", "slow_strings", "choir_aahs", "harp", "synth_voice"],
        "lofi": ["ep_rhodes", "vibraphone", "nylon_guitar", "finger_bass", "music_box"],
        "classical": ["string_ensemble", "violin", "cello", "flute", "oboe", "french_horn",
                      "harp", "timpani", "clarinet", "acoustic_grand"],
        "cinematic": ["string_ensemble", "slow_strings", "french_horn", "timpani",
                      "choir_aahs", "brass_section", "harp", "cello"],
        "indie_rock": ["clean_guitar", "ep_rhodes", "pick_bass", "glockenspiel"],
        "punk": ["overdrive_guitar", "distortion_guitar", "pick_bass"],
        "drum_and_bass": ["synth_bass_2", "warm_pad", "square_lead", "synth_strings"],
    }
    for genre, attrs in GENRES.items():
        sig = set(signature.get(genre, []))
        for name in INSTRUMENT_NAMES:
            _, _, acoustic, energy = _instrument_traits(name)
            w = 0.20 + 0.45 * (1 - abs(acoustic - attrs["acoustic"])) \
                + 0.15 * (1 - abs(energy - attrs["energy"]))
            if name in sig:
                w += 0.35
            reg.add(f"orchestration.palette.{genre}.{name}",
                    "orchestration.genre_instrument", _clamp(w), (genre, name))


def _f_genre_mode(reg: Registry) -> None:
    """24 genres x 9 modes."""
    for genre, attrs in GENRES.items():
        prefs = attrs["modes"]
        for mode in MODE_NAMES:
            if mode in prefs:
                w = 0.9 - 0.15 * prefs.index(mode)
            else:
                w = 0.25 - 0.1 * abs(MODE_BRIGHTNESS[mode] - (1 - attrs["dark"]))
            reg.add(f"tonality.genre_mode.{genre}.{mode}", "tonality.genre_mode",
                    _clamp(w), (genre, mode))


def _f_bass_pattern(reg: Registry) -> None:
    """24 genres x 32 steps: bass onset grid."""
    for genre, attrs in GENRES.items():
        for step in range(32):
            beat = step % 4 == 0
            bar_beat = (step // 4) % 4
            if attrs["four_floor"]:
                w = 0.35 if beat else (0.85 if step % 4 == 2 else 0.12)  # offbeat bass
            elif genre in ("reggae",):
                w = 0.8 if step % 8 in (0, 3, 6) else 0.1
            elif genre in ("funk", "drum_and_bass"):
                w = 0.9 if step % 16 == 0 else 0.15 + 0.6 * attrs["sync"] * (step % 2)
            else:
                w = 0.9 if (beat and bar_beat in (0, 2)) else (0.35 if beat else 0.08)
                w += 0.25 * attrs["sync"] * (0 if beat else 1) * (0.5 if step % 2 else 0.2)
            reg.add(f"groove.bass.{genre}.step{step:02d}", "groove.bass_pattern",
                    _clamp(w), (genre, step))


def _f_humanize(reg: Registry) -> None:
    """24 genres x 4 roles x 8 humanization aspects."""
    for genre, attrs in GENRES.items():
        machine = 1 - attrs["acoustic"]
        for role in HUMANIZE_ROLES:
            for aspect in HUMANIZE_ASPECTS:
                w = {
                    "timing_jitter": 0.45 * attrs["acoustic"] + 0.1,
                    "velocity_jitter": 0.4 * attrs["acoustic"] + 0.15,
                    "push": 0.3 * attrs["energy"],
                    "drag": 0.35 * attrs["swing"] + (0.2 if genre in ("lofi", "rnb", "hiphop") else 0),
                    "downbeat_accent": 0.5 + 0.2 * machine,
                    "offbeat_accent": 0.2 + 0.5 * attrs["sync"],
                    "ghost_notes": (0.6 if role == "drums" else 0.15) * (0.3 + 0.7 * attrs["sync"]),
                    "fill_frequency": (0.5 if role == "drums" else 0.1) * attrs["energy"],
                }[aspect]
                reg.add(f"performance.humanize.{genre}.{role}.{aspect}",
                        "performance.humanize", _clamp(w), (genre, role, aspect))


FAMILY_BUILDERS = [
    _f_key_profile, _f_mode_degree_quality, _f_transition_core, _f_transition_genre,
    _f_borrowed, _f_cadence, _f_voice_leading, _f_tension, _f_interval_bigram,
    _f_interval_trigram, _f_degree_tendency, _f_note_chord_consonance, _f_contour,
    _f_duration_bigram, _f_groove_onset, _f_groove_accent, _f_microtiming,
    _f_tempo_affinity, _f_emotion_feature, _f_key_emotion, _f_mode_emotion,
    _f_genre_emotion, _f_emotion_chord, _f_section_transition, _f_section_profile,
    _f_dynamics_curve, _f_instrument_role, _f_genre_instrument, _f_genre_mode,
    _f_bass_pattern, _f_humanize,
]

_REGISTRY: Registry | None = None


def build_registry() -> Registry:
    """Build (and cache) the full parameter registry."""
    global _REGISTRY
    if _REGISTRY is None:
        reg = Registry()
        for builder in FAMILY_BUILDERS:
            builder(reg)
        _REGISTRY = reg
    return _REGISTRY
