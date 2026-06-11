"""Source analysis: extract a structured profile from any MIDI file.

The profile captures everything the weighting layer can react to: key, mode,
tempo, chords, melody statistics, groove, energy, harmonic rhythm, plus an
inferred genre and emotion ranking and a band census describing where the
source material sits in the registry's low/mid/high weight bands.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from .midi import MidiSong, read_midi
from .parameters import band_of, build_registry
from .parameters.families import EMOTION_NAMES, GENRE_NAMES, GENRES, _emotion_axis_target
from .theory import (
    ALL_KEYS, CHORD_QUALITIES, CORE_QUALITIES, KRUMHANSL_MAJOR, KRUMHANSL_MINOR,
    MODES, NOTE_NAMES, QUALITY_TENSION, correlate, key_name,
)


@dataclass
class DetectedChord:
    start_beat: float
    duration_beats: float
    root: int
    quality: str
    score: float

    def name(self) -> str:
        pretty = {"maj": "", "min": "m", "dom7": "7", "maj7": "maj7", "min7": "m7",
                  "dim": "dim", "aug": "aug", "m7b5": "m7b5"}
        return NOTE_NAMES[self.root] + pretty.get(self.quality, self.quality)


@dataclass
class SourceProfile:
    path: str
    tempo_bpm: float
    time_signature: tuple[int, int]
    tonic: int
    minor: bool
    key_confidence: float
    mode: str
    chords: list[DetectedChord]
    melody_pitches: list[int]
    melody_intervals: list[int]
    pitch_class_histogram: list[float]
    note_density: float          # notes per beat
    syncopation: float           # 0..1
    swing: float                 # 0..1
    seventh_ratio: float         # fraction of detected chords with sevenths
    chromaticism: float          # fraction of notes outside the key scale
    mean_velocity: float
    register_centre: float       # mean MIDI pitch / 127
    harmonic_rhythm: float       # chord changes per bar
    dissonance: float            # mean tension of detected chords
    genre_scores: dict[str, float] = field(default_factory=dict)
    emotion_scores: dict[str, float] = field(default_factory=dict)
    band_census: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def key(self) -> str:
        return key_name(self.tonic, self.minor)

    def top_genres(self, n: int = 3) -> list[tuple[str, float]]:
        return sorted(self.genre_scores.items(), key=lambda kv: -kv[1])[:n]

    def top_emotions(self, n: int = 3) -> list[tuple[str, float]]:
        return sorted(self.emotion_scores.items(), key=lambda kv: -kv[1])[:n]

    def to_dict(self) -> dict:
        return {
            "path": self.path, "bpm": round(self.tempo_bpm, 2),
            "time_signature": list(self.time_signature),
            "key": self.key, "key_confidence": round(self.key_confidence, 3),
            "mode": self.mode,
            "chords": [{"beat": c.start_beat, "name": c.name(),
                        "root": NOTE_NAMES[c.root], "quality": c.quality,
                        "confidence": round(c.score, 3)} for c in self.chords],
            "features": {
                "note_density": round(self.note_density, 3),
                "syncopation": round(self.syncopation, 3),
                "swing": round(self.swing, 3),
                "seventh_ratio": round(self.seventh_ratio, 3),
                "chromaticism": round(self.chromaticism, 3),
                "mean_velocity": round(self.mean_velocity, 1),
                "register_centre": round(self.register_centre, 3),
                "harmonic_rhythm": round(self.harmonic_rhythm, 3),
                "dissonance": round(self.dissonance, 3),
            },
            "genre_ranking": [{"genre": g, "score": round(s, 3)} for g, s in self.top_genres(5)],
            "emotion_ranking": [{"emotion": e, "score": round(s, 3)} for e, s in self.top_emotions(5)],
            "band_census": self.band_census,
        }


# ---------------------------------------------------------------------------

def _detect_key(histogram: list[float]) -> tuple[int, bool, float]:
    best = (0, False, -2.0)
    for tonic, minor in ALL_KEYS:
        profile = KRUMHANSL_MINOR if minor else KRUMHANSL_MAJOR
        rotated = [profile[(pc - tonic) % 12] for pc in range(12)]
        r = correlate(tuple(rotated), histogram)
        if r > best[2]:
            best = (tonic, minor, r)
    return best


def _infer_mode(tonic: int, minor: bool, histogram: list[float]) -> str:
    """Refine major/minor into a church mode using the full histogram."""
    candidates = (["aeolian", "dorian", "phrygian", "harmonic_minor", "melodic_minor"]
                  if minor else ["ionian", "mixolydian", "lydian"])
    best, best_score = candidates[0], -1.0
    total = sum(histogram) or 1.0
    for mode in candidates:
        scale = {(tonic + iv) % 12 for iv in MODES[mode]}
        score = sum(histogram[pc] for pc in scale) / total
        if score > best_score:
            best, best_score = mode, score
    return best


def _detect_chords(song: MidiSong, window: float = 2.0) -> list[DetectedChord]:
    """Template-match chords over fixed beat windows, merging repeats."""
    length = song.length_beats
    if length == 0:
        return []
    raw: list[DetectedChord] = []
    qualities = CORE_QUALITIES
    t = 0.0
    while t < length:
        weights = [0.0] * 12
        bass_pitch = 128
        for n in song.notes:
            overlap = min(n.start + n.duration, t + window) - max(n.start, t)
            if overlap > 0 and n.channel != 9:
                weights[n.pitch % 12] += overlap * (0.5 + n.velocity / 254)
                if n.start < t + window and n.pitch < bass_pitch:
                    bass_pitch = n.pitch
        if sum(weights) > 0:
            best = None
            for root in range(12):
                for quality in qualities:
                    pcs = {(root + iv) % 12 for iv in CHORD_QUALITIES[quality]}
                    inside = sum(weights[pc] for pc in pcs)
                    outside = sum(weights) - inside
                    score = inside / (sum(weights)) - 0.25 * outside / (sum(weights))
                    score /= 1 + 0.08 * (len(pcs) - 3)   # don't over-reward big templates
                    if bass_pitch < 128 and bass_pitch % 12 == root:
                        score += 0.08
                    if best is None or score > best[0]:
                        best = (score, root, quality)
            raw.append(DetectedChord(t, window, best[1], best[2], best[0]))
        t += window
    merged: list[DetectedChord] = []
    for ch in raw:
        if merged and merged[-1].root == ch.root and merged[-1].quality == ch.quality:
            merged[-1].duration_beats += ch.duration_beats
        else:
            merged.append(ch)
    return merged


def _extract_melody(song: MidiSong) -> list[int]:
    """Skyline algorithm: the highest sounding pitch at each onset."""
    onsets: dict[float, int] = {}
    for n in song.notes:
        if n.channel == 9 or n.pitch < 55:
            continue
        key = round(n.start * 4) / 4
        if key not in onsets or n.pitch > onsets[key]:
            onsets[key] = n.pitch
    return [onsets[k] for k in sorted(onsets)]


def _syncopation(song: MidiSong) -> float:
    """Fraction of onset mass off the metric grid, weighted by metric depth."""
    on, off = 0.0, 0.0
    for n in song.notes:
        pos = (n.start * 4) % 4   # position within the beat, in 16ths
        frac = pos - round(pos)
        if abs(frac) > 0.1:
            off += 1              # off-grid entirely
        elif round(pos) % 4 == 0:
            on += 1.0
        elif round(pos) % 2 == 0:
            on += 0.4
            off += 0.6
        else:
            off += 1.0
    total = on + off
    return off / total if total else 0.0


def _swing(song: MidiSong) -> float:
    """Estimate swing from where offbeat-eighth onsets actually land."""
    deviations = []
    for n in song.notes:
        pos = n.start % 1.0
        if 0.4 < pos < 0.85:
            deviations.append((pos - 0.5) / 0.1667)  # 0 = straight, 1 = triplet swing
    if not deviations:
        return 0.0
    return min(1.0, max(0.0, sum(deviations) / len(deviations)))


def analyze_song(song: MidiSong, path: str = "<memory>") -> SourceProfile:
    histogram = [0.0] * 12
    velocities = []
    pitches = []
    in_scale_count, total_count = 0, 0
    for n in song.notes:
        if n.channel == 9:
            continue
        histogram[n.pitch % 12] += n.duration * (0.5 + n.velocity / 254)
        velocities.append(n.velocity)
        pitches.append(n.pitch)

    tonic, minor, confidence = _detect_key(histogram)
    mode = _infer_mode(tonic, minor, histogram)
    scale = {(tonic + iv) % 12 for iv in MODES[mode]}
    for n in song.notes:
        if n.channel == 9:
            continue
        total_count += 1
        if n.pitch % 12 in scale:
            in_scale_count += 1

    chords = _detect_chords(song)
    melody = _extract_melody(song)
    intervals = [b - a for a, b in zip(melody, melody[1:])]
    length = max(song.length_beats, 1.0)
    bars = max(length / song.time_signature[0], 1.0)
    sevenths = sum(1 for c in chords if "7" in c.quality or c.quality in ("m7b5",))
    dissonance = (sum(QUALITY_TENSION[c.quality] for c in chords) / len(chords)) if chords else 0.0

    profile = SourceProfile(
        path=path,
        tempo_bpm=song.tempo_bpm,
        time_signature=song.time_signature,
        tonic=tonic, minor=minor, key_confidence=confidence, mode=mode,
        chords=chords,
        melody_pitches=melody,
        melody_intervals=intervals,
        pitch_class_histogram=histogram,
        note_density=total_count / length,
        syncopation=_syncopation(song),
        swing=_swing(song),
        seventh_ratio=sevenths / len(chords) if chords else 0.0,
        chromaticism=1 - (in_scale_count / total_count) if total_count else 0.0,
        mean_velocity=sum(velocities) / len(velocities) if velocities else 80.0,
        register_centre=(sum(pitches) / len(pitches) / 127) if pitches else 0.5,
        harmonic_rhythm=len(chords) / bars,
        dissonance=dissonance,
    )
    profile.genre_scores = _score_genres(profile)
    profile.emotion_scores = _score_emotions(profile)
    profile.band_census = _band_census(profile)
    return profile


def analyze_file(path: str) -> SourceProfile:
    return analyze_song(read_midi(path), path)


def _score_genres(p: SourceProfile) -> dict[str, float]:
    reg = build_registry()
    scores = {}
    for genre in GENRE_NAMES:
        attrs = GENRES[genre]
        bucket = max(40, min(235, int(p.tempo_bpm // 5 * 5)))
        w_tempo = reg.weight(f"tempo.affinity.{genre}.bpm{bucket:03d}", 0.05)
        w = (0.35 * w_tempo
             + 0.20 * (1 - abs(attrs["sync"] - p.syncopation))
             + 0.15 * (1 - abs(attrs["swing"] - p.swing))
             + 0.15 * (1 - abs(attrs["seventh"] - p.seventh_ratio))
             + 0.15 * (1 - abs(attrs["chroma"] - p.chromaticism)))
        w_mode = reg.weight(f"tonality.genre_mode.{genre}.{p.mode}", 0.2)
        scores[genre] = round(0.85 * w + 0.15 * w_mode, 4)
    return scores


def _score_emotions(p: SourceProfile) -> dict[str, float]:
    observed = {
        "tempo": min(1.0, max(0.0, (p.tempo_bpm - 50) / 140)),
        "mode_brightness": 0.25 if p.minor else 0.75,
        "dissonance": min(1.0, p.dissonance / 0.7),
        "syncopation": p.syncopation,
        "register": p.register_centre * 1.6 - 0.2,
        "dynamics": p.mean_velocity / 127,
        "density": min(1.0, p.note_density / 6),
        "chromaticism": min(1.0, p.chromaticism * 3),
        "harmonic_rhythm": min(1.0, p.harmonic_rhythm / 4),
        "swing": p.swing,
    }
    scores = {}
    for emotion in EMOTION_NAMES:
        err, n = 0.0, 0
        for axis, value in observed.items():
            target = _emotion_axis_target(emotion, axis)
            err += abs(target - min(1.0, max(0.0, value)))
            n += 1
        scores[emotion] = round(1 - err / n, 4)
    return scores


def _band_census(p: SourceProfile) -> dict[str, dict[str, float]]:
    """Where does the source live in the registry's low/mid/high weight bands?

    For each measurable family, classify the source's own events by the band
    of the matching registry parameter. A conventional song lands mostly in
    'high' (it does what the corpus does); adventurous material skews 'low'.
    """
    reg = build_registry()
    census: dict[str, dict[str, float]] = {}

    def tally(family: str, pids: list[str]) -> None:
        counts = Counter(band_of(reg.weight(pid, 0.0)) for pid in pids if pid in reg.params)
        total = sum(counts.values())
        if total:
            census[family] = {b: round(counts.get(b, 0) / total, 3) for b in ("low", "mid", "high")}

    scale = MODES["ionian"]
    degree_of = {pc: i for i, pc in enumerate(scale)}
    funcs = []
    for c in p.chords:
        rel = (c.root - p.tonic) % 12
        if rel in degree_of:
            funcs.append((degree_of[rel], c.quality))
    tally("harmony.transition.core", [
        f"harmony.transition.core.{_fn(d1, q1)}->{_fn(d2, q2)}"
        for (d1, q1), (d2, q2) in zip(funcs, funcs[1:])
    ])
    tally("melody.interval_bigram", [
        f"melody.bigram.{max(-12, min(12, a)):+d}->{max(-12, min(12, b)):+d}"
        for a, b in zip(p.melody_intervals, p.melody_intervals[1:])
    ])
    tally("melody.degree_tendency", [
        f"melody.tendency.{p.mode}.{(a - p.tonic) % 12}->{(b - p.tonic) % 12}"
        for a, b in zip(p.melody_pitches, p.melody_pitches[1:])
    ])
    return census


def _fn(degree: int, quality: str) -> str:
    from .theory import roman_for
    return roman_for(degree, quality)
