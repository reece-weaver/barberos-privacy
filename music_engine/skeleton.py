"""Song skeleton: the engine's output object.

A skeleton is everything a producer needs to take the idea into a DAW:
key, mode, BPM, form, the chord chart (with roman numerals), a melody,
a bass line and a drum sketch — exportable as JSON (the chart) and as a
multi-track Standard MIDI File (the seed session).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .midi import NoteEvent, write_midi
from .theory import NOTE_NAMES, Chord, roman_for


@dataclass
class SkeletonSection:
    name: str
    start_beat: float
    bars: int
    chords: list[Chord] = field(default_factory=list)
    romans: list[str] = field(default_factory=list)
    energy: float = 0.5


@dataclass
class Skeleton:
    key_tonic: int
    key_minor: bool
    mode: str
    bpm: float
    time_signature: tuple[int, int]
    sections: list[SkeletonSection]
    melody: list[NoteEvent]
    comp: list[NoteEvent]
    bass: list[NoteEvent]
    drums: list[NoteEvent]
    instruments: dict[str, str]          # role -> instrument name
    programs: dict[str, int]             # role -> GM program number
    spec_summary: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{NOTE_NAMES[self.key_tonic]} {'minor' if self.key_minor else 'major'}"

    def chord_chart(self) -> list[dict]:
        chart = []
        for section in self.sections:
            beat = section.start_beat
            for chord, roman in zip(section.chords, section.romans):
                chart.append({
                    "section": section.name, "beat": beat,
                    "bar": int(beat // self.time_signature[0]) + 1,
                    "chord": chord.name(), "roman": roman,
                    "duration_beats": chord.duration_beats,
                })
                beat += chord.duration_beats
        return chart

    def to_dict(self) -> dict:
        return {
            "key": self.key, "mode": self.mode, "bpm": round(self.bpm, 1),
            "time_signature": list(self.time_signature),
            "spec": self.spec_summary,
            "instruments": self.instruments,
            "form": [{"section": s.name, "start_beat": s.start_beat,
                      "bars": s.bars, "energy": round(s.energy, 2)}
                     for s in self.sections],
            "chord_chart": self.chord_chart(),
            "melody": [{"beat": round(n.start, 3), "pitch": n.pitch,
                        "note": NOTE_NAMES[n.pitch % 12] + str(n.pitch // 12 - 1),
                        "duration_beats": round(n.duration, 3), "velocity": n.velocity}
                       for n in self.melody],
            "bass": [{"beat": round(n.start, 3), "pitch": n.pitch,
                      "duration_beats": round(n.duration, 3)} for n in self.bass],
            "drums": [{"beat": round(n.start, 3), "pitch": n.pitch,
                       "velocity": n.velocity} for n in self.drums],
        }

    def write_json(self, path: str) -> None:
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    def write_midi(self, path: str) -> None:
        tracks = [self.melody, self.comp, self.bass, self.drums]
        names = [f"melody ({self.instruments.get('lead', 'lead')})",
                 f"chords ({self.instruments.get('comp', 'comp')})",
                 f"bass ({self.instruments.get('bass', 'bass')})",
                 "drums"]
        programs = [self.programs.get("lead", 0), self.programs.get("comp", 0),
                    self.programs.get("bass", 33), 0]
        write_midi(path, tracks, self.bpm, self.time_signature,
                   programs=programs, track_names=names)


def roman_label(chord: Chord, tonic: int, mode_scale: tuple[int, ...]) -> str:
    rel = (chord.root - tonic) % 12
    if rel in mode_scale and chord.degree is not None:
        return roman_for(chord.degree, chord.quality)
    chromatic = {1: "bII", 2: "II", 3: "bIII", 4: "III", 5: "IV", 6: "#IV",
                 7: "V", 8: "bVI", 9: "VI", 10: "bVII", 11: "VII"}.get(rel)
    if chromatic:
        label = chromatic.lower() if chord.quality.startswith("min") else chromatic
        suffix = {"dom7": "7", "maj7": "maj7", "min7": "7", "m7b5": "ø7",
                  "dim": "°", "dim7": "°7", "aug": "+"}.get(chord.quality, "")
        return label + suffix
    return chord.name()
