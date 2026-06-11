"""Generation protocol: turn a GenerationSpec into a full song skeleton.

Pipeline (every stage scores candidates against the modulated registry):

1. Form        — the spec's section plan, bars distributed per section.
2. Harmony     — beam search over chord candidates. Each transition is scored
                 by SIX parameter families at once (core function transitions,
                 genre transitions, modal fit, emotion-chord affect, tension
                 vs. the section's dynamics target, voice-leading smoothness),
                 each weight first reshaped through the spec's band target.
3. Melody      — weighted stochastic walk over chord spans combining interval
                 bigrams/trigrams, scale-degree tendency, chord consonance and
                 a contour template, with durations from the duration-bigram
                 family and density from the section profile.
4. Bass & drums— genre onset grids sampled per step, accents and humanization
                 from the groove/performance families.
5. Orchestration — instruments picked by role x genre palette affinity.
"""

from __future__ import annotations

import random

from .midi import NoteEvent
from .parameters.families import (
    CONTOUR_BASES, CONTOUR_VARIANTS, DRUM_ROLES, DURATIONS, GENRES,
    INSTRUMENTS, SECTION_ENERGY, gauss,
)
from .skeleton import Skeleton, SkeletonSection, roman_label
from .theory import (
    CHORD_QUALITIES, CORE_QUALITIES, Chord, MODES, NOTE_NAMES,
    diatonic_quality, roman_for,
)
from .weighting import GenerationSpec, Modulator

DRUM_NOTES = {"kick": 36, "snare": 38, "hat": 42, "perc": 39}
BEAM_WIDTH = 8


class Generator:
    def __init__(self, spec: GenerationSpec):
        self.spec = spec
        self.mod = Modulator(spec)
        self.rng = random.Random(spec.seed)
        self.scale = MODES[spec.mode]
        self.tonic = spec.tonic

    # ------------------------------------------------------------------
    # Harmony
    # ------------------------------------------------------------------

    def _chord_candidates(self) -> list[Chord]:
        """Diatonic stacks on every degree plus genre-weighted borrowed chords."""
        cands: list[Chord] = []
        for degree in range(7):
            root = (self.tonic + self.scale[degree]) % 12
            for sevenths in (False, True):
                quality = diatonic_quality(self.spec.mode, degree, sevenths)
                if quality in CORE_QUALITIES:
                    cands.append(Chord(root, quality, degree))
        seen = {(c.root, c.quality) for c in cands}
        for offset in range(12):
            for quality in CORE_QUALITIES:
                root = (self.tonic + offset) % 12
                if (root, quality) in seen:
                    continue
                # Admission by raw idiom weight; the band shaping happens in
                # scoring so a 'low band' run favours rare-but-real choices
                # instead of admitting noise.
                w = self.mod.genre_raw(
                    "harmony.borrowed.{genre}.root+%d.%s" % (offset, quality))
                if w > 0.30:
                    cands.append(Chord(root, quality, None))
        return cands

    def _transition_score(self, prev: Chord | None, cand: Chord,
                          tension_target: float, is_cadence: bool) -> float:
        m = self.mod
        rel = (cand.root - self.tonic) % 12

        # Modal fit (diatonic) or borrowed-chord availability (chromatic).
        # Fit is only half band-shaped: adventurous skeletons still need a
        # tonal centre to be adventurous against.
        if cand.degree is not None:
            raw_fit = m.raw(f"harmony.fit.{self.spec.mode}.deg{cand.degree + 1}.{cand.quality}", 0.2)
        else:
            raw_fit = m.genre_raw("harmony.borrowed.{genre}.root+%d.%s" % (rel, cand.quality))
        fit = 0.5 * raw_fit + 0.5 * m.shape(raw_fit)

        # Function-to-function transition, where both chords are diatonic.
        trans = 0.45
        if prev is not None:
            if prev.degree is not None and cand.degree is not None:
                core = m.weight(
                    f"harmony.transition.core.{roman_for(prev.degree, prev.quality)}->"
                    f"{roman_for(cand.degree, cand.quality)}", 0.15)
                s1 = "7" if "7" in prev.quality else ""
                s2 = "7" if "7" in cand.quality else ""
                genre = m.genre_weight(
                    "harmony.transition.{genre}.deg%d%s->deg%d%s"
                    % (prev.degree + 1, s1, cand.degree + 1, s2))
                trans = 0.6 * core + 0.4 * genre
            else:
                trans = 0.40  # chromatic moves judged by fit + voice leading instead
            vl = max(m.raw(f"voice.motion.{NOTE_NAMES[prev.root]}->{NOTE_NAMES[cand.root]}", 0.3),
                     0.85 if (cand.root - prev.root) % 12 in (5, 7) else 0.0)
        else:
            vl = 0.6
            if rel == 0:
                trans = 0.9  # open on the tonic more often than not

        affect = m.emotion_weight(
            "affect.chord.{emotion}.%s.root+%d" % (cand.quality, rel))
        tension = m.raw(f"harmony.tension.{cand.quality}.root+{rel}.inv0", 0.4)
        tension_match = gauss(tension, tension_target, 0.30)

        score = (0.30 * trans + 0.22 * fit + 0.18 * affect
                 + 0.18 * tension_match + 0.12 * vl)
        if is_cadence and prev is not None:
            # Reward arrivals on the tonic at section boundaries.
            if rel == 0:
                score += 0.25 * m.raw(
                    f"harmony.cadence.{self.spec.mode}.authentic_perfect", 0.5)
            if prev.degree == 4 and rel == 0:
                score += 0.15
        return max(score, 1e-4)

    def generate_progression(self, n_chords: int, section: str,
                             open_on_tonic: bool = False) -> list[Chord]:
        """Beam search for the best-scoring chord sequence for one section."""
        cands = self._chord_candidates()
        energy = SECTION_ENERGY.get(section, 0.5)
        beams: list[tuple[float, list[Chord]]] = [(0.0, [])]
        for i in range(n_chords):
            if i == 0 and open_on_tonic:
                # The song states its key before it argues with it.
                tonic_cands = [c for c in cands if c.degree == 0]
                first = max(tonic_cands, key=lambda c: self._transition_score(
                    None, c, 0.3, False))
                beams = [(0.0, [first])]
                continue
            t = i / max(n_chords - 1, 1)
            tension_target = 0.25 + 0.5 * energy * (0.5 + 0.5 * gauss(t, 0.6, 0.3))
            is_cadence = i == n_chords - 1
            nxt: list[tuple[float, list[Chord]]] = []
            for log_score, seq in beams:
                prev = seq[-1] if seq else None
                scored = []
                for cand in cands:
                    if prev and cand.root == prev.root and cand.quality == prev.quality:
                        continue
                    s = self._transition_score(prev, cand, tension_target, is_cadence)
                    # Seeded jitter so each seed explores a different region of
                    # the near-optimal progression space.
                    s *= 1 + self.rng.uniform(-0.10, 0.10) * (0.5 + self.spec.creativity)
                    scored.append((s, cand))
                scored.sort(key=lambda sc: -sc[0])
                # Stochastic beam: keep the head, sample the tail for variety.
                keep = scored[:3] + self.rng.sample(scored[3:12], min(3, max(0, len(scored) - 3)))
                for s, cand in keep:
                    nxt.append((log_score + _ln(s), seq + [cand]))
            nxt.sort(key=lambda b: -b[0])
            beams = nxt[:BEAM_WIDTH]
        top = beams[:3]
        return self.rng.choices(top, [3, 2, 1][: len(top)])[0][1]

    # ------------------------------------------------------------------
    # Melody
    # ------------------------------------------------------------------

    def _pick_contour(self) -> tuple[str, str]:
        arousal = self.spec.energy
        bases = list(CONTOUR_BASES)
        weights = [0.30 if b == "arch" else 0.12 for b in bases]
        variant = CONTOUR_VARIANTS[min(3, int(arousal * 4))]
        return self.rng.choices(bases, weights)[0], variant

    def _melody_for_section(self, section: SkeletonSection) -> list[NoteEvent]:
        m, spec, rng = self.mod, self.spec, self.rng
        notes: list[NoteEvent] = []
        contour_base, contour_var = self._pick_contour()
        density = m.raw(f"form.profile.{section.name}.density", 0.5)
        lo, hi = 60, 79  # melody ambitus C4..G5
        pitch = 60 + ((self.tonic + 12 - 60) % 12)  # start near the tonic
        prev_interval = 0
        prev_dur = 1.0
        beat = section.start_beat
        section_len = section.bars * 4.0
        chord_at = _chord_lookup(section)

        while beat < section.start_beat + section_len - 0.25:
            # --- duration ---
            dur_weights = []
            for d in DURATIONS:
                w = m.raw(f"rhythm.duration.{prev_dur}->{d}", 0.1)
                w *= gauss(d, 2.2 - 1.7 * density, 1.0)  # denser sections, shorter notes
                dur_weights.append(max(w, 1e-4))
            dur = rng.choices(DURATIONS, dur_weights)[0]
            dur = min(dur, section.start_beat + section_len - beat)
            if dur < 0.2:
                break

            chord = chord_at(beat)
            t = (beat - section.start_beat) / section_len
            pos16 = min(15, int(t * 16))
            target_h = m.raw(f"melody.contour.{contour_base}_{contour_var}.pos{pos16:02d}", 0.5)
            target_pitch = lo + target_h * (hi - lo)

            # --- pitch: score every candidate in range by four families ---
            cand_weights = []
            cand_pitches = list(range(max(lo, pitch - 9), min(hi, pitch + 9) + 1))
            for cp in cand_pitches:
                interval = cp - pitch
                pc = cp % 12
                rel_key = (pc - self.tonic) % 12
                w_big = m.raw(f"melody.bigram.{prev_interval:+d}->{interval:+d}", 0.05)
                w_tend = m.raw(
                    f"melody.tendency.{spec.mode}.{(pitch - self.tonic) % 12}->{rel_key}", 0.1)
                if chord is not None and chord.degree is not None:
                    # The consonance family is indexed by key-relative pitch class
                    # over a diatonic chord function.
                    w_cons = m.raw(
                        f"melody.consonance.pc{NOTE_NAMES[rel_key]}.over."
                        f"{roman_for(chord.degree, chord.quality)}", 0.3)
                elif chord is not None:
                    rel_chord = (pc - chord.root) % 12
                    in_chord = rel_chord in {iv % 12 for iv in CHORD_QUALITIES[chord.quality]}
                    w_cons = 0.95 if in_chord else (0.55 if rel_key in self.scale else 0.2)
                else:
                    w_cons = 0.4
                w_contour = gauss(cp, target_pitch, 5.0)
                w = (0.30 * m.shape(w_big) + 0.22 * m.shape(w_tend)
                     + 0.30 * m.shape(w_cons) + 0.18 * w_contour)
                cand_weights.append(max(w, 1e-4) ** 2.2)  # sharpen the distribution
            new_pitch = rng.choices(cand_pitches, cand_weights)[0]

            # --- rests keep the line breathing ---
            if rng.random() < 0.14 + 0.12 * (1 - density):
                beat += dur
                prev_dur = dur
                continue

            vel = int(72 + 30 * m.raw(
                f"form.dynamics.{section.name}.step{min(31, int(t * 32)):02d}", 0.5)
                + rng.uniform(-1, 1) * 8 * m.genre_weight(
                    "performance.humanize.{genre}.lead.velocity_jitter"))
            notes.append(NoteEvent(beat, dur * 0.92, new_pitch,
                                   max(40, min(120, vel)), channel=0))
            prev_interval = new_pitch - pitch
            pitch = new_pitch
            prev_dur = dur
            beat += dur
        return notes

    # ------------------------------------------------------------------
    # Accompaniment
    # ------------------------------------------------------------------

    def _comp_for_section(self, section: SkeletonSection) -> list[NoteEvent]:
        notes: list[NoteEvent] = []
        beat = section.start_beat
        energy = section.energy
        for chord in section.chords:
            voicing = chord.voicing(octave=3 if energy > 0.6 else 4)
            if len(voicing) > 4:
                voicing = voicing[:4]
            # Higher-energy sections re-strike on beat 3.
            strikes = [0.0] if energy < 0.55 or chord.duration_beats < 3 else [0.0, 2.0]
            for s in strikes:
                for p in voicing:
                    notes.append(NoteEvent(beat + s, chord.duration_beats - s - 0.05,
                                           p, int(58 + 25 * energy), channel=1))
            beat += chord.duration_beats
        return notes

    def _bass_for_section(self, section: SkeletonSection) -> list[NoteEvent]:
        m, rng = self.mod, self.rng
        notes: list[NoteEvent] = []
        chord_at = _chord_lookup(section)
        total_steps = section.bars * 16
        step = 0
        while step < total_steps:
            grid_step = step % 32
            w = m.genre_raw("groove.bass.{genre}.step%02d" % grid_step)
            beat = section.start_beat + step / 4
            chord = chord_at(beat)
            if chord is not None and rng.random() < w * (0.55 + 0.45 * section.energy):
                root = 36 + ((chord.root - 36) % 12)
                pitch = root
                if rng.random() < 0.18:                # approach with the fifth
                    pitch = root + 7
                elif rng.random() < 0.10:
                    pitch = root + 12
                dur = 0.5 if w > 0.6 else 1.0
                vel = int(70 + 35 * m.genre_raw("groove.accent.{genre}.step%02d" % grid_step))
                notes.append(NoteEvent(beat, dur * 0.95, pitch, min(120, vel), channel=2))
                step += max(1, int(dur * 4))
            else:
                step += 1
        return notes

    def _drums_for_section(self, section: SkeletonSection) -> list[NoteEvent]:
        m, rng = self.mod, self.rng
        notes: list[NoteEvent] = []
        total_steps = section.bars * 16
        ghost = m.genre_raw("performance.humanize.{genre}.drums.ghost_notes")
        swing = GENRES[self.spec.genre]["swing"]
        for step in range(total_steps):
            grid_step = step % 32
            beat = section.start_beat + step / 4
            if step % 2 == 1:                          # swing the off-16ths
                beat += swing * 0.08
            for role in DRUM_ROLES:
                w = m.genre_raw("groove.onset.{genre}.%s.step%02d" % (role, grid_step))
                w *= 0.45 + 0.55 * section.energy
                if section.name in ("intro", "breakdown", "outro") and role != "hat":
                    w *= 0.5
                if rng.random() < w:
                    accent = m.genre_raw("groove.accent.{genre}.step%02d" % grid_step)
                    vel = int(55 + 50 * accent + rng.uniform(-6, 6))
                    notes.append(NoteEvent(beat, 0.24, DRUM_NOTES[role],
                                           max(25, min(127, vel)), channel=9))
                elif role == "snare" and rng.random() < ghost * 0.12:
                    notes.append(NoteEvent(beat, 0.2, DRUM_NOTES["snare"],
                                           rng.randint(22, 38), channel=9))
        return notes

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def _pick_instruments(self) -> tuple[dict[str, str], dict[str, int]]:
        roles = {"lead": None, "comp": None, "bass": None}
        names, programs = {}, {}
        used: set[str] = set()
        for role in roles:
            best, best_w = "acoustic_grand", -1.0
            for inst in INSTRUMENTS:
                if inst in used:
                    continue
                w = (0.55 * self.mod.genre_raw(
                        "orchestration.palette.{genre}.%s" % inst)
                     + 0.45 * self.mod.raw(f"orchestration.role.{inst}.{role}", 0.1))
                if w > best_w:
                    best, best_w = inst, w
            used.add(best)
            names[role] = best
            programs[role] = INSTRUMENTS[best]
        return names, programs

    # ------------------------------------------------------------------

    def generate(self) -> Skeleton:
        spec = self.spec
        # Distribute bars across the planned sections (multiples of 4 first).
        n = len(spec.sections)
        base = max(4, (spec.bars // n) // 4 * 4)
        bars_per = [base] * n
        deficit = spec.bars - sum(bars_per)
        i = 0
        while deficit >= 4:
            bars_per[i % n] += 4
            deficit -= 4
            i += 1

        sections: list[SkeletonSection] = []
        beat = 0.0
        for name, bars in zip(spec.sections, bars_per):
            energy = 0.6 * SECTION_ENERGY.get(name, 0.5) + 0.4 * spec.energy
            harmonic_rhythm = self.mod.raw(f"form.profile.{name}.harmonic_rhythm", 0.5)
            chords_per_bar = 2 if harmonic_rhythm > 0.52 else 1
            n_chords = max(2, bars * chords_per_bar)
            progression = self.generate_progression(n_chords, name,
                                                    open_on_tonic=not sections)
            dur = bars * 4.0 / n_chords
            chords = [Chord(c.root, c.quality, c.degree, dur) for c in progression]
            romans = [roman_label(c, self.tonic, self.scale) for c in chords]
            sections.append(SkeletonSection(name, beat, bars, chords, romans, energy))
            beat += bars * 4.0

        melody, comp, bass, drums = [], [], [], []
        for section in sections:
            melody += self._melody_for_section(section)
            comp += self._comp_for_section(section)
            bass += self._bass_for_section(section)
            drums += self._drums_for_section(section)

        names, programs = self._pick_instruments()
        return Skeleton(
            key_tonic=spec.tonic, key_minor=spec.minor, mode=spec.mode,
            bpm=spec.bpm, time_signature=(4, 4), sections=sections,
            melody=melody, comp=comp, bass=bass, drums=drums,
            instruments=names, programs=programs,
            spec_summary=spec.describe(),
        )


def _chord_lookup(section: SkeletonSection):
    spans = []
    beat = section.start_beat
    for chord in section.chords:
        spans.append((beat, beat + chord.duration_beats, chord))
        beat += chord.duration_beats

    def lookup(b: float) -> Chord | None:
        for start, end, chord in spans:
            if start <= b < end:
                return chord
        return spans[-1][2] if spans else None

    return lookup


def _ln(x: float) -> float:
    import math
    return math.log(max(x, 1e-9))


def generate_skeleton(spec: GenerationSpec) -> Skeleton:
    return Generator(spec).generate()
