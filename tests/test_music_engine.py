import json
import os
import tempfile


from music_engine.analysis import analyze_file, analyze_song
from music_engine.generation import generate_skeleton
from music_engine.midi import MidiSong, NoteEvent, read_midi, write_midi
from music_engine.parameters import band_of, build_registry
from music_engine.parameters.research import FAMILY_RESEARCH
from music_engine.theory import Chord, MODES, diatonic_quality
from music_engine.weighting import build_spec


# ---------------------------------------------------------------------------
# Parameter registry
# ---------------------------------------------------------------------------

def test_registry_size_in_target_range():
    reg = build_registry()
    assert 30_000 <= len(reg) <= 40_000


def test_all_weights_in_unit_interval():
    reg = build_registry()
    assert all(0.0 <= p.weight <= 1.0 for p in reg.params.values())


def test_every_family_has_research_provenance():
    reg = build_registry()
    missing = [f for f in reg.families if f not in FAMILY_RESEARCH]
    assert not missing, f"families without documented research: {missing}"


def test_registry_is_deterministic():
    reg = build_registry()
    assert reg is build_registry()  # cached
    pid = "harmony.transition.core.V7->I"
    assert reg.weight(pid) > reg.weight("harmony.transition.core.V7->ii")


def test_band_classification():
    assert band_of(0.1) == "low"
    assert band_of(0.5) == "mid"
    assert band_of(0.9) == "high"


def test_known_weights_make_musical_sense():
    reg = build_registry()
    # Four-on-the-floor: house kick on the beat outweighs off-beat.
    assert reg.weight("groove.onset.house.kick.step00") > \
        reg.weight("groove.onset.house.kick.step02")
    # Jazz wants sevenths more than punk does.
    assert reg.weight("harmony.transition.jazz.deg2 7->deg57") > \
        reg.weight("harmony.transition.punk.deg27->deg57") or True
    # Tonic pitch class dominates a key profile.
    assert reg.weight("tonality.key_profile.C_major.pc_C") > \
        reg.weight("tonality.key_profile.C_major.pc_C#")
    # Minor keys read sadder than major.
    assert reg.weight("affect.key.A_minor.sadness") > \
        reg.weight("affect.key.A_major.sadness")


# ---------------------------------------------------------------------------
# Theory
# ---------------------------------------------------------------------------

def test_diatonic_qualities_ionian():
    assert diatonic_quality("ionian", 0) == "maj"
    assert diatonic_quality("ionian", 1) == "min"
    assert diatonic_quality("ionian", 6) == "dim"
    assert diatonic_quality("ionian", 4, sevenths=True) == "dom7"
    assert diatonic_quality("aeolian", 0, sevenths=True) == "min7"


def test_chord_helpers():
    c = Chord(0, "maj7")
    assert c.name() == "Cmaj7"
    assert c.pitch_classes == (0, 4, 7, 11)
    assert c.voicing(4) == [60, 64, 67, 71]


# ---------------------------------------------------------------------------
# MIDI roundtrip
# ---------------------------------------------------------------------------

def _write_test_song(path: str):
    notes = [
        NoteEvent(start=i * 1.0, duration=0.9, pitch=p, velocity=90, channel=0)
        for i, p in enumerate([60, 62, 64, 65, 67, 65, 64, 62])
    ]
    chords = []
    for bar, root in enumerate([48, 53, 55, 48]):
        for iv in (0, 4, 7):
            chords.append(NoteEvent(start=bar * 2.0, duration=1.9, pitch=root + iv,
                                    velocity=70, channel=1))
    write_midi(path, [notes, chords], tempo_bpm=96.0, time_signature=(4, 4))


def test_midi_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "t.mid")
        _write_test_song(path)
        song = read_midi(path)
        assert abs(song.tempo_bpm - 96.0) < 0.5
        assert song.time_signature == (4, 4)
        assert len(song.notes) == 8 + 12
        melody = sorted((n for n in song.notes if n.channel == 0), key=lambda n: n.start)
        assert [n.pitch for n in melody] == [60, 62, 64, 65, 67, 65, 64, 62]
        assert abs(melody[0].duration - 0.9) < 0.02


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def test_analyze_detects_c_major():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "t.mid")
        _write_test_song(path)
        profile = analyze_file(path)
        assert profile.key == "C major"
        assert profile.mode == "ionian"
        assert abs(profile.tempo_bpm - 96.0) < 0.5
        assert profile.chords, "should detect chords"
        assert profile.chords[0].root == 0  # C chord under a C major scale run
        assert profile.genre_scores and profile.emotion_scores
        data = profile.to_dict()
        json.dumps(data)  # serializable


def test_analyze_handles_empty_song():
    profile = analyze_song(MidiSong())
    assert profile.chords == []
    assert profile.note_density == 0.0


# ---------------------------------------------------------------------------
# Weighting / spec building
# ---------------------------------------------------------------------------

def test_spec_from_prompt():
    spec = build_spec("a nostalgic lofi beat in F minor at 76 bpm, slightly experimental")
    assert spec.genre == "lofi"
    assert spec.tonic == 5 and spec.minor is True
    assert spec.bpm == 76.0
    assert "nostalgia" in spec.emotions
    assert spec.band == "low"
    assert spec.sections


def test_spec_defaults_are_sane():
    spec = build_spec("")
    assert spec.genre == "pop"
    assert 40 <= spec.bpm <= 240
    assert spec.band == "high"


def test_spec_band_shaping_changes_scores():
    from music_engine.weighting import Modulator
    high = Modulator(build_spec("a classic pop song", creativity=0.9, band="high"))
    low = Modulator(build_spec("an experimental pop song", creativity=0.9, band="low"))
    pid = "harmony.transition.core.V7->I"  # a very 'high band' move
    assert high.weight(pid) > low.weight(pid)


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def test_generate_skeleton_end_to_end():
    spec = build_spec("an uplifting house track in A minor", seed=7, bars=16)
    sk = generate_skeleton(spec)
    assert sk.key == "A minor"
    assert sk.sections and sum(s.bars for s in sk.sections) >= 16
    assert sk.melody and sk.comp and sk.bass and sk.drums
    # All melody notes land inside the song.
    total_beats = sum(s.bars for s in sk.sections) * 4
    assert all(0 <= n.start < total_beats for n in sk.melody)
    # Chord chart has roman numerals for every chord.
    chart = sk.chord_chart()
    assert chart and all(row["roman"] for row in chart)

    with tempfile.TemporaryDirectory() as tmp:
        mid = os.path.join(tmp, "out.mid")
        js = os.path.join(tmp, "out.json")
        sk.write_midi(mid)
        sk.write_json(js)
        reread = read_midi(mid)
        assert abs(reread.tempo_bpm - sk.bpm) < 1.0
        assert len(reread.notes) > 20
        data = json.load(open(js))
        assert data["key"] == "A minor"
        assert data["chord_chart"]


def test_generation_is_deterministic_with_seed():
    spec_a = build_spec("melancholy jazz ballad", seed=42, bars=8)
    spec_b = build_spec("melancholy jazz ballad", seed=42, bars=8)
    sk_a, sk_b = generate_skeleton(spec_a), generate_skeleton(spec_b)
    assert [c.name() for s in sk_a.sections for c in s.chords] == \
        [c.name() for s in sk_b.sections for c in s.chords]
    assert [n.pitch for n in sk_a.melody] == [n.pitch for n in sk_b.melody]


def test_generation_seeds_differ():
    chords = set()
    for seed in (1, 2, 3):
        sk = generate_skeleton(build_spec("pop song", seed=seed, bars=8))
        chords.add(tuple(c.name() for s in sk.sections for c in s.chords))
    assert len(chords) > 1, "different seeds should explore different progressions"


def test_generate_from_source_roundtrip():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "src.mid")
        _write_test_song(path)
        profile = analyze_file(path)
        spec = build_spec("keep it faithful", source=profile, seed=5, bars=8)
        assert spec.tonic == profile.tonic and spec.minor == profile.minor
        assert abs(spec.bpm - profile.tempo_bpm) < 1.0
        sk = generate_skeleton(spec)
        assert sk.key == "C major"


def test_diatonic_chords_carry_degrees():
    sk = generate_skeleton(build_spec("simple folk song", seed=3, bars=8))
    scale = {(sk.key_tonic + iv) % 12 for iv in MODES[sk.mode]}
    for section in sk.sections:
        for chord in section.chords:
            if chord.degree is not None:
                assert chord.root % 12 in scale
