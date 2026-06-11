# Music Skeleton Engine

An analysis + generation engine driven by a **33,350-parameter weighted music
model**. Feed it any MIDI file and/or a text prompt; it returns a complete
**song skeleton** — key, mode, BPM, form, a chord chart with roman numerals,
a melody, a bass line and a drum sketch — as JSON plus a multi-track Standard
MIDI File you can drop straight into your favourite DAW and build from the seed.

Zero dependencies: pure Python, including its own SMF reader/writer.

```
$ python -m music_engine.cli params --count
33350
```

## The parameter model

Every concrete musical decision the engine can make is a named, weighted
parameter in a structured family — chord-function transition matrices (core
and per-genre), borrowed-chord appetites, cadence strengths per mode, melodic
interval bigrams/trigrams, scale-degree tendency tables, contour templates,
groove onset grids per genre and drum role, tempo affinity curves,
emotion-to-cue mappings, section grammar, instrument palettes, humanization
amounts, and more — 31 families, 33,350 parameters.

Weights are not arbitrary: each family's weighting scheme is derived from a
documented body of music research (Krumhansl & Kessler tonal hierarchies,
Piston's root-progression table, Narmour/Huron melodic expectancy, Tymoczko
voice-leading geometry, Juslin & Lindström emotion cues, Friberg & Sundström
swing measurements, ...). Inspect any family's provenance:

```
$ python -m music_engine.cli params                        # census, all families
$ python -m music_engine.cli params --research harmony.transition.core
$ python -m music_engine.cli params --show groove.onset --limit 20
```

## Analysis

```
$ python -m music_engine.cli analyze song.mid
```

Extracts key (Krumhansl-Schmuckler), mode, BPM, time signature, the chord
progression (template matching with bass weighting), the melody (skyline),
note density, syncopation, swing, seventh ratio, chromaticism, harmonic
rhythm and dissonance — then ranks the 24 genres and 16 emotions the material
most resembles, and reports a **band census**: how much of the source's
harmonic and melodic vocabulary sits in the registry's low / mid / high
weight bands (i.e. how conventional or adventurous the source itself is).

## Generation

```
$ python -m music_engine.cli generate \
    --prompt "a nostalgic lofi beat in F minor, laid back, slightly experimental" \
    --seed 11 --out skeleton
```

The prompt, the (optional) `--source` analysis, and explicit flags fuse into
a generation spec: genre blend, emotion blend, key, mode, BPM, energy, form,
and a **band target**. The band target is the engine's creativity control —
every candidate chord, interval and onset carries a base registry weight, and
the spec reshapes it:

- `--band high` — favour corpus-typical choices (faithful, idiomatic)
- `--band mid`  — sit between convention and surprise
- `--band low`  — deliberately hunt rare-but-real choices (adventurous)
- `--creativity 0..1` — how hard to chase the band

Band shaping steers the *creative* families (harmony, melody); groove,
orchestration and performance families stay genre-faithful so an adventurous
request still grooves. Harmony is found by stochastic beam search scoring six
families per transition; melody is a weighted walk over chord spans scoring
four families per note against a contour template. Same seed, same skeleton —
reproducible by construction.

Output: `skeleton.mid` (melody / chords / bass / drums tracks, GM programs
chosen by the orchestration families) and `skeleton.json` (the full chart).

## Web app

```
$ python -m music_engine.cli serve --port 8765
```

One page: type a prompt, optionally upload a source MIDI, download the
skeleton.

## Architecture

```
music_engine/
  theory.py          # pitch classes, modes, chord qualities, key profiles
  midi.py            # zero-dependency Standard MIDI File reader/writer
  parameters/
    schema.py        # Parameter, Registry, low/mid/high banding
    families.py      # 31 family builders -> 33,350 weighted parameters
    research.py      # documented research basis for every family
  analysis.py        # key/tempo/chords/melody/groove -> SourceProfile
  weighting.py       # prompt + source -> GenerationSpec; band shaping
  generation.py      # beam-search harmony, melody walk, bass, drums
  skeleton.py        # the Skeleton object; JSON + MIDI export
  cli.py / webapp.py # the app surfaces
```
