# Prompt cookbook — music skeleton engine

The spec builder reads genres (24 + synonyms), emotions (16 + synonyms),
keys ("in F# minor"), tempi ("76 bpm", "laid back", "driving"), and band
words ("experimental" -> low band, "classic" -> high band) from free text.

```bash
# Faithful genre studies (high band)
python -m music_engine.cli generate --prompt "a classic motown soul groove in C major" --seed 1
python -m music_engine.cli generate --prompt "timeless bossa nova, warm and romantic, 126 bpm" --seed 2

# Mood-first (key and tempo inferred from the emotion blend)
python -m music_engine.cli generate --prompt "grieving cinematic strings, very slow" --seed 3
python -m music_engine.cli generate --prompt "euphoric trance anthem" --bars 32 --seed 4

# Adventurous (low band: rare-but-real harmonic moves)
python -m music_engine.cli generate --prompt "experimental jazz in Eb, surprising changes" --seed 5
python -m music_engine.cli generate --prompt "left-field indie rock, bittersweet" --band low --creativity 0.8 --seed 6

# Source-driven: analyze a MIDI file, inherit its key/tempo/genre, then push it somewhere new
python -m music_engine.cli generate --source mysong.mid --prompt "keep it faithful" --seed 7
python -m music_engine.cli generate --source mysong.mid --prompt "darker and more aggressive" --band mid --seed 8

# Genre blends: every named genre joins the blend
python -m music_engine.cli generate --prompt "lofi jazz with a hint of bossa nova, dreamy" --seed 9
```

The three committed skeletons in `examples/skeletons/` were produced by:

```bash
python -m music_engine.cli generate --prompt "a nostalgic lofi beat in F minor, laid back, slightly experimental" --seed 11 --out examples/skeletons/lofi_f_minor
python -m music_engine.cli generate --prompt "an anthemic uplifting house track" --seed 4 --bars 32 --out examples/skeletons/house_anthem
python -m music_engine.cli generate --prompt "haunting cinematic score in D minor, very slow" --seed 9 --out examples/skeletons/cinematic_d_minor
```
