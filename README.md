# Parameter Engines

Two zero-dependency engines that drive creative generation through large,
research-grounded parameter registries:

- **Authoring Engine** (`authoring_engine/`) — short-form fiction, ~850 craft
  parameters. Documented below.
- **Music Skeleton Engine** (`music_engine/`) — analyzes any MIDI file and
  generates DAW-ready song skeletons (key, BPM, chord chart with roman
  numerals, melody, bass, drums) from a **33,350-parameter** weighted music
  model. See [`music_engine/README.md`](music_engine/README.md).

```bash
python -m music_engine.cli params --count          # 33350
python -m music_engine.cli analyze song.mid
python -m music_engine.cli generate --prompt "a nostalgic lofi beat in F minor"
python -m music_engine.cli serve                   # web app
```

---

# Authoring Engine

A short-form fiction authoring engine driven by **800+ named craft parameters**.

The engine is built around five capabilities:

1. **Gather** related knowledge from raw text, files, or URLs.
2. **Analyze** it (entities, motifs, vocab fingerprints, themes, sentiment, register).
3. **Store** it in a hybrid keyword + vector + graph store (in-memory, JSON persistent).
4. **Organize** it by topic clusters, salience, recency, and provenance.
5. **Connect** parameters to each other and to knowledge nodes so the engine can
   plan, draft, and revise short stories with a defensible point of view.

## Why parameters?

Every concrete craft decision a writer makes — the cadence of a sentence, the
choice of free indirect over close third, the cost of magic in a world, the
ratio of dialogue beats to tags — can be named, set as a knob, and made to
interact with others. The catalogue ships ~850 parameters across 20 craft
domains. See `authoring_engine/parameters/catalogue.py`.

```
$ python -m authoring_engine.cli params --count
850
```

## Quick start

```bash
pip install -e .
python -m authoring_engine.cli params --by-category
python -m authoring_engine.cli ingest examples/seed_knowledge/
python -m authoring_engine.cli write \
    --profile examples/profiles/carverian.json \
    --premise "A locksmith answers a call at 3am that turns out to be from his daughter, who has been missing for ten years." \
    --target-words 1800
```

## Architecture

```
authoring_engine/
  parameters/        # 800+ craft levers, schemas, profiles, parameter graph
  knowledge/         # ingest, analyze, store, organize, knowledge graph
  engine/            # planner, drafter, stylist, critic, llm backend
  cli.py             # command-line interface
```

The default LLM backend is `MockModel` — a deterministic template fill so the
engine runs offline. Setting `ANTHROPIC_API_KEY` switches to Claude
(`claude-opus-4-7`) with prompt caching enabled.

## Author profiles

Profiles in `examples/profiles/` set hundreds of parameters in a single file
to reproduce a recognizable craft posture — Carverian dirty realism,
Borgesian metafiction, Munrovian small-town interiority. Mix-and-merge to
produce hybrid signatures.

## Testing

```
pytest -q
```
