"""Research provenance for every parameter family.

Each family's base weights are derived from a documented body of music
research rather than hand-set per parameter (33,350 individual literature
jobs would be neither tractable nor more accurate than the structured
derivations below — the per-parameter weights ARE the research findings,
projected onto the family's grid).
"""

from __future__ import annotations

FAMILY_RESEARCH: dict[str, dict[str, str]] = {
    "tonality.key_profile": dict(
        basis="Krumhansl & Kessler (1982) probe-tone tonal hierarchy ratings; "
              "the standard profiles behind the Krumhansl-Schmuckler key-finding algorithm.",
        derivation="Raw 1-7 stability ratings rotated to all 24 keys and rescaled to [0,1].",
    ),
    "harmony.mode_degree_quality": dict(
        basis="Diatonic tertian harmony (Piston, 'Harmony'; Persichetti, "
              "'Twentieth-Century Harmony') extended to all seven church modes plus "
              "harmonic/melodic minor.",
        derivation="Scale-membership fraction of chord tones plus a bonus for the "
                   "quality produced by stacking thirds on the degree.",
    ),
    "harmony.transition.core": dict(
        basis="Piston's table of usual root progressions; corpus statistics from "
              "Tymoczko ('A Geometry of Music', 2011) and the McGill Billboard "
              "corpus (Burgoyne et al. 2011): descending-fifth motion dominates, "
              "dominants resolve down a fifth, leading-tone chords resolve up a step.",
        derivation="Degree-flow table scaled by diatonic-quality bonuses and "
                   "secondary-dominant resolution boosts.",
    ),
    "harmony.transition.genre": dict(
        basis="Genre harmony conventions: 12-bar blues changes; ii-V-I in jazz "
              "(Levine, 'The Jazz Theory Book'); I-V-vi-IV pop loops (Bennett 2014); "
              "Aeolian loops in EDM; riddim I-IV in reggae.",
        derivation="Core degree flow blended with per-genre idiom boosts and the "
                   "genre's seventh-chord appetite.",
    ),
    "harmony.borrowed": dict(
        basis="Modal interchange and secondary-dominant practice: bVII/bVI/bIII in "
              "rock (Everett 2004, 'Making Sense of Rock's Tonal Systems'), "
              "Neapolitan and V/V in common practice, backdoor bVII7 in jazz.",
        derivation="Catalogue of common borrowed roots scaled by each genre's "
                   "measured chromaticism appetite.",
    ),
    "harmony.cadence": dict(
        basis="Cadence taxonomy from Caplin ('Classical Form', 1998) plus vernacular "
              "cadences (backdoor, double-plagal, Andalusian).",
        derivation="Canonical strength ranking, gated by whether the mode supplies "
                   "a leading tone and idiom-matched per mode.",
    ),
    "voice.leading": dict(
        basis="Tymoczko (2011): efficient voice leading prefers minimal pitch-class "
              "displacement; common tones are the glue of progressions.",
        derivation="Weight decays with circular pitch-class distance.",
    ),
    "harmony.tension": dict(
        basis="Sensory dissonance curves (Plomp & Levelt 1965), aggregate dyad "
              "consonance (Huron 1994), and Lerdahl's tonal tension model (2001) "
              "for root-function distance; inversion instability from figured-bass practice.",
        derivation="Quality roughness + root tension relative to tonic + inversion penalty.",
    ),
    "melody.interval_bigram": dict(
        basis="Melodic expectancy: Narmour's implication-realization model (1990), "
              "von Hippel & Huron (2000) post-skip reversal, Vos & Troost (1989) "
              "interval distributions.",
        derivation="Proximity gaussian plus gap-fill bonus after leaps and "
                   "step-inertia within stepwise motion.",
    ),
    "melody.interval_trigram": dict(
        basis="Same expectancy literature at third order; trigram statistics of the "
              "Essen folksong corpus (Schaffrath 1995).",
        derivation="Folded-magnitude trigrams with leap-fill and stepwise-flow bonuses.",
    ),
    "melody.degree_tendency": dict(
        basis="Tendency tones in tonal melody (Aldwell & Schachter): ti->do, fa->mi; "
              "chromatic notes resolve by semitone; targets weighted by K&K stability.",
        derivation="Proximity gaussian times target stability with explicit "
                   "tendency-tone boosts per mode.",
    ),
    "melody.note_chord_consonance": dict(
        basis="Chord-scale theory (Nettles & Graf, 'The Chord Scale Theory & Jazz "
              "Harmony'): chord tones > colour tensions (9, 13) > avoid notes (b9 "
              "against root, 11 over major third).",
        derivation="Membership test against chord tones, then tension-class ranking.",
    ),
    "melody.contour": dict(
        basis="Huron (1996) contour typology of 36,000 folk melodies: arches "
              "dominate; Adams (1976) contour classification.",
        derivation="Eight canonical shapes sampled at 16 positions across four "
                   "ambitus spans.",
    ),
    "rhythm.duration_bigram": dict(
        basis="Rhythmic-ratio simplicity (Fraisse 1982): adjacent durations favour "
              "1:1 and 2:1 ratios; dotted ratios idiomatic but rarer.",
        derivation="Log-ratio gaussian with bonuses for simple integer ratios.",
    ),
    "groove.onset": dict(
        basis="Genre drum-pattern archetypes: four-on-the-floor (house/techno), "
              "backbeat (rock/pop), one-drop (reggae), two-step breaks (DnB), "
              "half-time trap; syncopation density from Witek et al. (2014) "
              "groove research.",
        derivation="Role-specific grid templates parameterized by each genre's "
                   "archetype flags, syncopation and energy.",
    ),
    "groove.accent": dict(
        basis="Metric hierarchy (Lerdahl & Jackendoff 1983, GTTM): accent strength "
              "follows metrical position; syncopated styles displace accents.",
        derivation="Metric-position template plus syncopation displacement.",
    ),
    "groove.microtiming": dict(
        basis="Swing-ratio measurements (Friberg & Sundström 2002: 1.0-3.5 ratios "
              "by tempo); laid-back microtiming in hip-hop/neo-soul (the 'Dilla feel').",
        derivation="Genre swing applied to off-positions; drag bonus for behind-the-beat styles.",
    ),
    "tempo.affinity": dict(
        basis="Genre tempo distributions from large playlist statistics (e.g. "
              "Spotify audio-features corpora): house ~124, DnB ~174, trap ~140 "
              "half-time, etc.; half/double-time perceptual equivalence (London 2004).",
        derivation="Gaussian around the genre centre with half- and double-time lobes.",
    ),
    "affect.emotion_feature": dict(
        basis="Juslin & Lindström (2010) cue-emotion mapping; Gabrielsson & "
              "Lindström (2010) review: tempo, mode, dissonance, register and "
              "dynamics are the strongest emotion cues.",
        derivation="Each emotion's circumplex position projects a target level "
                   "onto 16 cue axes; weights are gaussians around the target.",
    ),
    "affect.key_emotion": dict(
        basis="Mode-valence effect (Hevner 1935); residual key-character claims "
              "(Schubart 1806) kept deliberately small under equal temperament.",
        derivation="Major/minor valence alignment plus small key-character offsets.",
    ),
    "affect.mode_emotion": dict(
        basis="Modal brightness ordering (lydian brightest -> locrian darkest) and "
              "its affective correlates (Temperley & Tan 2013, mode preference study).",
        derivation="Brightness-valence distance with boosts for dark high-arousal modes.",
    ),
    "affect.genre_emotion": dict(
        basis="Genre-emotion association studies (Eerola 2011, multidimensional "
              "emotion in genre-specific music).",
        derivation="Distance between genre energy/darkness and emotion arousal/valence.",
    ),
    "affect.emotion_chord": dict(
        basis="Chord-quality affect ratings (Lahdelma & Eerola 2016): single chords "
              "carry reliable valence/tension percepts tracking roughness and "
              "major/minor quality.",
        derivation="Quality tension matched to the emotion's tension target, plus "
                   "minorness-valence and root-darkness alignment.",
    ),
    "form.section_transition": dict(
        basis="Verse-chorus form grammar (Covach 2005; Summach 2011 on the rise of "
              "the prechorus); EDM build-drop conventions (Butler 2006).",
        derivation="Hand-built grammar of plausible section successions.",
    ),
    "form.section_profile": dict(
        basis="Section-level energy/texture norms: choruses are louder, denser, "
              "higher (de Clercq 2012 corpus analysis of rock form).",
        derivation="Each section's canonical energy projected across 16 feature axes.",
    ),
    "form.dynamics_curve": dict(
        basis="Intra-section dynamic shapes: build curves in prechoruses and "
              "breakdowns, sustained plateaus in choruses/drops.",
        derivation="Shape functions sampled at 32 steps per section.",
    ),
    "orchestration.instrument_role": dict(
        basis="Orchestration practice (Adler, 'The Study of Orchestration'): "
              "register, sustain and attack determine role fitness.",
        derivation="Instrument trait vectors (register, sustain, acoustic, energy) "
                   "combined per role.",
    ),
    "orchestration.genre_instrument": dict(
        basis="Genre instrumentation conventions (e.g. Moore, 'Rock: The Primary "
              "Text'; Butler 2006 for EDM palettes).",
        derivation="Acoustic/energy trait match to the genre plus signature-instrument boosts.",
    ),
    "tonality.genre_mode": dict(
        basis="Modal usage by genre: Aeolian/Dorian dominance in EDM and metal "
              "(Moore 1992 'Patterns of harmony'), Ionian/Mixolydian in country/folk.",
        derivation="Ranked mode preferences per genre with brightness fallback.",
    ),
    "groove.bass_pattern": dict(
        basis="Bass-line conventions: root-on-downbeat, offbeat house bass, "
              "riddim placement in reggae, syncopated 16th funk (Danielsen 2006).",
        derivation="Genre archetype grids modulated by syncopation appetite.",
    ),
    "performance.humanize": dict(
        basis="Expressive performance research: timing/velocity variability ranges "
              "(Repp 1992), ghost-note density in funk/jazz drumming.",
        derivation="Genre acoustic-ness and syncopation scaled per role and aspect.",
    ),
}


def research_for(family: str) -> dict[str, str]:
    return FAMILY_RESEARCH.get(family, dict(basis="(undocumented)", derivation=""))


def coverage(families: list[str]) -> tuple[int, int]:
    """How many of the given families have documented research provenance."""
    return sum(1 for f in families if f in FAMILY_RESEARCH), len(families)
