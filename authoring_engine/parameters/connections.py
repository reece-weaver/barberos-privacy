"""Connections between parameters.

Two parameters can be "connected" for several reasons:
    - explicit related-ids declared on the Parameter
    - shared subcategory
    - shared craft tag (e.g. pacing, sound, scene-craft)
    - one obviously implicates another (pov -> distance, etc.)

The connection graph lets the planner ask: 'if I set X, what's the family of
parameters I should set alongside it to stay coherent?'  It also gives the
critic a way to look for incoherent neighborhoods.

The graph is built lazily; the build itself is pure Python with no third-party
deps so the engine remains runnable in any offline environment.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterable

from .schema import Parameter


# Hand-curated implications between parameters. Each pair (a, b, weight)
# states: when reasoning about a, also consult b. Weights are 0..1.
EXPLICIT_IMPLICATIONS: list[tuple[str, str, float]] = [
    ("structure.pov", "structure.pov_distance", 0.9),
    ("structure.pov", "voice.persona_distance", 0.8),
    ("structure.pov", "voice.free_indirect_usage", 0.7),
    ("structure.pov", "character.interiority_depth", 0.7),
    ("structure.tense", "voice.diction_temperature", 0.4),
    ("structure.shape", "structure.beat_count", 0.6),
    ("structure.climax_position", "prosody.climax_cadence", 0.7),
    ("structure.opening_hook", "style.opening_line_strategy", 0.7),
    ("structure.closing_image", "style.closing_line_strategy", 0.7),
    ("character.protagonist_arc", "structure.want_vs_need_distance", 0.8),
    ("character.protagonist_flaw", "character.protagonist_virtue", 0.5),
    ("character.protagonist_wound", "theme.trauma_handling", 0.7),
    ("character.protagonist_dialect", "dialogue.dialect_spelling_intensity", 0.7),
    ("genre.primary", "voice.register", 0.6),
    ("genre.primary", "setting.tech_level", 0.4),
    ("genre.primary", "setting.magic_present", 0.6),
    ("genre.form", "genre.length_target_words", 0.9),
    ("genre.length_target_words", "prosody.word_count", 0.9),
    ("genre.length_target_words", "structure.beat_count", 0.5),
    ("genre.mode", "setting.uncanny_density", 0.7),
    ("setting.magic_present", "setting.magic_system_type", 0.9),
    ("setting.magic_present", "setting.magic_cost_visibility", 0.7),
    ("setting.era_label", "setting.year_anchor", 0.9),
    ("setting.weather_primary", "imagery.recurring_weather", 0.5),
    ("setting.urban_rural_axis", "setting.density_population", 0.7),
    ("style.sentence_length_mean", "style.sentence_length_stdev", 0.7),
    ("style.sentence_length_mean", "prosody.cadence_target", 0.7),
    ("style.paragraph_length_mean", "prosody.paragraph_breath_pattern", 0.7),
    ("style.dialog_tag_minimalism", "dialogue.tag_density", 0.9),
    ("style.dialog_tag_minimalism", "dialogue.beat_over_tag_ratio", 0.8),
    ("theme.primary", "imagery.symbol_to_literal_ratio", 0.5),
    ("theme.primary", "imagery.recurring_object", 0.4),
    ("theme.sex_handling", "ethics.sexual_specificity_cap", 0.8),
    ("theme.violence_handling", "ethics.violence_specificity_cap", 0.8),
    ("dialogue.subtext_ratio", "theme.subtext_to_text_ratio", 0.7),
    ("dialogue.idiolect_intensity", "character.protagonist_voice_signature", 0.6),
    ("emotion.peak_emotion", "emotion.peak_position", 0.9),
    ("emotion.opening_mood", "structure.opening_hook", 0.5),
    ("emotion.closing_mood", "structure.ending_mode", 0.6),
    ("emotion.attachment_style", "character.protagonist_lie", 0.5),
    ("influence.ancestor_1", "voice.register", 0.5),
    ("influence.ancestor_1", "style.sentence_length_mean", 0.4),
    ("influence.ancestor_1", "prosody.cadence_target", 0.5),
    ("reader.flesch_kincaid_target", "style.sentence_length_mean", 0.7),
    ("reader.flesch_kincaid_target", "voice.register", 0.6),
    ("knowledge.embedding_model", "knowledge.retrieval_k", 0.4),
    ("knowledge.retrieval_k", "knowledge.bm25_weight", 0.4),
    ("research.domain_density", "research.jargon_allowance", 0.7),
    ("output.medium", "output.audio_runtime_target_min", 0.6),
    ("output.medium", "output.font_feel", 0.4),
    ("revision.passes_planned", "revision.cut_target_pct", 0.5),
    ("revision.cut_target_pct", "style.kill_darlings_aggression", 0.6),
    ("scene.opening_strategy", "structure.opening_hook", 0.6),
    ("scene.transition_style", "structure.chronology", 0.5),
]


@dataclass
class ConnectionGraph:
    """Connection graph over Parameter ids."""
    adjacency: dict[str, dict[str, float]] = field(default_factory=lambda: defaultdict(dict))

    def add(self, a: str, b: str, weight: float) -> None:
        if a == b:
            return
        w = max(self.adjacency[a].get(b, 0.0), weight)
        self.adjacency[a][b] = w
        w2 = max(self.adjacency[b].get(a, 0.0), weight)
        self.adjacency[b][a] = w2

    def neighbors(self, pid: str, min_weight: float = 0.0) -> list[tuple[str, float]]:
        items = self.adjacency.get(pid, {}).items()
        return sorted(
            ((k, v) for k, v in items if v >= min_weight),
            key=lambda kv: -kv[1],
        )

    def family(self, pid: str, depth: int = 1, min_weight: float = 0.3) -> set[str]:
        """Return the set of parameters within `depth` hops, filtered by weight."""
        frontier = {pid}
        seen = {pid}
        for _ in range(depth):
            nxt: set[str] = set()
            for f in frontier:
                for k, w in self.adjacency.get(f, {}).items():
                    if w >= min_weight and k not in seen:
                        nxt.add(k)
                        seen.add(k)
            frontier = nxt
        return seen - {pid}

    def degree(self, pid: str) -> int:
        return len(self.adjacency.get(pid, {}))

    def edge_count(self) -> int:
        return sum(len(v) for v in self.adjacency.values()) // 2


def build_connection_graph(
    parameters: Iterable[Parameter],
    *,
    subcategory_weight: float = 0.35,
    category_weight: float = 0.15,
    tag_weight: float = 0.40,
) -> ConnectionGraph:
    """Build the parameter connection graph.

    Combines:
      - explicit related-ids on Parameter
      - explicit hand-curated implications
      - same-subcategory siblings (medium weight)
      - same-category siblings (light weight, capped per category)
      - shared tag siblings
    """
    g = ConnectionGraph()
    params = list(parameters)
    ids = {p.id for p in params}

    for p in params:
        for rel in p.related:
            if rel in ids:
                g.add(p.id, rel, 0.85)

    for a, b, w in EXPLICIT_IMPLICATIONS:
        if a in ids and b in ids:
            g.add(a, b, w)

    by_subcat: dict[tuple[str, str], list[str]] = defaultdict(list)
    by_cat: dict[str, list[str]] = defaultdict(list)
    by_tag: dict[str, list[str]] = defaultdict(list)
    for p in params:
        by_subcat[(p.category, p.subcategory)].append(p.id)
        by_cat[p.category].append(p.id)
        for tag in p.tags:
            by_tag[tag].append(p.id)

    for ids_list in by_subcat.values():
        for i, a in enumerate(ids_list):
            for b in ids_list[i + 1:]:
                g.add(a, b, subcategory_weight)

    # category links are pruned: only link parameters whose names share a
    # token so we don't make the graph hub-and-spoke.
    for cat_ids in by_cat.values():
        for i, a in enumerate(cat_ids):
            a_tokens = set(a.split(".")[-1].split("_"))
            for b in cat_ids[i + 1:]:
                b_tokens = set(b.split(".")[-1].split("_"))
                if a_tokens & b_tokens:
                    g.add(a, b, category_weight)

    for ids_list in by_tag.values():
        for i, a in enumerate(ids_list):
            for b in ids_list[i + 1:]:
                g.add(a, b, tag_weight)

    return g
