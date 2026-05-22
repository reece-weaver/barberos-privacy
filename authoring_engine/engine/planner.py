"""Planner: from premise + profile + knowledge → beat outline.

The planner reads the resolved parameter set, consults the knowledge store
for related material, and produces a beat sequence whose count and shape
follow the parameters. Each beat carries its own micro-profile so the
drafter knows what cadence, mood, and image to lean on at that moment.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

from ..knowledge.store import KnowledgeStore
from ..knowledge.graph import KnowledgeGraph
from ..parameters.catalogue import PARAMETERS
from ..parameters.connections import build_connection_graph
from ..parameters.profiles import Profile


@dataclass
class Beat:
    index: int
    label: str
    position: float
    target_words: int
    goal: str = ""
    conflict: str = ""
    image_seed: str = ""
    mood: str = ""
    cadence: str = ""
    interiority_depth: str = ""
    pace: str = ""
    knowledge_seeds: list[str] = field(default_factory=list)
    related_parameters: list[str] = field(default_factory=list)


@dataclass
class Plan:
    premise: str
    profile_name: str
    target_words: int
    beats: list[Beat] = field(default_factory=list)
    motifs: list[str] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    entities: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)
    promises: list[str] = field(default_factory=list)
    notes: dict[str, str] = field(default_factory=dict)


_DEFAULT_BEAT_LABELS = (
    "opening", "first_turn", "second_turn", "midpoint",
    "pinch", "crisis", "climax", "resolution", "coda",
)

_SHAPE_BEAT_LABELS: dict[str, tuple[str, ...]] = {
    "freytag": ("exposition", "inciting", "rising", "midpoint", "rising_2",
                "climax", "falling", "resolution", "coda"),
    "heros_journey": ("ordinary", "call", "refusal", "threshold", "tests",
                      "ordeal", "reward", "return", "transformation"),
    "save_the_cat": ("opening_image", "setup", "catalyst", "debate", "break",
                     "fun_games", "midpoint", "bad_guys_close", "all_lost",
                     "dark_night", "finale", "final_image"),
    "kishotenketsu": ("ki_setup", "sho_complication", "ten_twist", "ketsu_resolution"),
    "in_medias_res": ("midstride", "backfill", "complication", "crisis",
                      "climax", "resolution"),
    "circular": ("open", "depart", "search", "find", "return"),
    "braided": ("strand_a", "strand_b", "knot", "strand_a", "strand_b", "knot",
                "resolution"),
    "frame": ("frame_open", "inner_open", "inner_crisis", "inner_close",
              "frame_close"),
    "diary": ("entry_1", "entry_2", "entry_3", "entry_4", "entry_5"),
    "epistolary": ("letter_1", "letter_2", "letter_3", "reply", "final_letter"),
    "mosaic": ("piece_1", "piece_2", "piece_3", "piece_4", "piece_5", "piece_6"),
    "spiral": ("first_pass", "second_pass", "third_pass", "convergence"),
    "vignette": ("vignette_1", "vignette_2", "vignette_3", "vignette_4"),
    "fragment": ("frag_1", "frag_2", "frag_3", "frag_4", "frag_5"),
    "anti_plot": ("present", "drift", "drift_2", "drift_3", "withhold"),
}


class Planner:
    def __init__(
        self,
        store: Optional[KnowledgeStore] = None,
        graph: Optional[KnowledgeGraph] = None,
        seed: int = 0,
    ):
        self.store = store
        self.graph = graph
        self._rng = random.Random(seed)
        self._param_graph = build_connection_graph(PARAMETERS)

    def plan(self, premise: str, profile: Profile, target_words: Optional[int] = None) -> Plan:
        resolved = profile.resolved()
        target = target_words or resolved.get("genre.length_target_words", 4000)
        shape = resolved.get("structure.shape", "kishotenketsu")
        beat_count_param = resolved.get("structure.beat_count", 12)

        labels = list(_SHAPE_BEAT_LABELS.get(shape, _DEFAULT_BEAT_LABELS))
        if len(labels) < beat_count_param:
            # repeat middle labels to reach beat_count_param
            mid = labels[1:-1] or labels
            while len(labels) < beat_count_param:
                labels.insert(-1, mid[len(labels) % len(mid)] + "_more")
        elif len(labels) > beat_count_param:
            keep_first = labels[0]
            keep_last = labels[-1]
            middle = labels[1:-1]
            step = max(1, len(middle) // max(1, beat_count_param - 2))
            shrunk = middle[::step][: max(0, beat_count_param - 2)]
            labels = [keep_first, *shrunk, keep_last]

        # Position curve.
        positions = self._positions(resolved, len(labels))

        # Word budget across beats — heavier at climax.
        weights = self._beat_weights(resolved, len(labels))
        total_w = sum(weights) or 1.0
        words = [max(40, int(target * w / total_w)) for w in weights]

        # Knowledge seeding.
        seeds_by_beat = self._seed_with_knowledge(premise, len(labels))
        motifs, images, entities = self._collect_signals(premise)

        # Mood arc.
        opening_mood = resolved.get("emotion.opening_mood", "unease")
        closing_mood = resolved.get("emotion.closing_mood", "ache")
        peak_emotion = resolved.get("emotion.peak_emotion", "grief")
        peak_position = resolved.get("emotion.peak_position", 0.80)

        beats: list[Beat] = []
        for i, label in enumerate(labels):
            pos = positions[i]
            mood = self._interpolate_mood(opening_mood, closing_mood, peak_emotion,
                                          peak_position, pos)
            cadence = self._cadence_at(resolved, pos)
            interiority = resolved.get(f"beats.{label}_interiority_depth",
                                       resolved.get("character.interiority_depth", "high"))
            pace = resolved.get(f"beats.{label}_pace", "mid")
            image_seed = images[i % max(1, len(images))] if images else ""

            beat = Beat(
                index=i,
                label=label,
                position=pos,
                target_words=words[i],
                goal=self._infer_goal(label, premise),
                conflict=self._infer_conflict(label, resolved),
                image_seed=image_seed,
                mood=mood,
                cadence=cadence,
                interiority_depth=interiority,
                pace=pace,
                knowledge_seeds=seeds_by_beat[i],
                related_parameters=self._related_parameters_for_beat(label),
            )
            beats.append(beat)

        return Plan(
            premise=premise,
            profile_name=profile.name,
            target_words=target,
            beats=beats,
            motifs=motifs,
            images=images,
            entities=entities,
            questions=self._derive_questions(premise, resolved),
            promises=self._derive_promises(premise, resolved),
            notes={
                "shape": shape,
                "pov": resolved.get("structure.pov", "third_close"),
                "tense": resolved.get("structure.tense", "past"),
            },
        )

    # ---- internal helpers --------------------------------------------------
    def _positions(self, resolved: dict, n: int) -> list[float]:
        if n <= 1:
            return [0.5]
        out = [
            resolved.get("structure.inciting_position", 0.10),
            resolved.get("structure.first_turn_position", 0.25),
            resolved.get("structure.midpoint_position", 0.50),
            resolved.get("structure.crisis_position", 0.70),
            resolved.get("structure.climax_position", 0.85),
        ]
        # Stretch / shrink to fill n beats by linear interpolation.
        evenly = [i / (n - 1) for i in range(n)]
        # Bias the evenly-spaced positions toward the known landmarks.
        landmarks = sorted({0.0, *out, 1.0})
        biased: list[float] = []
        for ev in evenly:
            # Find nearest landmark, blend.
            lm = min(landmarks, key=lambda x: abs(x - ev))
            biased.append((ev * 0.6) + (lm * 0.4))
        return biased

    def _beat_weights(self, resolved: dict, n: int) -> list[float]:
        # Heaviest words at climax and just before.
        climax_pos = resolved.get("structure.climax_position", 0.85)
        weights: list[float] = []
        for i in range(n):
            pos = (i + 0.5) / n
            distance = abs(pos - climax_pos)
            w = 1.0 + max(0.0, 0.8 - 2.0 * distance)
            weights.append(w)
        return weights

    def _seed_with_knowledge(self, premise: str, n: int) -> list[list[str]]:
        out: list[list[str]] = [[] for _ in range(n)]
        if not self.store:
            return out
        chunks = self.store.retrieve(premise, k=max(n * 2, 6))
        for i, (chunk, _score) in enumerate(chunks):
            out[i % n].append(chunk.text[:240])
        return out

    def _collect_signals(self, premise: str) -> tuple[list[str], list[str], list[str]]:
        if not self.store:
            return [], [], []
        from ..knowledge.analyze import analyze_text, aggregate
        analyses = [analyze_text(d.text) for d in self.store.documents.values()]
        analyses.append(analyze_text(premise))
        agg = aggregate(analyses)
        motifs = list(agg.motifs.keys())[:8]
        images = self._motifs_to_images(motifs)
        entities = agg.entities[:12]
        return motifs, images, entities

    def _motifs_to_images(self, motifs: list[str]) -> list[str]:
        bank = {
            "water": "an opened tap pulsing into a steel sink",
            "fire": "a stovetop flame held one notch too low",
            "stone": "the corner of a step worn by other feet",
            "thresholds": "a screen door that does not close",
            "machines": "a fan that hesitates each rotation",
            "kinship": "a name spoken at an empty doorway",
            "weather": "snow that doesn't reach the ground",
            "domestic": "a chipped mug, the wrong way around",
            "labor": "the soft thud of timecards in a punch clock",
            "memory": "a photograph wedged in a phonebook",
            "loss": "an unmade bed at noon",
            "body": "a hand that won't stop moving",
            "light": "a porch light left on at noon",
            "money": "a check folded twice in a pocket",
            "religion": "a hymn played on the wrong instrument",
        }
        return [bank[m] for m in motifs if m in bank]

    def _interpolate_mood(self, opening: str, closing: str, peak: str,
                          peak_pos: float, pos: float) -> str:
        if pos <= 0.20:
            return opening
        if pos >= 0.95:
            return closing
        if abs(pos - peak_pos) <= 0.08:
            return peak
        if pos < peak_pos:
            return f"{opening}->{peak}"
        return f"{peak}->{closing}"

    def _cadence_at(self, resolved: dict, pos: float) -> str:
        if pos <= 0.15:
            return resolved.get("prosody.opening_cadence", "alert")
        if pos >= 0.85:
            return resolved.get("prosody.closing_cadence", "fall")
        if 0.45 <= pos <= 0.55:
            return resolved.get("prosody.midpoint_cadence", "thrust")
        if 0.65 <= pos <= 0.80:
            return resolved.get("prosody.crisis_cadence", "fragment")
        return resolved.get("prosody.cadence_target", "rolling")

    def _infer_goal(self, label: str, premise: str) -> str:
        templates = {
            "opening": "Orient inside a single concrete image; refuse to explain.",
            "exposition": "Lay the wound under the surface without naming it.",
            "ordinary": "Show the protagonist's ordinary world wanting something it can't say.",
            "inciting": "Land the call that cannot be unheard.",
            "catalyst": "Tip the world; protagonist registers it before the reader.",
            "first_turn": "Force a decision the protagonist isn't ready to make.",
            "midstride": "Open mid-action; the reader catches up by what the body does.",
            "midpoint": "Reverse — what looked true is half-true.",
            "ten_twist": "Introduce the turn that recolors what came before.",
            "crisis": "Strip away the option the protagonist was counting on.",
            "all_lost": "Show the loss as quiet and total.",
            "climax": "Make the protagonist choose, knowing the cost.",
            "ordeal": "Pay the cost in body.",
            "resolution": "Lower the camera; one act of attention.",
            "ketsu_resolution": "Resolve sideways: a sound, an object, a returning image.",
            "coda": "A small motion, later — proof or refusal.",
        }
        return templates.get(label, f"Advance: {premise[:120]}")

    def _infer_conflict(self, label: str, resolved: dict) -> str:
        modes = resolved.get("structure.conflict_modes", ("self", "other"))
        return " vs. ".join(modes[:2]) if modes else "self vs. self"

    def _related_parameters_for_beat(self, label: str) -> list[str]:
        keys = [f"beats.{label}_voice_warmth", f"beats.{label}_image_density",
                f"beats.{label}_sentence_length", f"beats.{label}_pace",
                f"beats.{label}_interiority_depth"]
        return [k for k in keys if k in {p.id for p in PARAMETERS}]

    def _derive_questions(self, premise: str, resolved: dict) -> list[str]:
        q = resolved.get("structure.story_question", "").strip()
        out = []
        if q:
            out.append(q)
        first = premise.strip().split(".")[0]
        if first:
            out.append(f"What does the protagonist refuse to know about {first.lower()[:60]}?")
        out.append("What image must return changed?")
        return out

    def _derive_promises(self, premise: str, resolved: dict) -> list[str]:
        p = resolved.get("structure.promise_to_reader", "").strip()
        out = []
        if p:
            out.append(p)
        out.append("A withheld thing will be named — not explained — by the close.")
        return out
