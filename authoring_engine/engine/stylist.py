"""Stylist: translates resolved parameters into a system prompt and a
post-draft pass that enforces simple style invariants.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from ..parameters.profiles import Profile


_ADVERB_RE = re.compile(r"\b\w+ly\b", re.IGNORECASE)
_DOUBLE_SPACES = re.compile(r"  +")


@dataclass
class StyleReport:
    notes: list[str]
    cuts: int
    rewrites: int


class Stylist:
    def __init__(self, profile: Profile):
        self.profile = profile
        self._resolved = profile.resolved()

    # ---- prompt building -------------------------------------------------
    def system_prompt(self) -> str:
        r = self._resolved
        ancestors = self._ancestor_blurb()
        return "\n".join([
            "You are a careful short-fiction writer with the following posture:",
            f"  Form: {r.get('genre.form', 'short_story')} at "
            f"~{r.get('genre.length_target_words', 4000)} words "
            f"(±{int(r.get('genre.length_tolerance_pct', 0.15) * 100)}%).",
            f"  Primary genre: {r.get('genre.primary', 'literary')}. "
            f"Mode: {r.get('genre.mode', 'realist')}. "
            f"Tonal register: {r.get('genre.tonal_register', 'tragicomic')}.",
            f"  POV: {r.get('structure.pov', 'third_close')}, distance "
            f"{r.get('structure.pov_distance', 'close')}, tense "
            f"{r.get('structure.tense', 'past')}.",
            f"  Voice register: {r.get('voice.register', 'plain')}. "
            f"Warmth: {r.get('voice.persona_warmth', 'cool')}. "
            f"Humor: {r.get('voice.humor_register', 'wry')}.",
            f"  Sentences: target mean {r.get('style.sentence_length_mean', 16)} words, "
            f"stdev {r.get('style.sentence_length_stdev', 10)}, max "
            f"{r.get('style.sentence_length_max', 80)}.",
            f"  Lexicon: concrete:abstract ~{r.get('voice.concrete_abstract_ratio', 0.70):.2f}, "
            f"latinate:anglo ~{r.get('voice.latinate_anglo_ratio', 0.30):.2f}, "
            f"adverb density {r.get('voice.adverb_density', 'low')}, "
            f"cliché filter {r.get('voice.cliche_filter', 'strict')}.",
            f"  Figures: density {r.get('voice.figure_density', 'mid')}, "
            f"freshness {r.get('voice.metaphor_freshness', 'high')}, "
            f"consistency {r.get('voice.metaphor_consistency', 'high')}.",
            f"  Dialogue: tags minimal ({r.get('style.dialog_tag_minimalism', 'high')}); "
            f"beat-over-tag ratio {r.get('style.beat_over_tag_ratio', 0.70):.2f}; "
            f"subtext ratio {r.get('dialogue.subtext_ratio', 0.65):.2f}.",
            f"  Theme: primary {r.get('theme.primary', 'memory')}; "
            f"didacticism cap {r.get('theme.didacticism_cap', 'low')}; "
            f"subtext:text {r.get('theme.subtext_to_text_ratio', 0.65):.2f}.",
            f"  Mood arc: opens {r.get('emotion.opening_mood', 'unease')}, "
            f"peaks {r.get('emotion.peak_emotion', 'grief')} at "
            f"{r.get('emotion.peak_position', 0.80):.2f}, closes "
            f"{r.get('emotion.closing_mood', 'ache')}.",
            f"  Ethics: violence {r.get('theme.violence_handling', 'off_page')}, "
            f"sex {r.get('theme.sex_handling', 'implied')}, "
            f"slur policy {r.get('ethics.slur_policy', 'as_recorded')}, "
            f"punching {r.get('ethics.punching_direction', 'up')}.",
            f"  Ancestors: {ancestors}",
            "",
            "Working rules:",
            "  - Earn every modifier. Cut adverbs unless they do work.",
            "  - Show the body before naming the feeling.",
            "  - Let scene transitions be hard cuts unless told otherwise.",
            "  - Refuse to explain. Trust the reader.",
            "  - Make the closing image rhyme with the opening, changed.",
        ])

    def _ancestor_blurb(self) -> str:
        names = []
        for slot in ("ancestor_1", "ancestor_2", "ancestor_3"):
            n = self._resolved.get(f"influence.{slot}", "")
            w = self._resolved.get(f"influence.{slot}_weight", 0.0)
            if n:
                names.append(f"{n}({w:.1f})")
        anti = self._resolved.get("influence.anti_influence", "")
        if anti:
            names.append(f"not:{anti}")
        return ", ".join(names) if names else "self"

    # ---- post-draft pass --------------------------------------------------
    def enforce(self, text: str) -> tuple[str, StyleReport]:
        notes: list[str] = []
        cuts = 0
        rewrites = 0

        # Cap adverb density.
        target_density = {
            "none": 0.00, "low": 0.03, "mid": 0.06, "high": 0.10, "extreme": 0.20,
        }.get(self._resolved.get("voice.adverb_density", "low"), 0.06)
        words = text.split()
        n_words = max(1, len(words))
        adverbs = _ADVERB_RE.findall(text)
        density = len(adverbs) / n_words
        if density > target_density:
            # Drop any -ly word adjacent to a verb (heuristic).
            allow = max(1, int(target_density * n_words))
            kept = 0
            new_words: list[str] = []
            for w in words:
                if re.fullmatch(r"\w+ly", w, flags=re.IGNORECASE):
                    if kept < allow:
                        new_words.append(w)
                        kept += 1
                    else:
                        cuts += 1
                        continue
                else:
                    new_words.append(w)
            text = " ".join(new_words)
            notes.append(
                f"adverb density {density:.3f} → cut {cuts} (target {target_density:.3f})"
            )

        # Collapse double-spaces.
        text2 = _DOUBLE_SPACES.sub(" ", text)
        if text2 != text:
            rewrites += 1
            text = text2

        # Sentence-length cap.
        max_len = int(self._resolved.get("style.sentence_length_max", 80))
        new_sentences = []
        for s in re.split(r"(?<=[.!?])\s+", text):
            words = s.split()
            if len(words) > max_len:
                mid = len(words) // 2
                # Break at the nearest comma to mid.
                for i in range(mid, max(0, mid - 10), -1):
                    if words[i].endswith(","):
                        first = " ".join(words[: i + 1]).rstrip(",") + "."
                        rest = " ".join(words[i + 1:])
                        if rest and not rest[0].isupper():
                            rest = rest[0].upper() + rest[1:]
                        new_sentences.append(first + " " + rest)
                        rewrites += 1
                        break
                else:
                    new_sentences.append(s)
            else:
                new_sentences.append(s)
        text = " ".join(new_sentences)

        return text, StyleReport(notes=notes, cuts=cuts, rewrites=rewrites)
