"""Critic: scores a draft against the parameter profile and the plan.

Operates entirely offline using heuristics. Returns numeric scores plus a
prioritized list of suggested revisions tied to specific parameter ids — so
the next draft can be steered by tweaking parameters rather than chasing
free-text notes.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

from ..knowledge.analyze import analyze_text
from ..parameters.profiles import Profile
from .planner import Plan


@dataclass
class CriticIssue:
    parameter_id: str
    severity: float  # 0..1
    note: str


@dataclass
class CriticReport:
    word_count_score: float = 0.0
    sentence_length_score: float = 0.0
    adverb_density_score: float = 0.0
    motif_coverage_score: float = 0.0
    theme_coverage_score: float = 0.0
    show_vs_tell_score: float = 0.0
    cliche_score: float = 0.0
    consistency_score: float = 0.0
    overall: float = 0.0
    issues: list[CriticIssue] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


_TELL_VERBS = {"felt", "thought", "knew", "realized", "noticed", "saw",
               "heard", "wondered", "decided", "believed", "remembered"}
_CLICHES = {
    "at the end of the day", "needless to say", "every fiber of his being",
    "every fiber of her being", "heart of gold", "calm before the storm",
    "ice ran through her veins", "ice ran through his veins",
    "his heart skipped a beat", "her heart skipped a beat",
    "blood ran cold", "bated breath", "in the nick of time",
}


class Critic:
    def __init__(self, profile: Profile):
        self.profile = profile
        self._r = profile.resolved()

    def review(self, draft_text: str, plan: Plan | None = None) -> CriticReport:
        a = analyze_text(draft_text)
        report = CriticReport()
        issues: list[CriticIssue] = []

        # ---- word count ----
        # Prefer the plan's target if one was supplied (CLI override path).
        target = plan.target_words if plan and getattr(plan, "target_words", None) else \
            self._r.get("genre.length_target_words", 4000)
        tol = self._r.get("genre.length_tolerance_pct", 0.15)
        wc = a.word_count
        deviation = abs(wc - target) / max(1, target)
        wc_score = max(0.0, 1.0 - deviation / max(0.01, tol * 2))
        report.word_count_score = wc_score
        if deviation > tol:
            issues.append(CriticIssue(
                "genre.length_target_words",
                severity=min(1.0, deviation / (tol * 3)),
                note=f"word count {wc} vs target {target} (±{int(tol*100)}%)",
            ))

        # ---- sentence length ----
        target_mean = self._r.get("style.sentence_length_mean", 16)
        avg = a.avg_sentence_words
        sl_score = max(0.0, 1.0 - abs(avg - target_mean) / max(1, target_mean))
        report.sentence_length_score = sl_score
        if abs(avg - target_mean) > 6:
            issues.append(CriticIssue(
                "style.sentence_length_mean",
                severity=min(1.0, abs(avg - target_mean) / (target_mean * 2)),
                note=f"avg sentence length {avg:.1f} vs target {target_mean}",
            ))

        # ---- adverb density ----
        target_density = {
            "none": 0.00, "low": 0.03, "mid": 0.06, "high": 0.10, "extreme": 0.20,
        }.get(self._r.get("voice.adverb_density", "low"), 0.06)
        adverbs = len(re.findall(r"\b\w+ly\b", draft_text, flags=re.IGNORECASE))
        density = adverbs / max(1, wc)
        ad_score = 1.0 - min(1.0, max(0.0, (density - target_density)) / 0.1)
        report.adverb_density_score = ad_score
        if density > target_density * 1.5:
            issues.append(CriticIssue(
                "voice.adverb_density",
                severity=min(1.0, density / 0.1),
                note=f"adverb density {density:.3f} vs target {target_density:.3f}",
            ))

        # ---- motif coverage ----
        if plan and plan.motifs:
            covered = sum(1 for m in plan.motifs if m in a.motifs)
            mc_score = covered / max(1, len(plan.motifs))
        else:
            mc_score = min(1.0, len(a.motifs) / 4)
        report.motif_coverage_score = mc_score
        if mc_score < 0.5 and plan and plan.motifs:
            missing = [m for m in plan.motifs if m not in a.motifs]
            issues.append(CriticIssue(
                "theme.motif_count",
                severity=1.0 - mc_score,
                note=f"missing motifs: {', '.join(missing[:5])}",
            ))

        # ---- theme coverage ----
        primary = self._r.get("theme.primary", "")
        if primary:
            t_score = min(1.0, a.themes.get(primary, 0.0) * 25)
            report.theme_coverage_score = t_score
            if t_score < 0.4:
                issues.append(CriticIssue(
                    "theme.primary",
                    severity=1.0 - t_score,
                    note=f"primary theme '{primary}' barely surfaces in draft",
                ))
        else:
            report.theme_coverage_score = 0.6

        # ---- show vs tell ----
        tokens = re.findall(r"\b\w+\b", draft_text.lower())
        n_tok = max(1, len(tokens))
        tell_count = sum(1 for t in tokens if t in _TELL_VERBS)
        tell_ratio = tell_count / n_tok
        target_show = self._r.get("style.show_vs_tell_ratio", 0.75)
        # tell-heavy if > (1 - target_show) * 0.02 ish — light heuristic
        st_score = max(0.0, 1.0 - tell_ratio * 60)
        report.show_vs_tell_score = st_score
        if st_score < target_show - 0.2:
            issues.append(CriticIssue(
                "style.show_vs_tell_ratio",
                severity=min(1.0, target_show - st_score),
                note=f"too much 'tell' (filter verbs); ratio {tell_ratio:.3f}",
            ))

        # ---- cliché ----
        text_lower = draft_text.lower()
        cliche_hits = sum(text_lower.count(c) for c in _CLICHES)
        cl_score = max(0.0, 1.0 - cliche_hits / 3)
        report.cliche_score = cl_score
        if cliche_hits:
            issues.append(CriticIssue(
                "voice.cliche_filter",
                severity=min(1.0, cliche_hits / 3),
                note=f"{cliche_hits} cliché hits",
            ))

        # ---- consistency: opening/closing image ----
        first_sent = draft_text.strip().split(".")[0]
        last_sent = draft_text.strip().split(".")[-2] if "." in draft_text else draft_text[-180:]
        overlap = self._lexical_overlap(first_sent, last_sent)
        cs_score = min(1.0, overlap * 4)
        report.consistency_score = cs_score
        if cs_score < 0.2:
            issues.append(CriticIssue(
                "structure.closing_image",
                severity=1.0 - cs_score,
                note="closing image doesn't rhyme with the opening",
            ))

        # ---- overall ----
        scores = [
            report.word_count_score,
            report.sentence_length_score,
            report.adverb_density_score,
            report.motif_coverage_score,
            report.theme_coverage_score,
            report.show_vs_tell_score,
            report.cliche_score,
            report.consistency_score,
        ]
        report.overall = sum(scores) / len(scores)
        report.metrics = {
            "word_count": wc,
            "avg_sentence_words": a.avg_sentence_words,
            "adverb_density": density,
            "tell_ratio": tell_ratio,
            "type_token_ratio": a.type_token_ratio,
            "sentiment": a.sentiment,
        }
        issues.sort(key=lambda i: -i.severity)
        report.issues = issues
        return report

    def _lexical_overlap(self, a: str, b: str) -> float:
        ta = set(re.findall(r"\b[a-zA-Z]{4,}\b", a.lower()))
        tb = set(re.findall(r"\b[a-zA-Z]{4,}\b", b.lower()))
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / max(1, min(len(ta), len(tb)))
