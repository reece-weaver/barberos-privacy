"""Drafter: walks the plan, calls the LLM for each beat, stitches the draft.

Uses prompt caching where available: the system prompt and the plan summary
are flagged for ephemeral caching, so per-beat calls only re-pay for the
beat-specific delta.
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import Optional

from ..parameters.profiles import Profile
from .llm import CompletionRequest, LanguageModel, Message, get_default_model
from .planner import Beat, Plan
from .stylist import Stylist


@dataclass
class DraftResult:
    plan: Plan
    profile_name: str
    text: str
    beats: list[tuple[Beat, str]] = field(default_factory=list)
    model: str = ""
    style_notes: list[str] = field(default_factory=list)
    word_count: int = 0


class Drafter:
    def __init__(self, profile: Profile, model: Optional[LanguageModel] = None):
        self.profile = profile
        self.model = model or get_default_model()
        self.stylist = Stylist(profile)

    def draft(self, plan: Plan) -> DraftResult:
        system = self.stylist.system_prompt()
        plan_summary = self._plan_summary(plan)

        beat_texts: list[tuple[Beat, str]] = []
        running_recap: list[str] = []

        for beat in plan.beats:
            user = self._beat_prompt(plan, beat, running_recap, plan_summary)
            req = CompletionRequest(
                system=system,
                messages=[Message(role="user", content=user)],
                max_tokens=min(2400, max(300, beat.target_words * 3)),
                temperature=0.85,
                cache_system=True,
                cache_messages=[False],
            )
            text = self.model.complete(req).strip()
            beat_texts.append((beat, text))
            running_recap.append(self._recap_line(beat, text))

        stitched = self._stitch(beat_texts)
        polished, style_report = self.stylist.enforce(stitched)
        wc = len(polished.split())
        return DraftResult(
            plan=plan,
            profile_name=self.profile.name,
            text=polished,
            beats=beat_texts,
            model=self.model.name,
            style_notes=style_report.notes,
            word_count=wc,
        )

    # ---- internals -------------------------------------------------------
    def _plan_summary(self, plan: Plan) -> str:
        lines = [
            f"Premise: {plan.premise}",
            f"Target words: {plan.target_words}",
            f"Shape: {plan.notes.get('shape', '')}",
            f"POV: {plan.notes.get('pov', '')}, tense {plan.notes.get('tense', '')}.",
            f"Motifs: {', '.join(plan.motifs[:6]) or 'none picked yet'}.",
            f"Recurring image bank: {'; '.join(plan.images[:4]) or 'pending'}.",
            f"Story question(s): {' / '.join(plan.questions)}.",
            f"Promises: {' / '.join(plan.promises)}.",
        ]
        return "\n".join(lines)

    def _beat_prompt(
        self,
        plan: Plan,
        beat: Beat,
        recap: list[str],
        plan_summary: str,
    ) -> str:
        recap_block = "\n".join(f"  - {r}" for r in recap[-6:]) or "  - (story has not begun)"
        seeds = "\n".join(f"  • {s}" for s in beat.knowledge_seeds[:4]) or "  • (no knowledge seeds)"
        block = textwrap.dedent(
            f"""
            STORY PLAN
            {plan_summary}

            STORY SO FAR (last beats)
            {recap_block}

            CURRENT BEAT
            label:        {beat.label}
            position:     {beat.position:.2f}
            target words: {beat.target_words}
            goal:         {beat.goal}
            conflict:     {beat.conflict}
            mood:         {beat.mood}
            cadence:      {beat.cadence}
            interiority:  {beat.interiority_depth}
            pace:         {beat.pace}
            image seed:   {beat.image_seed}

            KNOWLEDGE SEEDS (use sparingly, never quote verbatim)
            {seeds}

            Write THIS BEAT only. Do not summarize the plan, do not write a heading.
            Open with a concrete sensory line. Keep the cadence above. Refuse to explain.
            """
        ).strip()
        return block

    def _recap_line(self, beat: Beat, text: str) -> str:
        first_line = next((s for s in text.splitlines() if s.strip()), "")
        last_words = " ".join(text.split()[-12:])
        return f"[{beat.label}] {first_line[:80]} … {last_words}"

    def _stitch(self, beats: list[tuple[Beat, str]]) -> str:
        out: list[str] = []
        for i, (beat, text) in enumerate(beats):
            if i > 0:
                out.append("\n\n* * *\n\n")
            out.append(text.strip())
        return "".join(out).strip() + "\n"
