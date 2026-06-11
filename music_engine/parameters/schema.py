"""Parameter schema and registry.

A Parameter is one named, weighted musical decision lever. Parameters are
generated programmatically in structured families (see families.py); each
family encodes one body of music-theory research (see research.py for the
provenance of every family's weighting scheme).

Weights are floats in [0, 1]. The registry never mutates base weights:
modulation (per source / per prompt) happens in an overlay (weighting.py),
so a single registry can serve many concurrent generation jobs.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Parameter:
    pid: str            # unique id, e.g. "harmony.transition.jazz.ii7->V7"
    family: str         # family key, e.g. "harmony.transition.genre"
    weight: float       # base weight in [0, 1]
    dims: tuple = ()    # the coordinates that generated this parameter
    note: str = ""      # optional human-readable gloss


def band_of(weight: float) -> str:
    """Classify a weight into the low / mid / high band used by generation."""
    if weight < 1 / 3:
        return "low"
    if weight < 2 / 3:
        return "mid"
    return "high"


@dataclass
class Registry:
    params: dict[str, Parameter] = field(default_factory=dict)
    families: dict[str, list[str]] = field(default_factory=dict)

    def add(self, pid: str, family: str, weight: float, dims: tuple = (), note: str = "") -> None:
        weight = min(1.0, max(0.0, weight))
        if pid in self.params:
            raise ValueError(f"duplicate parameter id: {pid}")
        self.params[pid] = Parameter(pid, family, weight, dims, note)
        self.families.setdefault(family, []).append(pid)

    def weight(self, pid: str, default: float = 0.0) -> float:
        p = self.params.get(pid)
        return p.weight if p else default

    def family_items(self, family: str) -> list[Parameter]:
        return [self.params[pid] for pid in self.families.get(family, [])]

    def __len__(self) -> int:
        return len(self.params)

    def family_counts(self) -> dict[str, int]:
        return {fam: len(pids) for fam, pids in sorted(self.families.items())}
