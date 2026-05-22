"""Profiles: named bundles of parameter values.

A profile is a partial assignment over the 800+ parameters. Parameters not set
fall back to defaults from the catalogue. Profiles can be merged so an author
profile can be combined with a piece-level profile (e.g. Carverian + 'cold
weather' + 'first-person').
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .catalogue import PARAMETERS, by_id
from .schema import ParameterValue


@dataclass
class Profile:
    name: str = "unnamed"
    description: str = ""
    values: dict[str, ParameterValue] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)

    def set(self, parameter_id: str, value: Any, source: str = "user", note: str = "") -> None:
        param = by_id(parameter_id)
        if not param.validate(value):
            raise ValueError(
                f"{parameter_id}: value {value!r} fails validation "
                f"(type={param.value_type}, domain={param.domain})"
            )
        self.values[parameter_id] = ParameterValue(
            parameter_id=parameter_id, value=value, source=source, note=note
        )

    def get(self, parameter_id: str) -> Any:
        if parameter_id in self.values:
            return self.values[parameter_id].value
        return by_id(parameter_id).default

    def resolved(self) -> dict[str, Any]:
        """Return a flat dict of every parameter id to its resolved value."""
        out: dict[str, Any] = {}
        for p in PARAMETERS:
            out[p.id] = self.get(p.id)
        return out

    def categories_touched(self) -> list[str]:
        cats: set[str] = set()
        for pid in self.values:
            cats.add(by_id(pid).category)
        return sorted(cats)

    def coverage_pct(self) -> float:
        return 100.0 * len(self.values) / max(1, len(PARAMETERS))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "values": {pid: pv.value for pid, pv in self.values.items()},
            "notes": dict(self.notes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Profile":
        p = cls(name=data.get("name", "unnamed"), description=data.get("description", ""))
        for pid, value in (data.get("values") or {}).items():
            try:
                p.set(pid, value, source="profile")
            except KeyError:
                # Unknown parameter — skip with a note rather than crash.
                p.notes[pid] = f"unknown parameter: ignored"
            except ValueError as ex:
                p.notes[pid] = str(ex)
        p.notes.update(data.get("notes", {}))
        return p


def load_profile(path: str | Path) -> Profile:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return Profile.from_dict(raw)


def save_profile(profile: Profile, path: str | Path) -> None:
    Path(path).write_text(json.dumps(profile.to_dict(), indent=2), encoding="utf-8")


def merge_profiles(*profiles: Profile, name: str | None = None) -> Profile:
    """Merge profiles left-to-right: later profiles override earlier ones."""
    out = Profile(name=name or "+".join(p.name for p in profiles))
    for p in profiles:
        for pid, pv in p.values.items():
            out.values[pid] = ParameterValue(
                parameter_id=pid, value=pv.value, source="profile", note=pv.note
            )
        out.notes.update(p.notes)
        if p.description:
            out.description = (out.description + " | " + p.description).strip(" |")
    return out


def diff_profiles(a: Profile, b: Profile) -> list[tuple[str, Any, Any]]:
    """Return [(parameter_id, value_in_a, value_in_b)] for every disagreement."""
    diffs: list[tuple[str, Any, Any]] = []
    keys = sorted(set(a.values.keys()) | set(b.values.keys()))
    for k in keys:
        va = a.values[k].value if k in a.values else by_id(k).default
        vb = b.values[k].value if k in b.values else by_id(k).default
        if va != vb:
            diffs.append((k, va, vb))
    return diffs


def parameters_in_profile(profile: Profile) -> Iterable[str]:
    return profile.values.keys()
