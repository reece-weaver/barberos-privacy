"""Schema for craft parameters.

Each parameter is a named lever the engine can read or set. Values can be
booleans, numbers in a range, picks from an enum, free text, or short lists.
Parameters carry tags and 'related' ids that form a connection graph used by
the planner and critic to keep choices coherent.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence


VALID_TYPES = {"bool", "int", "float", "enum", "string", "list", "range"}


@dataclass(frozen=True)
class Parameter:
    id: str
    category: str
    subcategory: str
    value_type: str
    domain: Any
    default: Any
    description: str
    related: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.value_type not in VALID_TYPES:
            raise ValueError(f"{self.id}: unknown value_type {self.value_type!r}")
        if "." not in self.id:
            raise ValueError(f"{self.id}: parameter id must be dotted (category.name)")

    def validate(self, value: Any) -> bool:
        t = self.value_type
        if t == "bool":
            return isinstance(value, bool)
        if t == "int":
            lo, hi = self.domain
            return isinstance(value, int) and lo <= value <= hi
        if t == "float":
            lo, hi = self.domain
            return isinstance(value, (int, float)) and lo <= float(value) <= hi
        if t == "enum":
            return value in self.domain
        if t == "range":
            return (
                isinstance(value, (tuple, list))
                and len(value) == 2
                and value[0] <= value[1]
            )
        if t == "list":
            if not isinstance(value, (list, tuple)):
                return False
            if self.domain:
                return all(v in self.domain for v in value)
            return True
        if t == "string":
            return isinstance(value, str)
        return False


@dataclass
class ParameterValue:
    """A bound value for a parameter inside a profile."""
    parameter_id: str
    value: Any
    source: str = "user"  # "user" | "profile" | "default" | "inferred"
    note: str = ""


def make_parameters(rows: Iterable[Sequence[Any]]) -> list[Parameter]:
    """Build Parameter objects from a compact row form.

    Row form: (id, category, subcategory, vtype, domain, default, description)
    or with an 8th 'related' element. Tuples for domain are converted into
    immutable tuples so Parameter instances stay hashable.
    """
    out: list[Parameter] = []
    seen: set[str] = set()
    for row in rows:
        if len(row) == 7:
            pid, cat, sub, vtype, domain, default, desc = row
            related: tuple[str, ...] = ()
        elif len(row) == 8:
            pid, cat, sub, vtype, domain, default, desc, related = row
            related = tuple(related)
        else:
            raise ValueError(f"bad row length {len(row)}: {row!r}")
        if pid in seen:
            raise ValueError(f"duplicate parameter id: {pid}")
        seen.add(pid)
        if isinstance(domain, list):
            domain = tuple(domain)
        out.append(
            Parameter(
                id=pid,
                category=cat,
                subcategory=sub,
                value_type=vtype,
                domain=domain,
                default=default,
                description=desc,
                related=related,
            )
        )
    return out
