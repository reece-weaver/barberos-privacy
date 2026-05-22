"""LLM abstraction.

The engine works offline using `MockModel`. If `ANTHROPIC_API_KEY` is set in
the environment and `anthropic` is installed, `get_default_model` returns an
`AnthropicModel` backed by Claude with prompt caching enabled so iterative
drafting stays cheap.
"""
from __future__ import annotations

import os
import textwrap
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class CompletionRequest:
    system: str = ""
    messages: list[Message] = field(default_factory=list)
    max_tokens: int = 2000
    temperature: float = 0.8
    cache_system: bool = True
    cache_messages: list[bool] | None = None


class LanguageModel(Protocol):
    name: str

    def complete(self, request: CompletionRequest) -> str: ...


class MockModel:
    """Deterministic offline model. Returns a templated, parameter-aware draft.

    Not a literary engine — but it is a working stand-in so the rest of the
    pipeline (planner, critic, profile diff) is testable without network.
    """

    name = "mock"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def complete(self, request: CompletionRequest) -> str:
        last_user = next(
            (m.content for m in reversed(request.messages) if m.role == "user"), ""
        )
        sys = request.system or ""
        marker = "[mock:" + str(self.seed) + "]"
        return textwrap.dedent(
            f"""
            {marker}
            {sys.splitlines()[0] if sys else ''}
            {last_user[:600]}
            """
        ).strip()


class AnthropicModel:
    """Claude-backed model with prompt caching. Requires `anthropic` package."""

    name = "claude-opus-4-7"

    def __init__(self, model: str = "claude-opus-4-7", api_key: str | None = None):
        try:
            import anthropic  # type: ignore
        except ImportError as ex:
            raise RuntimeError(
                "`anthropic` package not installed. `pip install anthropic` "
                "to enable Claude-backed drafting."
            ) from ex
        self._client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY"))
        self.model = model
        self.name = model

    def complete(self, request: CompletionRequest) -> str:
        system_blocks: list[Any] = []
        if request.system:
            system_blocks.append(
                {
                    "type": "text",
                    "text": request.system,
                    "cache_control": {"type": "ephemeral"} if request.cache_system else None,
                }
            )
            system_blocks = [
                {k: v for k, v in b.items() if v is not None} for b in system_blocks
            ]

        messages: list[dict[str, Any]] = []
        cache_flags = request.cache_messages or [False] * len(request.messages)
        for msg, do_cache in zip(request.messages, cache_flags):
            content: list[dict[str, Any]] = [{"type": "text", "text": msg.content}]
            if do_cache:
                content[0]["cache_control"] = {"type": "ephemeral"}
            messages.append({"role": msg.role, "content": content})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "messages": messages,
        }
        if system_blocks:
            kwargs["system"] = system_blocks

        resp = self._client.messages.create(**kwargs)
        parts: list[str] = []
        for block in resp.content:
            text = getattr(block, "text", None)
            if text:
                parts.append(text)
        return "".join(parts).strip()


def get_default_model() -> LanguageModel:
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return AnthropicModel()
        except RuntimeError:
            pass
    return MockModel()
