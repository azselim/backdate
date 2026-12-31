"""One small interface over every model API: an append-only conversation with tools."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from ..models import Model
from ..tools import Toolset


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict | None
    error: str = ""  # set when the arguments could not be parsed


@dataclass
class Turn:
    text: str
    reasoning: str
    calls: list[ToolCall]
    usage: dict  # input, cache_read, cache_write, output, and prompt = total prompt tokens
    stop: str    # end | tools | length | refusal
    served_model: str = ""


class ModelRefused(Exception):
    pass


@dataclass
class Conversation:
    """Subclasses only ever append to their history.

    Several APIs tie reasoning to the exact conversation that produced it, and prompt caches are
    prefix matches, so editing earlier turns would lose reasoning, cost more, or be rejected.
    """

    model: Model
    system: str
    toolset: Toolset
    history: list = field(default_factory=list)

    def user(self, text: str) -> None:
        raise NotImplementedError

    def results(self, results: list[tuple[ToolCall, str, bool]], note: str = "") -> None:
        """Answer every call of the last turn, optionally with a message from the user appended."""
        raise NotImplementedError

    def step(self) -> Turn:
        raise NotImplementedError


def parse_args(raw: str) -> tuple[dict | None, str]:
    try:
        args = json.loads(raw or "{}")
    except ValueError:
        return None, "The tool arguments were not valid JSON, so nothing was run. Send the call again."
    return (args, "") if isinstance(args, dict) else (None, "Tool arguments must be a JSON object.")


def start(model: Model, system: str, toolset: Toolset) -> Conversation:
    adapter, base_url, key_env = model.connection()
    if adapter == "anthropic":
        from .anthropic import AnthropicConversation

        return AnthropicConversation(model, system, toolset)
    key = os.environ.get(key_env)
    if not key:
        raise RuntimeError(f"{model.id} needs {key_env}")
    if adapter == "openai-responses":
        from .openai import ResponsesConversation as Adapter
    elif adapter == "openai-chat":
        from .openai import ChatConversation as Adapter
    else:
        raise ValueError(f"{model.id}: unknown adapter '{adapter}'")
    return Adapter(model, system, toolset, key=key, base_url=base_url)
