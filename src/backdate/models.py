"""Which models exist, what they cost, and whether they can take part in a simulation."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from functools import cache
from pathlib import Path

import yaml

from .clock import AsOf

PROVIDERS = {
    # name: (adapter, base URL, API key variable)
    "anthropic": ("anthropic", None, "ANTHROPIC_API_KEY"),
    "openai": ("openai-responses", None, "OPENAI_API_KEY"),
    "google": ("openai-chat", "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"),
    "xai": ("openai-chat", "https://api.x.ai/v1", "XAI_API_KEY"),
    "deepseek": ("openai-chat", "https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "openrouter": ("openai-chat", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}


@dataclass(frozen=True)
class Model:
    id: str
    provider: str
    label: str = ""
    released: str | None = None         # YYYY-MM-DD
    training_cutoff: str | None = None  # YYYY-MM or YYYY-MM-DD; leave out if the vendor doesn't publish it
    context: int = 200_000
    max_output: int = 64_000
    price: dict = field(default_factory=dict)  # USD per million tokens: input, output, cache_read, cache_write
    thinking: str = "adaptive"          # Anthropic only: adaptive | budget
    effort: str | None = "high"         # None if the model has no such setting
    served_as: tuple[str, ...] = ()     # other names the API may report for this same model
    extra: dict = field(default_factory=dict)  # merged into the request body
    base_url: str | None = None
    api_key_env: str | None = None
    adapter: str | None = None
    note: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> Model:
        known = {f.name for f in fields(cls)}
        if unknown := set(d) - known:
            raise ValueError(f"model {d.get('id')}: unknown fields {sorted(unknown)}")
        d = {k: str(v) if k in ("released", "training_cutoff") and v is not None else v for k, v in d.items()}
        return cls(**{**d, "served_as": tuple(d.get("served_as") or ())})

    @property
    def name(self) -> str:
        return self.label or self.id

    def connection(self) -> tuple[str, str | None, str]:
        adapter, base_url, key_env = PROVIDERS.get(self.provider, (None, None, None))
        adapter, key_env = self.adapter or adapter, self.api_key_env or key_env
        if not adapter or not key_env:
            raise ValueError(f"{self.id}: provider '{self.provider}' is unknown; set adapter, base_url and api_key_env")
        return adapter, self.base_url or base_url, key_env

    def eligibility(self, as_of: AsOf) -> tuple[bool, str]:
        """A model qualifies if its training data ends by the simulated date.

        The release date stands in only when the training cutoff is unknown: nothing after a
        model's release can be in its training data, so that test is stricter but always safe.
        """
        if self.training_cutoff:
            return as_of.allows(self.training_cutoff), f"training data ends {self.training_cutoff}"
        if self.released:
            return as_of.allows(self.released), f"training cutoff unknown; released {self.released}"
        return False, "neither training cutoff nor release date is known"

    def cost(self, usage: dict) -> float:
        p = self.price
        if (tier := p.get("above")) and usage.get("prompt", 0) > tier["tokens"]:
            p = {**p, **tier}
        if not p:
            return 0.0
        rate = {"input": p["input"], "output": p["output"], "cache_read": p.get("cache_read", p["input"]),
                "cache_write": p.get("cache_write", p["input"])}
        return sum(usage.get(k, 0) * r for k, r in rate.items()) / 1e6


@cache
def registry() -> dict[str, Model]:
    rows = yaml.safe_load((Path(__file__).parent / "models.yaml").read_text())
    return {r["id"]: Model.from_dict(r) for r in rows}


def resolve(entry: str | dict) -> Model:
    """An experiment may name a registered model, override some of its fields, or define a new one."""
    if isinstance(entry, str):
        entry = {"id": entry}
    base = registry().get(entry["id"])
    if base:
        merged = {f.name: getattr(base, f.name) for f in fields(base)} | entry
        return Model.from_dict(merged)
    if "provider" not in entry:
        raise ValueError(f"unknown model '{entry['id']}'. Add provider and training_cutoff or released, or pick from: "
                         + ", ".join(registry()))
    return Model.from_dict(entry)


