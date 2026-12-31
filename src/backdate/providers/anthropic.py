"""Claude, through the Anthropic SDK's Messages API."""

from __future__ import annotations

from dataclasses import dataclass, field

import anthropic

from . import Conversation, ToolCall, Turn

_STOP = {"tool_use": "tools", "max_tokens": "length", "model_context_window_exceeded": "length", "refusal": "refusal"}


@dataclass
class AnthropicConversation(Conversation):
    client: anthropic.Anthropic = field(default_factory=lambda: anthropic.Anthropic(max_retries=8, timeout=1800))

    def user(self, text):
        self.history.append({"role": "user", "content": text})

    def results(self, results, note=""):
        content: list[dict] = [
            {"type": "tool_result", "tool_use_id": call.id, "content": text, "is_error": is_error}
            for call, text, is_error in results
        ]
        if note:
            content.append({"type": "text", "text": note})
        self.history.append({"role": "user", "content": content})

    def _request(self) -> dict:
        m = self.model
        max_tokens = min(m.max_output, 64_000)
        request: dict = {
            "model": m.id, "max_tokens": max_tokens, "system": self.system, "messages": self.history,
            "tools": self.toolset.schemas("anthropic"), "cache_control": {"type": "ephemeral"},
        }
        # Server-side refusal fallbacks are deliberately not enabled: they would let a different
        # model answer under this one's name.
        if m.thinking == "budget":
            request["thinking"] = {"type": "enabled", "budget_tokens": max_tokens // 2}
        else:
            request["thinking"] = {"type": "adaptive", "display": "summarized"}
        if m.effort:
            request["output_config"] = {"effort": m.effort}
        return {**request, **m.extra}

    def step(self):
        with self.client.messages.stream(**self._request()) as stream:
            r = stream.get_final_message()
        if r.content:  # an empty assistant message would be rejected on the next request
            self.history.append({"role": "assistant", "content": r.content})
        u = r.usage
        usage = {"input": u.input_tokens, "cache_read": u.cache_read_input_tokens or 0,
                 "cache_write": u.cache_creation_input_tokens or 0, "output": u.output_tokens}
        usage["prompt"] = usage["input"] + usage["cache_read"] + usage["cache_write"]
        stop = _STOP.get(r.stop_reason or "", "end")
        calls = []
        for b in r.content:
            if b.type == "tool_use":
                cut = "The call was cut off by the output limit, so nothing was run. Send it again, more briefly."
                calls.append(ToolCall(b.id, b.name, dict(b.input), cut if stop == "length" else ""))
        return Turn(
            text="\n".join(b.text for b in r.content if b.type == "text"),
            reasoning="\n".join(b.thinking for b in r.content if b.type == "thinking" and b.thinking),
            calls=calls, usage=usage, stop=stop, served_model=r.model,
        )
