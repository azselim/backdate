"""OpenAI's Responses API, and the Chat Completions dialect most other vendors speak."""

from __future__ import annotations

from dataclasses import dataclass

from openai import OpenAI

from . import Conversation, ToolCall, Turn, parse_args


@dataclass
class _OpenAIConversation(Conversation):
    key: str = ""
    base_url: str | None = None

    def __post_init__(self):
        self.client = OpenAI(api_key=self.key, base_url=self.base_url, max_retries=8, timeout=1800)


class ResponsesConversation(_OpenAIConversation):
    def user(self, text):
        self.history.append({"role": "user", "content": text})

    def results(self, results, note=""):
        self.history += [{"type": "function_call_output", "call_id": c.id, "output": text} for c, text, _ in results]
        if note:
            self.user(note)

    def _request(self) -> dict:
        m = self.model
        reasoning = {"summary": "auto"} | ({"effort": m.effort} if m.effort else {})
        return {
            "model": m.id, "instructions": self.system, "input": self.history, "reasoning": reasoning,
            "tools": self.toolset.schemas("openai-responses"), "max_output_tokens": min(m.max_output, 64_000),
            # Nothing is kept server-side; reasoning comes back encrypted and is replayed from here.
            "store": False, "include": ["reasoning.encrypted_content"],
        } | m.extra

    def step(self):
        with self.client.responses.stream(**self._request()) as stream:
            r = stream.get_final_response()
        self.history += [item.model_dump(exclude_none=True, exclude={"status", "parsed_arguments"}) for item in r.output]
        text, reasoning, calls, refused = [], [], [], False
        cut = r.status == "incomplete"
        for item in r.output:
            if item.type == "message":
                for part in item.content:
                    refused |= part.type == "refusal"
                    text.append(part.text if part.type == "output_text" else part.refusal)
            elif item.type == "reasoning":
                reasoning += [s.text for s in item.summary]
            elif item.type == "function_call":
                args, error = parse_args(item.arguments)
                calls.append(ToolCall(item.call_id, item.name, args, error))
        u = r.usage
        cached = u.input_tokens_details.cached_tokens if u.input_tokens_details else 0
        usage = {"input": u.input_tokens - cached, "cache_read": cached, "cache_write": 0,
                 "output": u.output_tokens, "prompt": u.input_tokens}
        stop = "tools" if calls else "refusal" if refused else "length" if cut else "end"
        return Turn("\n".join(text), "\n".join(reasoning), calls, usage, stop, r.model)


class ChatConversation(_OpenAIConversation):
    def user(self, text):
        self.history.append({"role": "user", "content": text})

    def results(self, results, note=""):
        self.history += [{"role": "tool", "tool_call_id": c.id, "content": text} for c, text, _ in results]
        if note:
            self.user(note)

    def _request(self) -> dict:
        m = self.model
        request = {
            "model": m.id, "messages": [{"role": "system", "content": self.system}, *self.history],
            "tools": self.toolset.schemas("openai"), "max_tokens": min(m.max_output, 64_000),
        }
        if m.effort:
            request["reasoning_effort"] = m.effort
        if m.extra:
            request["extra_body"] = m.extra
        return request

    def step(self):
        r = self.client.chat.completions.create(**self._request())
        if not r.choices:
            raise RuntimeError(f"{self.model.id}: empty response {getattr(r, 'error', '')}")
        choice, message = r.choices[0], r.choices[0].message
        # Vendors hang what they need back on extra fields (reasoning_content, reasoning_details,
        # thought signatures), so the message is replayed exactly as received.
        raw = message.model_dump(exclude_none=True, exclude={"annotations", "audio", "function_call", "refusal"})
        self.history.append({"content": "", **raw})
        calls = []
        for c in message.tool_calls or []:
            args, error = parse_args(c.function.arguments)
            calls.append(ToolCall(c.id, c.function.name, args, error))
        reasoning = getattr(message, "reasoning_content", None) or getattr(message, "reasoning", None) or ""
        u = r.usage
        cached = (u.prompt_tokens_details.cached_tokens or 0) if u and u.prompt_tokens_details else 0
        usage = {"input": u.prompt_tokens - cached, "cache_read": cached, "cache_write": 0,
                 "output": u.completion_tokens, "prompt": u.prompt_tokens} if u else {"prompt": 0}
        refused = bool(message.refusal) or choice.finish_reason == "content_filter"
        stop = "tools" if calls else "refusal" if refused else "length" if choice.finish_reason == "length" else "end"
        return Turn(message.content or message.refusal or "", reasoning, calls, usage, stop, r.model)
