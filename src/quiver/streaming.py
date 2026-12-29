"""Reading an upstream's streamed answer back into one complete message.

The proxy always streams from the upstream, even when the client asked for a plain JSON
answer: streaming is what lets it notice a slow first byte or a runaway generation and stop
it, instead of waiting for (and paying for) the whole output cap. The accumulators rebuild the
exact message the non-streaming endpoint would have returned.
"""

from __future__ import annotations

import json
from typing import Any


class StreamError(Exception):
    """The upstream sent an error event in the middle of a stream."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.message = message


class SSEParser:
    """Incremental Server-Sent Events parser: feed bytes, get (event, data) pairs."""

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, chunk: bytes | str) -> list[tuple[str, str]]:
        self._buf += chunk.decode("utf-8", errors="replace") if isinstance(chunk, bytes) else chunk
        self._buf = self._buf.replace("\r\n", "\n")
        out = []
        while "\n\n" in self._buf:
            raw, self._buf = self._buf.split("\n\n", 1)
            event, data = "message", []
            for line in raw.split("\n"):
                if line.startswith(":"):
                    continue
                field, _, value = line.partition(":")
                value = value.removeprefix(" ")
                if field == "event":
                    event = value
                elif field == "data":
                    data.append(value)
            if data:
                out.append((event, "\n".join(data)))
        return out


class AnthropicAccumulator:
    """Anthropic ``/v1/messages`` stream events -> the complete message."""

    def __init__(self) -> None:
        self.message: dict[str, Any] = {}
        self.blocks: dict[int, dict[str, Any]] = {}
        self._json: dict[int, str] = {}
        self._closed: set[int] = set()
        self.done = False

    def feed(self, event: str, data: str) -> str:
        """Apply one event; returns the generated text it carried (for the loop detector)."""
        try:
            d = json.loads(data)
        except ValueError:
            return ""
        t = d.get("type", event)
        if t == "error":
            err = d.get("error") or {}
            raise StreamError(err.get("type", "error"), err.get("message", ""))
        if t == "message_start":
            self.message = dict(d.get("message") or {})
        elif t == "content_block_start":
            self.blocks[d["index"]] = dict(d.get("content_block") or {})
        elif t == "content_block_delta":
            b = self.blocks.setdefault(d["index"], {})
            delta = d.get("delta") or {}
            dt = delta.get("type")
            if dt == "text_delta":
                b["text"] = b.get("text", "") + delta.get("text", "")
                return delta.get("text", "")
            if dt == "input_json_delta":
                self._json[d["index"]] = self._json.get(d["index"], "") + delta.get("partial_json", "")
                return delta.get("partial_json", "")
            if dt == "thinking_delta":
                b["thinking"] = b.get("thinking", "") + delta.get("thinking", "")
                return delta.get("thinking", "")
            if dt == "signature_delta":
                b["signature"] = b.get("signature", "") + delta.get("signature", "")
            if dt == "citations_delta":
                b.setdefault("citations", []).append(delta.get("citation"))
        elif t == "content_block_stop":
            self._closed.add(d["index"])
        elif t == "message_delta":
            for k, v in (d.get("delta") or {}).items():
                self.message[k] = v
            if d.get("usage"):
                self.message["usage"] = {**(self.message.get("usage") or {}), **d["usage"]}
        elif t == "message_stop":
            self.done = True
        return ""

    def result(self, partial: bool = False) -> dict[str, Any]:
        """The message so far. ``partial``: drop blocks that were cut off mid-way and could not
        be used (a tool call with half its arguments)."""
        content = []
        for i in sorted(self.blocks):
            b = dict(self.blocks[i])
            if b.get("type") in ("tool_use", "server_tool_use"):
                raw = self._json.get(i, "")
                try:
                    b["input"] = json.loads(raw) if raw else (b.get("input") or {})
                except ValueError:
                    if partial:
                        continue
                    b["input"] = {}
                if partial and i not in self._closed:
                    continue
            content.append(b)
        return {**self.message, "content": content}


class OpenAIAccumulator:
    """OpenAI ``/chat/completions`` stream chunks -> the complete chat completion."""

    def __init__(self) -> None:
        self.head: dict[str, Any] = {}
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.calls: dict[int, dict[str, Any]] = {}
        self.finish: str | None = None
        self.usage: dict[str, Any] | None = None
        self.done = False

    def feed(self, event: str, data: str) -> str:
        if data.strip() == "[DONE]":
            self.done = True
            return ""
        try:
            d = json.loads(data)
        except ValueError:
            return ""
        if d.get("error"):
            err = d["error"] if isinstance(d["error"], dict) else {"message": str(d["error"])}
            raise StreamError(str(err.get("type") or err.get("code") or "error"), str(err.get("message", "")))
        for k in ("id", "created", "model", "system_fingerprint"):
            if k in d and k not in self.head:
                self.head[k] = d[k]
        if d.get("usage"):
            self.usage = d["usage"]
        text = ""
        for ch in d.get("choices") or []:
            delta = ch.get("delta") or {}
            if delta.get("content"):
                self.content.append(delta["content"])
                text += delta["content"]
            if delta.get("reasoning_content"):
                self.reasoning.append(delta["reasoning_content"])
                text += delta["reasoning_content"]
            for tc in delta.get("tool_calls") or []:
                slot = self.calls.setdefault(tc.get("index", 0), {"id": "", "type": "function",
                                                                  "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                f = tc.get("function") or {}
                if f.get("name"):
                    slot["function"]["name"] += f["name"]
                if f.get("arguments"):
                    slot["function"]["arguments"] += f["arguments"]
                    text += f["arguments"]
            if ch.get("finish_reason"):
                self.finish = ch["finish_reason"]
        return text

    def result(self, partial: bool = False) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": "".join(self.content) or None}
        if self.reasoning:
            msg["reasoning_content"] = "".join(self.reasoning)
        calls = []
        for i in sorted(self.calls):
            c = self.calls[i]
            if partial:
                try:
                    json.loads(c["function"]["arguments"] or "{}")
                except ValueError:
                    continue  # cut off mid-arguments: not a usable call
            calls.append(c)
        if calls:
            msg["tool_calls"] = calls
        out = {**self.head, "object": "chat.completion",
               "choices": [{"index": 0, "message": msg, "finish_reason": self.finish}]}
        if self.usage:
            out["usage"] = self.usage
        return out


def accumulator(shape: str):
    return AnthropicAccumulator() if shape == "anthropic" else OpenAIAccumulator()
