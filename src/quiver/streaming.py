"""Reading an upstream's streamed answer back into one complete message.

The proxy always streams from the upstream, even when the client asked for a plain JSON
answer: streaming is what lets it notice a slow first byte or a runaway generation and stop
it, instead of waiting for (and paying for) the whole output cap. The accumulators rebuild the
exact message the non-streaming endpoint would have returned.
"""

from __future__ import annotations

import codecs
import inspect
import json
from collections.abc import Awaitable, Callable
from typing import Any


class StreamError(Exception):
    """The upstream sent an error event in the middle of a stream."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(f"{kind}: {message}")
        self.kind = kind
        self.message = message


class SSEParser:
    """Incremental Server-Sent Events parser: feed bytes, get (event, data) pairs.

    Network chunks do not respect character boundaries, so bytes go through one incremental
    UTF-8 decoder for the whole stream: a character split across two chunks is decoded once
    both halves are in, never replaced. An event still incomplete when the stream ends is
    dropped, as the SSE spec says.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def feed(self, chunk: bytes | str) -> list[tuple[str, str]]:
        self._buf += self._decoder.decode(chunk) if isinstance(chunk, bytes) else chunk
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

    def block(self, i: int, partial: bool = False) -> dict[str, Any] | None:
        """Block ``i`` as accumulated so far, a tool call's input parsed. ``partial``: None for a
        block cut off mid-way that could not be used (a tool call with half its arguments)."""
        b = dict(self.blocks[i])
        if b.get("type") in ("tool_use", "server_tool_use"):
            raw = self._json.get(i, "")
            try:
                b["input"] = json.loads(raw) if raw else (b.get("input") or {})
            except ValueError:
                if partial:
                    return None
                b["input"] = {}
            if partial and i not in self._closed:
                return None
        return b

    def result(self, partial: bool = False, override: dict[int, dict[str, Any]] | None = None) -> dict[str, Any]:
        """The message so far. ``partial``: drop blocks that were cut off mid-way and could not
        be used. ``override``: blocks to use as given in place of what was accumulated at those
        indices."""
        content = []
        for i in sorted(self.blocks):
            b = override[i] if override and i in override else self.block(i, partial)
            if b is not None:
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

    def result(self, partial: bool = False, override: dict[int, dict[str, Any]] | None = None) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": "".join(self.content) or None}
        if self.reasoning:
            msg["reasoning_content"] = "".join(self.reasoning)
        calls = []
        for i in sorted(self.calls):
            if override and i in override:
                calls.append(override[i])
                continue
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


# ---------------------------------------------------------------- complete message -> events

def message_events(shape: str, msg: dict[str, Any], include_usage: bool = True) -> list[tuple[str, str]]:
    """The stream events (event name, data) that carry a complete message, in the upstream's own
    wire format: for an upstream that answered with plain JSON although asked to stream, and
    for turning a complete answer into a stream for a client."""
    out: list[tuple[str, str]] = []
    if shape == "anthropic":
        def ev(d: dict[str, Any]) -> None:
            out.append((d["type"], json.dumps(d, ensure_ascii=False)))

        ev({"type": "message_start", "message": {**{k: v for k, v in msg.items() if k != "content"}, "content": []}})
        for i, block in enumerate(msg.get("content") or []):
            t = block.get("type")
            if t == "text":
                head, delta = {**block, "text": ""}, {"type": "text_delta", "text": block.get("text", "")}
            elif t in ("tool_use", "server_tool_use"):
                head = {**block, "input": {}}
                delta = {"type": "input_json_delta", "partial_json": json.dumps(block.get("input") or {})}
            elif t == "thinking":
                head = {k: v for k, v in block.items() if k != "signature"} | {"thinking": ""}
                delta = {"type": "thinking_delta", "thinking": block.get("thinking", "")}
            else:
                head, delta = block, None
            ev({"type": "content_block_start", "index": i, "content_block": head})
            if delta is not None and (delta.get("text") or delta.get("thinking") or delta.get("partial_json")):
                ev({"type": "content_block_delta", "index": i, "delta": delta})
            if t == "thinking" and block.get("signature"):
                ev({"type": "content_block_delta", "index": i,
                    "delta": {"type": "signature_delta", "signature": block["signature"]}})
            ev({"type": "content_block_stop", "index": i})
        md: dict[str, Any] = {"type": "message_delta", "delta": {"stop_reason": msg.get("stop_reason"),
                                                              "stop_sequence": msg.get("stop_sequence")}}
        if msg.get("usage"):
            md["usage"] = msg["usage"]
        ev(md)
        ev({"type": "message_stop"})
        return out
    base = {k: msg[k] for k in ("id", "created", "model", "system_fingerprint") if k in msg}
    base["object"] = "chat.completion.chunk"
    choice = (msg.get("choices") or [{}])[0]
    m = choice.get("message") or {}

    def chunk(delta: dict[str, Any], finish: str | None = None) -> None:
        out.append(("message", json.dumps({**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]},
                                          ensure_ascii=False)))

    chunk({"role": "assistant", "content": ""})
    if m.get("reasoning_content"):
        chunk({"reasoning_content": m["reasoning_content"]})
    if m.get("content"):
        chunk({"content": m["content"]})
    for i, tc in enumerate(m.get("tool_calls") or []):
        chunk({"tool_calls": [{"index": i, "id": tc.get("id"), "type": "function",
                               "function": tc.get("function") or {}}]})
    chunk({}, choice.get("finish_reason") or "stop")
    if include_usage and msg.get("usage"):
        out.append(("message", json.dumps({**base, "choices": [], "usage": msg["usage"]}, ensure_ascii=False)))
    out.append(("message", "[DONE]"))
    return out


def sse_text(event: str, data: str, named: bool = True) -> str:
    """One Server-Sent Event as text (``named``: with an ``event:`` line, as Anthropic sends)."""
    return (f"event: {event}\ndata: {data}\n\n") if named else f"data: {data}\n\n"


# ---------------------------------------------------------------- live relay to the client

Emit = Callable[[str], Awaitable[None]]
# Called when a tool call has arrived in full, with the call as the upstream produced it (the
# callee may fix its id in place). Returns (or, when a coroutine function, resolves to) the
# call to hand the client, or None to keep it.
Decide = Callable[[dict[str, Any]], Any]


async def _decided(out: Any) -> Any:
    return await out if inspect.isawaitable(out) else out


class Relay:
    """Passes one upstream answer, or several rounds of them, on to a client as one streamed
    message while it arrives.

    Text, thinking and every other block go out the moment they arrive. A tool call is held
    until it is complete, then ``decide`` says whether the client gets it (possibly rewritten)
    or whether the proxy keeps it (a hidden search or dispatch call). Rounds after the first
    continue the same client message: same id, block/call indices carrying on. Nothing goes
    out before the first visible content, so a request that fails before then can still be
    answered with a proper HTTP error.

    Used as the ``sink`` of :meth:`quiver.resilience.Upstream.complete`: ``begin`` is called at
    the start of every attempt, ``event`` with every event of it (after the upstream's own
    accumulator accepted it), and ``delivered`` says whether this attempt has sent the client
    anything (from then on the attempt must not be retried). ``on_attempt`` (optional) is called
    at the start of every attempt, so whoever ``decide`` reports to can drop what it learned
    from an attempt that failed: a retry is a new answer, with new call ids.
    """

    shape = "base"

    def __init__(self, emit: Emit) -> None:
        self._emit = emit
        self.decide: Decide = lambda call: call
        self.on_attempt: Callable[[], None] | None = None
        self.started = False  # the client has its message head
        self.finished = False
        self.delivered = False  # this attempt has sent the client something
        self.attempts = 0
        self._reset_round()

    def _reset_round(self) -> None:
        raise NotImplementedError

    def start_round(self) -> None:
        """A new upstream request of the same client message begins."""
        self._reset_round()

    async def begin(self) -> None:
        """A new attempt at the current round begins (the first, or a retry or fallback)."""
        if self.delivered:  # resilience never retries once output is out; this would duplicate it
            raise RuntimeError("a new attempt after output was delivered")
        self.attempts += 1
        self._reset_round()
        if self.on_attempt is not None:
            self.on_attempt()

    async def event(self, event: str, data: str) -> None:
        raise NotImplementedError

    async def close_round(self, complete: bool) -> None:
        """The round's upstream answer is over (``complete``: normally, not cut off): settle
        what is still held or open. Called before ``round_result``."""
        raise NotImplementedError

    def round_result(self) -> dict[str, Any]:
        """This round's answer as the upstream gave it, in its non-streaming form, with tool
        calls as decided (ids fixed) and calls that never completed left out: what the upstream
        should see again as its own message."""
        raise NotImplementedError

    def client_message(self) -> dict[str, Any]:
        """The assistant message the client has been given so far, across rounds."""
        raise NotImplementedError

    def has_text(self) -> bool:
        raise NotImplementedError

    async def text(self, text: str) -> None:
        """Hand the client words of the proxy's own (e.g. why no tools were found)."""
        raise NotImplementedError

    async def finish(self, stop: str | None, usage: dict[str, Any] | None, note: dict[str, Any] | None = None) -> None:
        raise NotImplementedError

    async def error(self, kind: str, message: str, quiver: dict[str, Any] | None = None) -> None:
        """End the stream with an error event (only once something has gone out)."""
        raise NotImplementedError


class AnthropicRelay(Relay):
    shape = "anthropic"

    def __init__(self, emit: Emit) -> None:
        self.head: dict[str, Any] = {}
        self.next_index = 0
        self.client = AnthropicAccumulator()  # what the client has been sent
        super().__init__(emit)

    def _reset_round(self) -> None:
        self.acc = AnthropicAccumulator()  # what the upstream sent this round
        self.tools: set[int] = set()  # upstream indices of tool_use blocks (held)
        self.decided: dict[int, dict[str, Any]] = {}
        self.pending: dict[int, dict[str, Any]] = {}  # empty text/thinking blocks not yet shown
        self.open: dict[int, int] = {}  # upstream index -> client index, for blocks shown and open
        self.delivered = False

    async def _send(self, d: dict[str, Any]) -> None:
        if not self.started:
            self.started = True
            head = {k: v for k, v in (self.acc.message or self.head).items() if k != "content"}
            start = {"type": "message_start", "message": {**head, "content": []}}
            self.head = head
            await self._emit(sse_text("message_start", json.dumps(start, ensure_ascii=False)))
        self.client.feed(d["type"], json.dumps(d))
        self.delivered = True
        await self._emit(sse_text(d["type"], json.dumps(d, ensure_ascii=False)))

    async def _open(self, i: int, block: dict[str, Any]) -> None:
        ci = self.next_index
        self.next_index += 1
        self.open[i] = ci
        await self._send({"type": "content_block_start", "index": ci, "content_block": block})

    async def event(self, event: str, data: str) -> None:
        try:
            d = json.loads(data)
        except ValueError:
            return
        self.acc.feed(event, data)
        t = d.get("type", event)
        i = d.get("index")
        if t == "content_block_start":
            block = d.get("content_block") or {}
            if block.get("type") == "tool_use":
                self.tools.add(i)
            elif block.get("type") in ("text", "thinking") and not (block.get("text") or block.get("thinking")):
                self.pending[i] = block
            else:
                await self._open(i, block)
        elif t == "content_block_delta":
            if i in self.tools:
                return
            if i in self.pending:
                await self._open(i, self.pending.pop(i))
            if i in self.open:
                await self._send({**d, "index": self.open[i]})
        elif t == "content_block_stop":
            if i in self.tools:
                await self._decide(i)
            elif i in self.pending:
                del self.pending[i]  # an empty block: nothing to show
            elif i in self.open:
                await self._send({"type": "content_block_stop", "index": self.open.pop(i)})

    async def _decide(self, i: int) -> None:
        if i in self.decided:
            return
        block = self.acc.block(i)
        out = await _decided(self.decide(block))
        self.decided[i] = block  # after decide: it may have fixed the id
        if out is None:
            return
        ci = self.next_index
        self.next_index += 1
        await self._send({"type": "content_block_start", "index": ci,
                          "content_block": {**{k: v for k, v in out.items() if k != "input"}, "input": {}}})
        await self._send({"type": "content_block_delta", "index": ci, "delta": {
            "type": "input_json_delta", "partial_json": json.dumps(out.get("input") or {}, ensure_ascii=False)}})
        await self._send({"type": "content_block_stop", "index": ci})

    async def close_round(self, complete: bool) -> None:
        for ci in list(self.open.values()):  # cut off mid-block: close what the client has open
            await self._send({"type": "content_block_stop", "index": ci})
        self.open.clear()
        self.pending.clear()

    def round_result(self) -> dict[str, Any]:
        # Every tool call that completed was decided; one still open was cut off and is dropped.
        return self.acc.result(partial=True, override=self.decided)

    def client_message(self) -> dict[str, Any]:
        return {"role": "assistant", "content": self.client.result()["content"]}

    def has_text(self) -> bool:
        return any(b.get("type") == "text" and b.get("text") for b in self.client.blocks.values())

    async def text(self, text: str) -> None:
        ci = self.next_index
        self.next_index += 1
        await self._send({"type": "content_block_start", "index": ci, "content_block": {"type": "text", "text": ""}})
        await self._send({"type": "content_block_delta", "index": ci, "delta": {"type": "text_delta", "text": text}})
        await self._send({"type": "content_block_stop", "index": ci})

    async def finish(self, stop, usage, note=None) -> None:
        delta: dict[str, Any] = {"type": "message_delta",
                                 "delta": {"stop_reason": stop, "stop_sequence": self.acc.message.get("stop_sequence")},
                                 "usage": usage or {"output_tokens": 0}}
        if note:
            delta["quiver"] = note
        await self._send(delta)
        await self._send({"type": "message_stop"})
        self.finished = True

    async def error(self, kind: str, message: str, quiver: dict[str, Any] | None = None) -> None:
        etype = kind if kind.endswith("_error") else {
            "rate_limit": "rate_limit_error", "concurrency": "rate_limit_error", "circuit_open": "overloaded_error",
            "timeout": "timeout_error"}.get(kind, "api_error")
        d: dict[str, Any] = {"type": "error", "error": {"type": etype, "message": message}}
        if quiver is not None:
            d["quiver"] = quiver
        self.delivered = True
        await self._emit(sse_text("error", json.dumps(d, ensure_ascii=False)))
        self.finished = True


class OpenAIRelay(Relay):
    shape = "openai"

    def __init__(self, emit: Emit, include_usage: bool = False) -> None:
        self.include_usage = include_usage
        self.base: dict[str, Any] = {}
        self.next_call = 0
        self.content: list[str] = []  # what the client has been sent
        self.calls: list[dict[str, Any]] = []
        super().__init__(emit)

    def _reset_round(self) -> None:
        self.acc = OpenAIAccumulator()
        self.decided: dict[int, dict[str, Any]] = {}
        self.holding: int | None = None  # index of the tool call still arriving
        self.delivered = False

    async def _chunk(self, delta: dict[str, Any], finish: str | None = None, **extra: Any) -> None:
        if not self.started:
            self.started = True
            self.base = {k: self.acc.head[k] for k in ("id", "created", "model", "system_fingerprint")
                         if k in self.acc.head}
            self.base["object"] = "chat.completion.chunk"
            await self._emit(sse_text("", json.dumps({**self.base, "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]}), named=False))
        self.delivered = True
        body = {**self.base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}
        await self._emit(sse_text("", json.dumps(body, ensure_ascii=False), named=False))

    async def event(self, event: str, data: str) -> None:
        self.acc.feed(event, data)
        if data.strip() == "[DONE]":
            return
        try:
            d = json.loads(data)
        except ValueError:
            return
        for ch in d.get("choices") or []:
            if ch.get("index", 0) != 0:
                continue  # one choice: the proxy asks for one
            delta = ch.get("delta") or {}
            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", 0)
                if self.holding is not None and idx != self.holding:
                    await self._decide(self.holding)
                self.holding = idx
            shown = {k: v for k, v in delta.items() if k not in ("role", "tool_calls") and v not in (None, "")}
            if shown:
                if shown.get("content"):
                    self.content.append(shown["content"])
                await self._chunk(shown)
            if ch.get("finish_reason") and self.holding is not None:
                await self._decide(self.holding)

    async def _decide(self, idx: int) -> None:
        self.holding = None
        if idx in self.decided or idx not in self.acc.calls:
            return
        call = json.loads(json.dumps(self.acc.calls[idx]))
        out = await _decided(self.decide(call))
        self.decided[idx] = call
        if out is None:
            return
        ci = self.next_call
        self.next_call += 1
        self.calls.append(out)
        fn = out.get("function") or {}
        await self._chunk({"tool_calls": [{"index": ci, "id": out.get("id"), "type": "function",
                                           "function": {"name": fn.get("name", ""),
                                                        "arguments": fn.get("arguments", "")}}]})

    async def close_round(self, complete: bool) -> None:
        if complete and self.holding is not None:
            await self._decide(self.holding)
        self.holding = None

    def round_result(self) -> dict[str, Any]:
        res = self.acc.result()
        msg = res["choices"][0]["message"]
        msg.pop("tool_calls", None)
        if self.decided:
            msg["tool_calls"] = [self.decided[i] for i in sorted(self.decided)]
        return res

    def client_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": "".join(self.content) or None}
        if self.calls:
            msg["tool_calls"] = list(self.calls)
        return msg

    def has_text(self) -> bool:
        return bool("".join(self.content))

    async def text(self, text: str) -> None:
        self.content.append(text)
        await self._chunk({"content": text})

    async def finish(self, stop, usage, note=None) -> None:
        await self._chunk({}, stop or "stop", **({"quiver": note} if note else {}))
        if self.include_usage and usage:
            await self._emit(sse_text("", json.dumps({**self.base, "choices": [], "usage": usage}), named=False))
        await self._emit("data: [DONE]\n\n")
        self.finished = True

    async def error(self, kind: str, message: str, quiver: dict[str, Any] | None = None) -> None:
        self.delivered = True
        body: dict[str, Any] = {"error": {"type": kind, "message": message}}
        if quiver is not None:
            body["quiver"] = quiver
        await self._emit(sse_text("", json.dumps(body, ensure_ascii=False), named=False))
        await self._emit("data: [DONE]\n\n")
        self.finished = True


def relay(shape: str, emit: Emit, include_usage: bool = False) -> Relay:
    return AnthropicRelay(emit) if shape == "anthropic" else OpenAIRelay(emit, include_usage)
