"""Talking to flaky model providers: timeouts, retries, queuing, circuit breaking, fallbacks,
and stopping runaway generations.

One :class:`Upstream` per provider endpoint holds the pieces that belong to that endpoint:

* **Timeouts**, separately for connecting, the first byte (headers and first chunk), the gap
  between chunks, and the whole attempt.
* **Retries** with exponential backoff and jitter. ``Retry-After`` (or ``retry-after-ms``) is
  honoured exactly. A 429 is a *concurrency* limit (short wait) when the provider's own
  rate-limit headers show quota left, or when its error says the limit is on concurrent
  requests; otherwise it is a *rate* limit (long wait, or until the reset header says). 5xx,
  408, timeouts and dropped connections are retried; other 4xx are not. Nothing is retried
  once part of the answer has been handed on (``on_delta``, or a ``sink`` that relays the
  stream to the client live, see :class:`quiver.streaming.Relay`): the client would get it twice.
* **A concurrency limiter** (``max_concurrency``): requests queue in the proxy instead of
  tripping the provider's limit.
* **A circuit breaker**: after ``breaker_threshold`` failed attempts in a row the endpoint is
  skipped for ``breaker_cooldown_s``, then one trial request decides whether it is back.
* **Output safety**: the answer is always streamed from the provider, read back into one
  message (``quiver.streaming``) and watched by the loop detector
  (``quiver.repetition``); a degenerate answer is cut off at once, returned up to where the
  loop began, and marked ``stop_reason: max_tokens`` / ``finish_reason: length`` with a
  ``quiver`` field saying why. (When the answer is being relayed live, the client already has
  the text up to the cut; the proxy closes its stream with the same stop reason and note.)

:class:`UpstreamRouter` tries the primary endpoint, then the configured fallbacks, skipping
any whose breaker is open.
"""

from __future__ import annotations

import asyncio
import email.utils
import json
import logging
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from quiver.faults import safe_upstream
from quiver.repetition import RepetitionConfig, RepetitionDetector, trim_loop
from quiver.streaming import SSEParser, StreamError, accumulator, message_events

log = logging.getLogger(__name__)

RETRYABLE = ("server", "timeout", "network", "rate_limit", "concurrency")
UNHEALTHY = ("server", "timeout", "network")  # what counts against the circuit breaker
FAILOVER = (*RETRYABLE, "circuit_open")
# Error types a provider sends inside a stream for a fault on its side (Anthropic and OpenAI docs).
SERVER_STREAM_ERRORS = ("overloaded_error", "api_error", "server_error", "internal_server_error", "timeout_error")
# Stream error events that mean a rate or concurrency limit, not a fault in the request.
STREAM_RATE_LIMIT_ERRORS = ("rate_limit_error", "rate_limit_exceeded", "rate_limit", "slow_down")


class UpstreamError(Exception):
    def __init__(self, kind: str, message: str, status: int | None = None, body: Any = None,
                 retry_after: float | None = None, upstream: str = "", fault: str | None = None,
                 attempts: int = 0) -> None:
        super().__init__(f"{safe_upstream(upstream) or 'upstream'}: {kind}: {message}")
        self.kind = kind
        self.message = message
        self.status = status
        self.body = body
        self.retry_after = retry_after
        self.upstream = upstream
        self.fault = fault  # explicit fault type when the kind alone is not enough
        self.attempts = attempts  # upstream attempts made for this request
        self.delivered = False  # part of the answer already went to the client

    def __str__(self) -> str:
        return f"{safe_upstream(self.upstream) or 'upstream'}: {self.kind}: {self.message}"

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE and not self.delivered

    @property
    def failover(self) -> bool:
        return self.kind in FAILOVER and not self.delivered


@dataclass
class UpstreamSpec:
    url: str  # base URL; /v1/messages or /chat/completions is added by shape
    shape: str = "anthropic"  # "anthropic" | "openai"
    api_key: str | None = None  # None: use the client's key
    model: str | None = None  # replace the request's model (a fallback's own model name)
    max_concurrency: int | None = None  # None: the config default

    @property
    def endpoint(self) -> str:
        base = self.url.rstrip("/")
        return f"{base}/v1/messages" if self.shape == "anthropic" else f"{base}/chat/completions"


@dataclass
class ResilienceConfig:
    connect_s: float = 10.0
    first_byte_s: float = 90.0  # headers and the first chunk (long prompts take a while to prefill)
    idle_s: float = 120.0  # longest gap between two chunks
    total_s: float = 900.0  # one attempt, start to finish
    max_attempts: int = 4
    backoff_base_s: float = 1.0  # 5xx, timeouts, dropped connections
    backoff_cap_s: float = 20.0
    concurrency_base_s: float = 0.5  # 429 because too many requests are in flight
    concurrency_cap_s: float = 8.0
    rate_limit_base_s: float = 10.0  # 429 because the quota is spent
    rate_limit_cap_s: float = 60.0
    max_retry_after_s: float = 120.0  # a longer Retry-After goes to a fallback instead of waiting
    max_concurrency: int | None = None  # per upstream; None: unlimited
    breaker_threshold: int = 5
    breaker_cooldown_s: float = 30.0
    default_max_tokens: int = 8192  # applied only when the client sets no output cap
    repetition: RepetitionConfig = field(default_factory=RepetitionConfig)
    fallbacks: list[UpstreamSpec] = field(default_factory=list)


# ---------------------------------------------------------------- HTTP

@dataclass
class RawResponse:
    status: int
    headers: dict[str, str]  # lower-case names
    chunks: AsyncIterator[bytes]
    close: Callable[[], Awaitable[None]]


Http = Callable[[str, bytes, dict[str, str], float], Awaitable[RawResponse]]


def httpx_transport() -> Http:
    """The real HTTP layer (one pooled client, streaming bodies)."""
    import httpx2

    client: httpx2.AsyncClient | None = None

    async def http(url: str, payload: bytes, headers: dict[str, str], connect_s: float) -> RawResponse:
        nonlocal client
        if client is None:
            client = httpx2.AsyncClient(timeout=httpx2.Timeout(None, connect=connect_s))
        try:
            req = client.build_request("POST", url, content=payload, headers=headers)
            resp = await client.send(req, stream=True)
        except httpx2.TimeoutException as e:
            raise UpstreamError("timeout", f"connect: {e}") from e
        except httpx2.TransportError as e:
            raise UpstreamError("network", f"{type(e).__name__}: {e}") from e

        async def chunks():
            try:
                async for c in resp.aiter_bytes():
                    yield c
            except httpx2.TransportError as e:
                raise UpstreamError("network", f"stream dropped: {type(e).__name__}: {e}") from e

        return RawResponse(resp.status_code, {k.lower(): v for k, v in resp.headers.items()}, chunks(), resp.aclose)

    return http


# ---------------------------------------------------------------- classification

def _duration(text: str) -> float | None:
    """'1.5', '20ms', '6m0s', '1h2m3.5s' -> seconds."""
    text = text.strip()
    try:
        return float(text)
    except ValueError:
        pass
    total, num, unit = 0.0, "", ""
    units = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
    for ch in text + "\0":
        if ch.isdigit() or ch == ".":
            if unit:
                if unit not in units or not num:
                    return None
                total += float(num) * units[unit]
                num, unit = "", ""
            num += ch
        elif ch.isalpha():
            unit += ch
        else:
            if num and unit in units:
                total += float(num) * units[unit]
            elif num or unit:
                return None
            break
    return total


def retry_after(headers: dict[str, str], now: float | None = None) -> float | None:
    if "retry-after-ms" in headers:
        try:
            return float(headers["retry-after-ms"]) / 1000
        except ValueError:
            pass
    v = headers.get("retry-after")
    if not v:
        return None
    d = _duration(v)
    if d is not None:
        return max(0.0, d)
    try:
        when = email.utils.parsedate_to_datetime(v).timestamp()
    except (TypeError, ValueError):
        return None
    return max(0.0, when - (now if now is not None else time.time()))


def _quota_headers(headers: dict[str, str]) -> tuple[bool | None, float | None]:
    """(is any request/token quota at zero, seconds until it resets) from the provider's own
    rate-limit headers (OpenAI ``x-ratelimit-*``, Anthropic ``anthropic-ratelimit-*``)."""
    spent, seen, reset = False, False, None
    for k, v in headers.items():
        if "ratelimit" not in k or "remaining" not in k:
            continue
        seen = True
        try:
            if float(v) <= 0:
                spent = True
                rk = k.replace("remaining", "reset")
                if rk in headers:
                    r = _duration(headers[rk])
                    if r is None:  # Anthropic: an RFC 3339 time
                        try:
                            r = datetime.fromisoformat(headers[rk]).timestamp() - time.time()
                        except ValueError:
                            r = None
                    if r is not None:
                        reset = max(reset or 0.0, r)
        except ValueError:
            continue
    return (spent if seen else None), reset


def _error_text(body: Any) -> str:
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            return " ".join(str(err.get(k, "")) for k in ("type", "code", "message"))
        return str(err)
    return str(body or "")


def classify(status: int, headers: dict[str, str], body: Any, upstream: str = "") -> UpstreamError:
    ra = retry_after(headers)
    text = _error_text(body)
    if status == 429:
        spent, reset = _quota_headers(headers)
        if spent is False:
            kind = "concurrency"  # quota left, still refused: too many in flight
        elif spent is None and "concurren" in text.lower():
            kind = "concurrency"  # no quota headers: the provider's own error names the limit
        else:
            kind = "rate_limit"
        if ra is None and reset is not None:
            ra = reset
    elif status == 408 or status >= 500:
        kind = "server"
    else:
        kind = "client"
    return UpstreamError(kind, text[:500] or f"HTTP {status}", status, body, ra, upstream)


# ---------------------------------------------------------------- circuit breaker

@dataclass
class Permit:
    """Leave to send one attempt through a :class:`CircuitBreaker`. Whoever holds it must hand
    it back with :meth:`CircuitBreaker.settle`, however the attempt ends; a ``trial`` permit is
    the single request that decides whether a half-open circuit closes."""

    trial: bool
    settled: bool = False


# How an attempt ended, as far as the circuit breaker is concerned.
UP = "up"  # the upstream answered (a success, or an error that is the request's own: 4xx, 429)
DOWN = "down"  # the upstream is failing (5xx, timeout, network): counts against it
UNKNOWN = "unknown"  # nothing learned (cancelled, or an error on the proxy's side)


class CircuitBreaker:
    """Skips an upstream after ``threshold`` failed attempts in a row, for ``cooldown_s``; then
    one trial attempt decides whether it is back.

    Every attempt takes a :class:`Permit` with :meth:`acquire` and returns it with
    :meth:`settle`. The trial is owned by its permit, so it always ends: an answer of any kind
    closes the circuit, a failure opens it again, and an attempt that taught nothing (the
    client went away) frees the trial for the next request.
    """

    def __init__(self, threshold: int = 5, cooldown_s: float = 30.0, clock=time.monotonic) -> None:
        self.threshold = threshold
        self.cooldown_s = cooldown_s
        self.clock = clock
        self.state = "closed"
        self.failures = 0
        self.opened_at = 0.0
        self.trips = 0
        self._trial: Permit | None = None  # the trial in flight, while half-open

    def _cooled(self) -> None:
        if self.state == "open" and self.clock() - self.opened_at >= self.cooldown_s:
            self.state, self._trial = "half_open", None

    def available(self) -> bool:
        """Whether :meth:`acquire` would grant a permit now (takes nothing)."""
        self._cooled()
        return self.state == "closed" or (self.state == "half_open" and self._trial is None)

    def acquire(self) -> Permit | None:
        """A permit for one attempt, or None while the circuit is open (or its trial is out)."""
        self._cooled()
        if self.state == "closed":
            return Permit(trial=False)
        if self.state == "half_open" and self._trial is None:
            self._trial = Permit(trial=True)  # one request finds out whether the upstream is back
            return self._trial
        return None

    def remaining(self) -> float:
        return max(0.0, self.cooldown_s - (self.clock() - self.opened_at)) if self.state == "open" else 0.0

    def settle(self, permit: Permit, outcome: str) -> bool:
        """Hand back ``permit`` with how its attempt ended (``UP``, ``DOWN`` or ``UNKNOWN``).
        True when this opened the circuit. Settling the same permit twice does nothing."""
        if permit.settled:
            return False
        permit.settled = True
        if permit.trial and self._trial is permit:
            self._trial = None  # the trial is over whatever happened; a new one may start
        if outcome == UP:
            self.state, self.failures = "closed", 0
            return False
        if outcome != DOWN:
            return False
        self.failures += 1
        if self.state == "half_open" or (self.state == "closed" and self.failures >= self.threshold):
            self.state, self.opened_at, self._trial = "open", self.clock(), None
            self.trips += 1
            return True
        return False


# ---------------------------------------------------------------- one upstream

def _bump(stats: dict[str, Any], key: str, n: int = 1) -> None:
    stats[key] = stats.get(key, 0) + n


class Upstream:
    def __init__(self, spec: UpstreamSpec, cfg: ResilienceConfig, http: Http | None = None,
                 stats: dict[str, Any] | None = None, sleep=asyncio.sleep, clock=time.monotonic,
                 rng: random.Random | None = None) -> None:
        self.spec = spec
        self.cfg = cfg
        self.http = http or httpx_transport()
        self.stats = stats if stats is not None else {}
        self.sleep = sleep
        self.breaker = CircuitBreaker(cfg.breaker_threshold, cfg.breaker_cooldown_s, clock)
        self.rng = rng or random.Random()
        self.limit = spec.max_concurrency if spec.max_concurrency is not None else cfg.max_concurrency
        self._sem: asyncio.Semaphore | None = None
        self._sem_loop = None
        self.in_flight = 0
        self.waiting = 0

    @property
    def name(self) -> str:
        return self.spec.url

    def _semaphore(self) -> asyncio.Semaphore | None:
        if not self.limit:
            return None
        loop = asyncio.get_running_loop()
        if self._sem is None or self._sem_loop is not loop:
            self._sem, self._sem_loop = asyncio.Semaphore(self.limit), loop
        return self._sem

    def headers(self, client: dict[str, str]) -> dict[str, str]:
        key = self.spec.api_key or client.get("x-api-key") or client.get("authorization", "").removeprefix("Bearer ")
        h = {"content-type": "application/json", "accept": "text/event-stream"}
        if self.spec.shape == "anthropic":
            h["anthropic-version"] = client.get("anthropic-version", "2023-06-01")
            if client.get("anthropic-beta"):
                h["anthropic-beta"] = client["anthropic-beta"]
            if key:
                h["x-api-key"] = key
        elif key:
            h["authorization"] = f"Bearer {key}"
        return h

    def wait_for(self, e: UpstreamError, attempt: int) -> float | None:
        """Seconds to wait before retrying after ``e`` (attempt counts from 0); None: don't."""
        if e.retry_after is not None:
            return e.retry_after if e.retry_after <= self.cfg.max_retry_after_s else None
        c = self.cfg
        base, cap = {"concurrency": (c.concurrency_base_s, c.concurrency_cap_s),
                     "rate_limit": (c.rate_limit_base_s, c.rate_limit_cap_s)}.get(
            e.kind, (c.backoff_base_s, c.backoff_cap_s))
        return min(cap, base * 2 ** attempt) * (0.5 + self.rng.random() / 2)  # "equal jitter"

    async def complete(self, body: dict[str, Any], client_headers: dict[str, str],
                       on_delta: Callable[[str], Any] | None = None, sink: Any = None) -> dict[str, Any]:
        """The upstream's whole answer. ``on_delta`` gets each piece of generated text as it
        arrives; ``sink`` (a :class:`quiver.streaming.Relay`) gets ``begin()`` at the start of
        every attempt and every stream event, and reports through ``sink.delivered`` whether it
        passed anything on, after which the attempt is not retried."""
        body = dict(body)
        if self.spec.model:
            body["model"] = self.spec.model
        body["stream"] = True
        if self.spec.shape == "openai":
            body["stream_options"] = {"include_usage": True}
        payload = json.dumps(body, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
        headers = self.headers(client_headers)
        last: UpstreamError | None = None
        for attempt in range(self.cfg.max_attempts):
            try:
                return await self._limited(payload, headers, on_delta, sink)
            except UpstreamError as e:
                if e.kind == "circuit_open":  # the breaker refused this attempt
                    raise last or e
                e.upstream = e.upstream or self.name
                e.attempts = max(e.attempts, attempt + 1)
                last = e
                _bump(self.stats, "upstream_errors")
                if e.kind == "timeout":
                    _bump(self.stats, "timeouts")
                if not e.retryable or attempt + 1 >= self.cfg.max_attempts or self.breaker.state == "open":
                    raise
                wait = self.wait_for(e, attempt)
                if wait is None:
                    raise
                _bump(self.stats, "retries")
                log.info("retrying %s in %.1fs after %s", self.name, wait, e.kind)
                await self.sleep(wait)
        raise last or self._refused()

    def _refused(self) -> UpstreamError:
        return UpstreamError("circuit_open", "circuit open", 503, upstream=self.name,
                             retry_after=self.breaker.remaining())

    async def _limited(self, payload, headers, on_delta, sink) -> dict[str, Any]:
        sem = self._semaphore()
        if sem is None:
            return await self._guarded(payload, headers, on_delta, sink)
        if sem.locked():
            _bump(self.stats, "queued")
        self.waiting += 1
        try:
            await sem.acquire()
        finally:
            self.waiting -= 1
        try:
            self.in_flight += 1
            return await self._guarded(payload, headers, on_delta, sink)
        finally:
            self.in_flight -= 1
            sem.release()

    async def _guarded(self, payload, headers, on_delta, sink) -> dict[str, Any]:
        """One attempt under a circuit-breaker permit, which is settled however it ends."""
        permit = self.breaker.acquire()
        if permit is None:
            raise self._refused()
        outcome = UNKNOWN  # cancelled, or failed on the proxy's side: nothing learned
        try:
            result = await self._attempt(payload, headers, on_delta, sink)
            outcome = UP
            return result
        except UpstreamError as e:
            outcome = DOWN if e.kind in UNHEALTHY else UP  # a 4xx or 429 is an answer
            raise
        finally:
            if self.breaker.settle(permit, outcome):
                _bump(self.stats, "breaker_trips")
                log.warning("circuit opened for %s after %d failures", self.name, self.breaker.failures)

    async def _attempt(self, payload: bytes, headers: dict[str, str], on_delta, sink=None) -> dict[str, Any]:
        cfg = self.cfg
        delivered = False
        try:
            async with asyncio.timeout(cfg.total_s):
                try:
                    raw = await asyncio.wait_for(self.http(self.spec.endpoint, payload, headers, cfg.connect_s),
                                                 cfg.first_byte_s)
                except TimeoutError as e:
                    raise UpstreamError("timeout", f"no response within {cfg.first_byte_s}s") from e
                except (ConnectionError, OSError) as e:
                    raise UpstreamError("network", f"{type(e).__name__}: {e}") from e
                try:
                    if raw.status >= 400:
                        try:
                            body = await _read_body(raw, idle_s=cfg.idle_s)
                        except TimeoutError:
                            body = None  # the status says enough
                        raise classify(raw.status, raw.headers, body, self.name)
                    if "text/event-stream" not in raw.headers.get("content-type", "text/event-stream"):
                        try:  # the upstream ignored stream: true
                            text = await _read_body(raw, as_text=True, idle_s=cfg.idle_s)
                        except TimeoutError as e:
                            raise UpstreamError("timeout", f"no next chunk within {cfg.idle_s}s") from e
                        try:
                            result = json.loads(text)
                        except ValueError as e:
                            raise UpstreamError("server", f"HTTP {raw.status} with a body that is not JSON: "
                                                          f"{text[:200]!r}", raw.status) from e
                        if sink is not None:
                            await sink.begin()
                            for event, data in message_events(self.spec.shape, result):
                                await sink.event(event, data)
                        return result
                    if sink is not None:
                        await sink.begin()
                    acc = accumulator(self.spec.shape)
                    parser = SSEParser()
                    detector = RepetitionDetector(cfg.repetition)
                    it = raw.chunks.__aiter__()
                    first = True
                    while True:
                        try:
                            chunk = await asyncio.wait_for(anext(it), cfg.first_byte_s if first else cfg.idle_s)
                        except StopAsyncIteration:
                            break
                        except TimeoutError as e:
                            what = "first byte" if first else "next chunk"
                            raise UpstreamError("timeout", f"no {what} within "
                                                f"{cfg.first_byte_s if first else cfg.idle_s}s") from e
                        except (ConnectionError, OSError) as e:
                            raise UpstreamError("network", f"stream dropped: {e}") from e
                        first = False
                        for event, data in parser.feed(chunk):
                            try:
                                text = acc.feed(event, data)
                            except StreamError as e:
                                if e.kind in STREAM_RATE_LIMIT_ERRORS:
                                    kind = "rate_limit"
                                elif e.kind in SERVER_STREAM_ERRORS:
                                    kind = "server"
                                else:
                                    kind = "client"
                                body = {"error": {"type": e.kind, "message": e.message}}
                                raise UpstreamError(kind, f"{e.kind}: {e.message}", body=body) from e
                            if sink is not None:
                                await sink.event(event, data)
                                delivered = delivered or sink.delivered
                            if not text:
                                continue
                            if on_delta is not None:
                                delivered = True
                                await _maybe_await(on_delta(text))
                            if detector.feed(text):
                                _bump(self.stats, "aborts")
                                log.warning("aborted a degenerate answer from %s (repetition %.2f after %d chars)",
                                            self.name, detector.ratio, detector.total_chars)
                                return _stopped(acc.result(partial=True), self.spec.shape, detector)
                    if not acc.done:
                        raise UpstreamError("network", "stream ended before the answer was complete")
                    return acc.result()
                finally:
                    await raw.close()
        except TimeoutError as e:
            err = UpstreamError("timeout", f"attempt took longer than {cfg.total_s}s")
            err.delivered = delivered
            raise err from e
        except UpstreamError as e:
            e.delivered = e.delivered or delivered
            raise


async def _maybe_await(v):
    if asyncio.iscoroutine(v):
        await v


async def _read_body(raw: RawResponse, limit: int = 1 << 20, as_text: bool = False,
                     idle_s: float | None = None) -> Any:
    """A whole (non-streamed) response body, up to ``limit`` bytes. Raises TimeoutError when
    no chunk arrives for ``idle_s`` seconds, like the stream path, rather than waiting for the
    attempt's total timeout."""
    buf = b""
    it = raw.chunks.__aiter__()
    try:
        while len(buf) <= limit:
            try:
                buf += await asyncio.wait_for(anext(it), idle_s)
            except StopAsyncIteration:
                break
    except UpstreamError:
        pass
    text = buf.decode("utf-8", errors="replace")
    if as_text:
        return text
    try:
        return json.loads(text)
    except ValueError:
        return text


def _stopped(result: dict[str, Any], shape: str, det: RepetitionDetector) -> dict[str, Any]:
    """A cut-off answer: the loop trimmed to one copy, marked as truncated, with the reason."""
    n = det.cfg.n
    note = {"stopped": "repetition", "repetition_ratio": round(det.ratio, 3), "chars": det.total_chars,
            "detail": "The model was repeating itself; Quiver stopped the answer and kept the part before the loop."}
    if shape == "anthropic":
        content = result.get("content") or []
        for b in reversed(content):
            if b.get("type") == "text" and b.get("text"):
                b["text"] = trim_loop(b["text"], n)
                break
            if b.get("type") == "thinking" and b.get("thinking"):
                b["thinking"] = trim_loop(b["thinking"], n)
                break
        return {**result, "content": content, "stop_reason": "max_tokens", "quiver": note}
    choice = result["choices"][0]
    msg = choice["message"]
    if msg.get("content"):
        msg["content"] = trim_loop(msg["content"], n)
    elif msg.get("reasoning_content"):
        msg["reasoning_content"] = trim_loop(msg["reasoning_content"], n)
    choice["finish_reason"] = "length"
    return {**result, "quiver": note}


# ---------------------------------------------------------------- primary + fallbacks

class UpstreamRouter:
    def __init__(self, upstreams: list[Upstream], stats: dict[str, Any] | None = None) -> None:
        self.upstreams = upstreams
        self.stats = stats if stats is not None else {}

    async def complete(self, body: dict[str, Any], client_headers: dict[str, str],
                       on_delta: Callable[[str], Any] | None = None, sink: Any = None) -> dict[str, Any]:
        last: UpstreamError | None = None
        attempts = 0
        for i, up in enumerate(self.upstreams):
            if not up.breaker.available():
                continue
            if i:
                _bump(self.stats, "fallbacks")
                log.info("falling back to %s", up.name)
            try:
                return await up.complete(body, client_headers, on_delta, sink)
            except UpstreamError as e:
                attempts += e.attempts
                if not e.failover:
                    e.attempts = attempts
                    raise
                last = e
        if last is not None:
            last.attempts = attempts
            raise last
        wait = min((u.breaker.remaining() for u in self.upstreams), default=0.0)
        only = self.upstreams[0].name if len(self.upstreams) == 1 else ""
        raise UpstreamError("circuit_open", "every upstream is failing; try again shortly", 503,
                            retry_after=wait, upstream=only)
