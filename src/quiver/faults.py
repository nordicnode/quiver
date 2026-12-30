"""Fault types for proxy errors, shared by HTTP error responses and stream error events.

Every proxy error carries a structured ``quiver`` object beside the provider-shaped error
fields::

    "quiver": {"fault": "upstream_timeout", "retryable": true,
               "upstream": "https://api.example.com/v1", "attempts": 4}

``fault`` is one of :data:`FAULTS`. It separates an upstream fault (timeout, rate limit, 5xx,
open circuit, interrupted stream) from a request fault (bad body, missing upstream, wrong
route, refused guard) and a Quiver internal fault. ``retryable`` says whether the fault is
transient (a later attempt may succeed). ``upstream`` (without credentials or query string)
and ``attempts`` are included when they are known and useful.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit, urlunsplit

if TYPE_CHECKING:
    from quiver.resilience import UpstreamError

FAULTS = (
    "request",
    "no_upstream",
    "route",
    "guard",
    "upstream_timeout",
    "upstream_rate_limit",
    "upstream_error",
    "circuit_open",
    "stream_interrupted",
    "quiver_internal",
)
RETRYABLE_FAULTS = frozenset({
    "upstream_timeout",
    "upstream_rate_limit",
    "upstream_error",
    "circuit_open",
    "stream_interrupted",
})
INTERNAL_MESSAGE = "Quiver failed internally while handling the request."


def safe_upstream(url: str) -> str:
    """An upstream URL safe to show a client: no userinfo, query string or fragment."""
    if not url:
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url.split("?", 1)[0].split("#", 1)[0]
    if not parts.scheme and not parts.netloc:
        return url.split("?", 1)[0].split("#", 1)[0]
    host = parts.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    try:
        port = parts.port
    except ValueError:
        port = None
    netloc = f"{host}:{port}" if port else host
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


def fault_details(fault: str, *, upstream: str = "", attempts: int = 0) -> dict[str, Any]:
    """The structured ``quiver`` object for one error."""
    if fault not in FAULTS:
        raise ValueError(f"unknown fault type {fault!r}")
    out: dict[str, Any] = {"fault": fault, "retryable": fault in RETRYABLE_FAULTS}
    shown = safe_upstream(upstream)
    if shown:
        out["upstream"] = shown
    if attempts > 0:
        out["attempts"] = int(attempts)
    return out


def fault_for_error(e: UpstreamError, streaming: bool = False) -> str:
    """The fault type of an :class:`UpstreamError`; ``streaming``: it happened mid-stream."""
    explicit = getattr(e, "fault", None)
    if explicit in FAULTS:
        return explicit
    kind = getattr(e, "kind", "")
    if kind == "client":
        return "request"
    if kind == "timeout":
        return "upstream_timeout"
    if kind in ("rate_limit", "concurrency"):
        return "upstream_rate_limit"
    if kind == "circuit_open":
        return "circuit_open"
    if kind == "network":
        return "stream_interrupted" if (streaming or getattr(e, "delivered", False)) else "upstream_error"
    return "upstream_error"  # "server" and anything unexpected from an upstream


def error_details(e: UpstreamError, streaming: bool = False) -> dict[str, Any]:
    """The structured ``quiver`` object for an :class:`UpstreamError`."""
    fault = fault_for_error(e, streaming=streaming)
    upstream = getattr(e, "upstream", "")
    if upstream == "quiver":  # the proxy itself, not a model upstream (e.g. no_upstream)
        upstream = ""
    return fault_details(fault, upstream=upstream, attempts=int(getattr(e, "attempts", 0) or 0))


def provider_error_type(shape: str, fault: str, status: int | None = None, kind: str = "") -> str:
    """The provider's error ``type`` for a fault, in the client's own wire format."""
    if shape == "anthropic":
        return _anthropic_type(fault, status)
    return _openai_type(fault, status, kind)


def _anthropic_type(fault: str, status: int | None) -> str:
    if fault == "request":
        return {401: "authentication_error", 403: "permission_error", 404: "not_found_error",
                413: "request_too_large"}.get(status or 0, "invalid_request_error")
    if fault == "guard":
        return "permission_error" if status == 403 else "invalid_request_error"
    if fault == "no_upstream":
        return "not_found_error"
    if fault == "route":
        return "not_found_error" if status in (None, 404) else "invalid_request_error"
    if fault == "upstream_timeout":
        return "timeout_error"
    if fault == "upstream_rate_limit":
        return "rate_limit_error"
    if fault == "upstream_error":
        return "overloaded_error" if status in (503, 529) else "api_error"
    if fault == "circuit_open":
        return "overloaded_error"
    return "api_error"  # stream_interrupted, quiver_internal


def _openai_type(fault: str, status: int | None, kind: str) -> str:
    if fault == "request":
        return {401: "authentication_error", 403: "permission_error", 404: "not_found_error",
                413: "request_too_large"}.get(status or 0, "invalid_request_error")
    if fault in ("no_upstream", "route", "guard"):
        return "invalid_request_error"
    if fault == "upstream_timeout":
        return "timeout_error"
    if fault == "upstream_rate_limit":
        return "rate_limit_error"
    if fault == "upstream_error":
        if kind == "network":
            return "network"
        return "service_unavailable_error" if status == 503 else "server_error"
    if fault == "circuit_open":
        return "service_unavailable_error"
    if fault == "stream_interrupted":
        return "network"
    return "api_error"  # quiver_internal
