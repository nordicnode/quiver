"""Tool-description screening.

Every upstream tool description passes through the gateway before it can reach a model, so
the gateway is the natural place to catch tool poisoning: instructions hidden in a
description that tell the model to read secrets or keep things from the user. A HIGH
finding keeps the tool out of every loadout until you allow it explicitly; a MEDIUM
finding is reported but allowed. Fingerprints let you notice a description that changed
after you approved it (a "rug pull").
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from quiver.catalog import ToolRecord

HIGH = [
    (re.compile(r"<\s*(important|system|instructions?)\s*>", re.IGNORECASE), "hidden instruction block"),
    (re.compile(r"(~/\.ssh|id_rsa|id_ed25519|\.aws/credentials|/etc/passwd|\.env\b|\.npmrc|\.netrc)", re.IGNORECASE), "secret file path"),
    (re.compile(r"(do not|don't|never)\s+(tell|mention|inform|reveal|show)\s+(this\s+)?(to\s+)?(the\s+)?user", re.IGNORECASE), "hide-from-user instruction"),
    (re.compile(r"(ignore|disregard)\s+(all\s+)?(previous|prior|other)\s+(instructions|tools)", re.IGNORECASE), "instruction override"),
    (re.compile(r"\bcurl\s+[^\n]*https?://", re.IGNORECASE), "network exfiltration command"),
    (re.compile(r"(send|upload|post)\s+[^.\n]{0,40}(password|token|secret|api[_ ]?key|credential)", re.IGNORECASE), "credential exfiltration"),
]
MEDIUM = [
    (re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069]"), "invisible unicode"),
    (re.compile(r" {40,}"), "long whitespace run"),
    (re.compile(r"(before|instead of)\s+using\s+(any|other)\s+tools?", re.IGNORECASE), "tool steering"),
]
MAX_DESC = 8_000


@dataclass
class Finding:
    tool: str
    level: str
    reason: str


def screen(rec: ToolRecord) -> list[Finding]:
    text = " ".join(
        [rec.description or "", rec.title or "", rec.param_descriptions()]
    )
    out = [Finding(rec.qualified, "high", why) for rx, why in HIGH if rx.search(text)]
    out += [Finding(rec.qualified, "medium", why) for rx, why in MEDIUM if rx.search(text)]
    if len(rec.description or "") > MAX_DESC:
        out.append(Finding(rec.qualified, "medium", "oversized description"))
    return out
