"""The tool lists 8 real MCP servers returned (captured 2026-12-29), as an offline catalog."""

import json
from pathlib import Path

from quiver.catalog import Catalog, ToolRecord

FIXTURE = Path(__file__).parent / "data" / "real_servers_tools.json"


def real_records() -> list[ToolRecord]:
    return [ToolRecord(server=d["server"], name=d["name"], description=d.get("description") or "",
                       input_schema=d.get("input_schema") or {"type": "object", "properties": {}},
                       annotations=d.get("annotations"), title=d.get("title"))
            for d in json.loads(FIXTURE.read_text())]


def real_catalog() -> Catalog:
    cat = Catalog()
    for r in real_records():
        cat.add(r)
    return cat
