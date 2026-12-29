"""JSON Schema helpers that know which positions hold subschemas and which hold data.

A tool's ``input_schema`` mixes two kinds of object: schema nodes (where ``description``,
``examples`` or ``$comment`` are keywords) and maps of *names* (``properties``, ``$defs``)
whose keys are a tool's own parameter or definition names. A parameter may well be called
``examples`` or ``description``, and a ``default`` or ``const`` value may be an object with
a ``description`` key. Anything that rewrites or inspects schemas must walk them
structurally, keyword by keyword, never by matching dictionary keys wherever they occur.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterator
from typing import Any

# Keywords whose value maps names to subschemas (the names are data, not keywords).
SCHEMA_MAPS = frozenset({"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"})
# Keywords whose value is a single subschema.
SCHEMA_ONE = frozenset({
    "additionalProperties", "additionalItems", "unevaluatedItems", "unevaluatedProperties", "contains",
    "propertyNames", "not", "if", "then", "else", "contentSchema",
})
# Keywords whose value is a list of subschemas.
SCHEMA_LIST = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
# ``items`` is a subschema (2020-12) or a list of them (draft 4-2019); ``dependencies`` maps a
# name to a subschema or to a list of property names (draft 4-7).

Path = tuple[str, ...]


def iter_nodes(schema: Any, path: Path = ()) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Every schema node in ``schema`` (pre-order) with its path of keywords and names."""
    if not isinstance(schema, dict):
        return  # boolean schemas and malformed values hold no keywords
    yield path, schema
    for key, value in schema.items():
        for sub_path, sub in _children(key, value, path):
            yield from iter_nodes(sub, sub_path)


def _children(key: str, value: Any, path: Path) -> Iterator[tuple[Path, Any]]:
    if key in SCHEMA_MAPS and isinstance(value, dict):
        for name, sub in value.items():
            yield (*path, key, str(name)), sub
    elif key in SCHEMA_ONE:
        yield (*path, key), value
    elif key in SCHEMA_LIST and isinstance(value, list):
        for i, sub in enumerate(value):
            yield (*path, key, str(i)), sub
    elif key == "items":
        if isinstance(value, list):
            for i, sub in enumerate(value):
                yield (*path, key, str(i)), sub
        else:
            yield (*path, key), value
    elif key == "dependencies" and isinstance(value, dict):
        for name, sub in value.items():
            if isinstance(sub, dict):
                yield (*path, key, str(name)), sub


def map_nodes(schema: Any, fn: Callable[[dict[str, Any]], None]) -> Any:
    """A deep copy of ``schema`` with ``fn`` applied, in place, to every schema node of the copy.

    ``fn`` sees one node at a time and must only change that node's own keywords; values in
    data positions (``default``, ``const``, ``enum``, ``examples``) and the names in
    ``properties``-like maps are never visited as schema nodes.
    """
    out = copy.deepcopy(schema)
    for _, node in list(iter_nodes(out)):
        fn(node)
    return out


# ---------------------------------------------------------------- slimming

NOISE_KEYWORDS = ("$comment", "examples", "$schema")


def slim(schema: dict[str, Any] | None, desc_limit: int) -> dict[str, Any]:
    """Same schema, shorter: annotation-only keywords dropped and long descriptions trimmed,
    only at schema-node positions."""

    def shorten(node: dict[str, Any]) -> None:
        for k in NOISE_KEYWORDS:
            node.pop(k, None)
        d = node.get("description")
        if isinstance(d, str) and len(d) > desc_limit:
            node["description"] = d[: desc_limit - 1] + "\u2026"

    out = map_nodes(schema or {"type": "object", "properties": {}}, shorten)
    if not isinstance(out, dict):
        out = {"type": "object", "properties": {}}
    out.setdefault("type", "object")
    return out
