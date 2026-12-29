"""JSON Schema handling: keywords versus data (bug audit #6, #7)."""

from quiver.gateway import PARAM_DESC_LIMIT, slim_schema
from quiver.schema import iter_nodes


def test_slim_keeps_parameters_named_like_keywords():
    s = {"type": "object",
         "properties": {"examples": {"type": "array"}, "$comment": {"type": "string"}, "$schema": {"type": "object"},
                        "description": {"type": "string"}},
         "required": ["examples"]}
    out = slim_schema(s)
    assert set(out["properties"]) == {"examples", "$comment", "$schema", "description"}
    assert out["required"] == ["examples"]


def test_slim_strips_noise_keywords_at_schema_positions_only():
    s = {"$schema": "https://json-schema.org/draft/2020-12/schema", "$comment": "internal",
         "type": "object", "examples": [{"q": "x"}],
         "properties": {"q": {"type": "string", "examples": ["a"], "$comment": "c"},
                        "opts": {"type": "object", "properties": {"deep": {"type": "string", "examples": ["b"]}}},
                        "tags": {"type": "array", "items": {"type": "string", "examples": ["t"]}}},
         "$defs": {"examples": {"type": "string", "examples": ["d"]}}}
    out = slim_schema(s)
    assert "$schema" not in out and "$comment" not in out and "examples" not in out
    assert out["properties"]["q"] == {"type": "string"}
    assert out["properties"]["opts"]["properties"]["deep"] == {"type": "string"}
    assert out["properties"]["tags"]["items"] == {"type": "string"}
    assert out["$defs"] == {"examples": {"type": "string"}}  # a definition named "examples" stays


def test_slim_never_rewrites_data_values():
    long = "x" * (PARAM_DESC_LIMIT + 50)
    default = {"description": long, "examples": [1]}
    s = {"type": "object", "properties": {"cfg": {"type": "object", "default": default,
                                                  "const": default, "enum": [default],
                                                  "description": long}}}
    out = slim_schema(s)
    cfg = out["properties"]["cfg"]
    assert cfg["default"] == default and cfg["const"] == default and cfg["enum"] == [default]
    assert len(cfg["description"]) == PARAM_DESC_LIMIT  # the keyword is trimmed
    assert s["properties"]["cfg"]["description"] == long  # input untouched


def test_iter_nodes_follows_every_subschema_keyword():
    s = {"anyOf": [{"type": "string"}], "items": [{"type": "integer"}], "not": {"type": "null"},
         "patternProperties": {"^x": {"type": "string"}}, "dependencies": {"a": ["b"], "c": {"type": "object"}},
         "if": {"type": "object"}, "then": True}
    paths = {p for p, _ in iter_nodes(s)}
    assert {(), ("anyOf", "0"), ("items", "0"), ("not",), ("patternProperties", "^x"),
            ("dependencies", "c"), ("if",)} <= paths
