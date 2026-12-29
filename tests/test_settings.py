"""Settings that must reach the code that uses them (bug audit #11, #21)."""

import json

import pytest

from quiver.config import Config, ConfigError, Settings, load_config
from quiver.demo import demo_servers
from quiver.gateway import Gateway
from quiver.server import QuiverServer
from quiver.usage import UsageStore

TASK = ("list my calendar events then post a summary to slack and open a github issue "
        "and restart the container")


async def test_find_tools_uses_configured_max_tools(tmp_path):
    cfg = Config(servers=demo_servers(), settings=Settings(max_tools=3, data_dir=tmp_path, warm_start=0))
    gw = Gateway(cfg, usage=UsageStore())
    srv = QuiverServer(cfg, gw)
    async with gw:
        res = await srv.call_tool("quiver_find_tools", {"task": TASK})  # no max_tools, as a model would call it
        blocks = res[0] if isinstance(res, tuple) else res
        text = next(getattr(b, "text", None) or b.get("text") for b in getattr(blocks, "content", blocks))
        assert len(json.loads(text)["tools"]) == 3
        res = await srv.call_tool("quiver_find_tools", {"task": TASK, "max_tools": 5})  # an explicit value wins
        blocks = res[0] if isinstance(res, tuple) else res
        text = next(getattr(b, "text", None) or b.get("text") for b in getattr(blocks, "content", blocks))
        assert len(json.loads(text)["tools"]) == 5


def test_cli_search_defaults_to_the_setting():
    from quiver import cli

    seen = {}

    def fake(args):
        seen["k"] = args.k

    orig = cli.cmd_search
    cli.cmd_search = fake
    try:
        cli.main(["search", "anything"])
    except SystemExit:
        pass
    finally:
        cli.cmd_search = orig
    assert seen.get("k") is None, seen


# ---------------------------------------------------------------- #21 config expansion and types

def _load(tmp_path, text):
    p = tmp_path / "q.yaml"
    p.write_text(text)
    return load_config(p)


def test_unset_variable_is_an_error_naming_where(tmp_path, monkeypatch):
    monkeypatch.delenv("QV_ROOT", raising=False)
    with pytest.raises(ConfigError, match=r"servers\.fs\.args\[1\].*QV_ROOT"):
        _load(tmp_path, 'servers:\n  fs:\n    command: npx\n    args: ["x", "${QV_ROOT}/projects"]\n')


def test_default_operators_follow_the_shell(tmp_path, monkeypatch):
    monkeypatch.setenv("QV_EMPTY", "")
    monkeypatch.delenv("QV_UNSET", raising=False)
    cfg = _load(tmp_path, 'servers:\n  a:\n    command: x\n    args: ["${QV_EMPTY:-d1}", "${QV_EMPTY-d2}", '
                          '"${QV_UNSET-d3}", "${QV_UNSET:-d4}"]\n')
    assert cfg.servers[0].args == ["d1", "", "d3", "d4"]


def test_a_disabled_server_needs_no_variables(tmp_path, monkeypatch):
    monkeypatch.delenv("QV_TOKEN", raising=False)
    cfg = _load(tmp_path, 'servers:\n  gh:\n    enabled: false\n    command: x\n    env: {T: "${QV_TOKEN}"}\n')
    assert cfg.servers[0].enabled is False


@pytest.mark.parametrize("yaml_text,match", [
    ('servers:\n  a:\n    command: x\n    enabled: "maybe"\n', "enabled"),
    ('servers:\n  a:\n    command: x\n    args: "-y pkg"\n', r"args must be a list"),
    ('servers:\n  a:\n    command: x\n    env: [A]\n', r"env must be a mapping"),
    ("settings:\n  max_tools: lots\n", "max_tools"),
    ("settings:\n  max_tools: 2.5\n", "whole number"),
    ("settings:\n  pin_definitions: 1.5\n", "pin_definitions"),
])
def test_wrong_types_are_errors(tmp_path, yaml_text, match):
    with pytest.raises(ConfigError, match=match):
        _load(tmp_path, yaml_text)


def test_loose_but_unambiguous_values_are_read(tmp_path, monkeypatch):
    monkeypatch.setenv("QV_ON", "false")
    cfg = _load(tmp_path, 'servers:\n  a:\n    command: x\n    args: null\n    enabled: "${QV_ON}"\n'
                          '  b:\n    command: x\n    args: [1, 2]\n')
    assert cfg.servers[0].enabled is False
    assert cfg.servers[1].args == ["1", "2"]


# ---------------------------------------------------------------- E2E 4.4 errors at the CLI boundary

def _bad_config(tmp_path, monkeypatch):
    monkeypatch.delenv("MISSING_VAR_XYZ", raising=False)
    p = tmp_path / "bad.yaml"
    p.write_text("servers:\n  x:\n    command: echo\n    env: { TOKEN: \"${MISSING_VAR_XYZ}\" }\n")
    return str(p)


@pytest.mark.parametrize("cmd", ["search", "status", "approve"])
def test_config_errors_are_one_clean_line_exit_2(tmp_path, monkeypatch, capsys, cmd):
    from quiver import cli

    argv = [cmd, "-c", _bad_config(tmp_path, monkeypatch)] + (["task"] if cmd == "search" else [])
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert err.startswith("quiver: servers.x.env.TOKEN") and "MISSING_VAR_XYZ" in err
    assert "Traceback" not in err and err.count("\n") == 1


def test_debug_flag_keeps_the_traceback(tmp_path, monkeypatch):
    from quiver import cli
    from quiver.config import ConfigError

    with pytest.raises(ConfigError):
        cli.main(["--debug", "status", "-c", _bad_config(tmp_path, monkeypatch)])


@pytest.mark.parametrize("text,needle", [("servers: [unclosed", "not valid YAML"), (None, "cannot read config")])
def test_unreadable_or_invalid_yaml_is_a_config_error(tmp_path, capsys, text, needle):
    from quiver import cli

    p = tmp_path / "q.yaml"
    if text is not None:
        p.write_text(text)
    with pytest.raises(SystemExit) as e:
        cli.main(["status", "-c", str(p)])
    assert e.value.code == 2 and needle in capsys.readouterr().err


def test_bugs_still_raise(monkeypatch):
    from quiver import cli

    def boom(args):
        raise RuntimeError("a bug")

    monkeypatch.setattr(cli, "cmd_status", boom)
    with pytest.raises(RuntimeError):
        cli.main(["status"])


@pytest.mark.parametrize("argv", [["status"], ["approve"], ["expand", "--use-default-endpoint"]])
def test_one_shot_cli_commands_do_not_supervise(argv, tmp_path, monkeypatch):
    from quiver import cli, gateway

    monkeypatch.setenv("QUIVER_HOME", str(tmp_path))
    seen = {}

    class Stop(Exception):
        pass

    class FakeGateway:
        def __init__(self, config, *a, **kw):
            seen.update(kw)
            raise Stop

    monkeypatch.setattr(gateway, "Gateway", FakeGateway)
    with pytest.raises(Stop):
        cli.main(argv)
    assert seen.get("supervise") is False
