"""stdio upstreams: network settings are inherited, secrets are not; failures say why."""

import sys
from pathlib import Path

import pytest

from quiver.config import ConfigError, ServerConfig, load_config
from quiver.environment import server_environment
from quiver.upstream import UpstreamPool, root_causes

SERVER = str(Path(__file__).parent / "servers" / "mutable_server.py")
PARENT = {"HTTPS_PROXY": "http://proxy:3128", "no_proxy": "localhost", "NODE_EXTRA_CA_CERTS": "/ca.pem",
          "SSL_CERT_FILE": "/ca.pem", "GITHUB_TOKEN": "ghp_x", "AWS_SECRET_ACCESS_KEY": "s", "OPENAI_API_KEY": "k",
          "TMPDIR": "/t", "BASH_FUNC_x%%": "() { :; }", "MY_FLAG": "1"}


def test_default_passes_network_settings_and_no_secrets():
    env = server_environment({}, None, PARENT)
    assert env == {"HTTPS_PROXY": "http://proxy:3128", "no_proxy": "localhost", "NODE_EXTRA_CA_CERTS": "/ca.pem",
                   "SSL_CERT_FILE": "/ca.pem", "TMPDIR": "/t"}


def test_inherit_env_modes():
    assert server_environment({"A": "1"}, False, PARENT) == {"A": "1"}
    assert "MY_FLAG" in server_environment({}, ["MY_FLAG"], PARENT)
    assert "HTTPS_PROXY" in server_environment({}, ["MY_FLAG"], PARENT)
    everything = server_environment({}, True, PARENT)
    assert "GITHUB_TOKEN" in everything and "BASH_FUNC_x%%" not in everything  # never shell functions
    assert server_environment({"HTTPS_PROXY": "mine"}, None, PARENT)["HTTPS_PROXY"] == "mine"  # env: wins


def test_inherit_env_is_parsed(tmp_path):
    p = tmp_path / "q.yaml"
    p.write_text("servers:\n  a: {command: x, inherit_env: [MY_FLAG]}\n  b: {command: x, inherit_env: false}\n"
                 "  c: {command: x}\n")
    a, b, c = load_config(p).servers
    assert (a.inherit_env, b.inherit_env, c.inherit_env) == (["MY_FLAG"], False, None)
    p.write_text("servers:\n  a: {command: x, inherit_env: sometimes}\n")
    with pytest.raises(ConfigError, match="inherit_env"):
        load_config(p)


async def test_a_real_stdio_server_gets_proxy_settings_but_not_tokens(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:3128")
    monkeypatch.setenv("NODE_EXTRA_CA_CERTS", "/etc/ca.pem")
    monkeypatch.setenv("QUIVER_TEST_SECRET_TOKEN", "do-not-leak")
    pool = UpstreamPool([ServerConfig(name="m", command=sys.executable, args=[SERVER])], start_timeout_s=30)
    async with pool:
        names = (await pool.call("m", "env_names", {}))["structuredContent"]["result"]
    assert {"HTTPS_PROXY", "NODE_EXTRA_CA_CERTS", "PATH"} <= set(names)
    assert "QUIVER_TEST_SECRET_TOKEN" not in names


def _script(tmp_path, body):
    p = tmp_path / "srv.py"
    p.write_text(body)
    return ServerConfig(name="bad", command=sys.executable, args=[str(p)])


async def test_startup_crash_reports_the_cause_and_stderr(tmp_path, capfd):
    cfg = _script(tmp_path, "import sys\nsys.stderr.write('Traceback ...\\nImportError: cannot import name X\\n')\n"
                            "sys.exit(3)\n")
    async with UpstreamPool([cfg], start_timeout_s=20, backoff_base_s=30) as pool:
        err = pool.status()[0]["error"]
    assert "ImportError: cannot import name X" in err
    assert "unhandled errors in a TaskGroup" not in err
    assert "ImportError: cannot import name X" in capfd.readouterr().err  # still passed through


async def test_startup_timeout_shows_what_the_server_was_doing(tmp_path):
    cfg = _script(tmp_path, "import sys, time\nsys.stderr.write('npm WARN fetching registry.npmjs.org...\\n')\n"
                            "sys.stderr.flush()\ntime.sleep(30)\n")
    async with UpstreamPool([cfg], start_timeout_s=1.5) as pool:
        err = pool.status()[0]["error"]
    assert err.startswith("did not start within 2s") and "fetching registry.npmjs.org" in err


def test_root_causes_unwraps_groups():
    e = ExceptionGroup("unhandled errors in a TaskGroup", [ExceptionGroup("inner", [OSError("spawn failed")])])
    assert [str(x) for x in root_causes(e)] == ["spawn failed"]
