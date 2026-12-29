"""Example requests follow the tool's current description (bug audit #28)."""

import json
import re

from quiver.catalog import ToolRecord
from quiver.expand import Expander


class StubExpander(Expander):
    def __init__(self, path):
        super().__init__(path)
        self.prompts = []

    def _chat(self, prompt):
        self.prompts.append(prompt)
        names = re.findall(r'^- "([^"]+)"', prompt, re.MULTILINE)
        return json.dumps({n: [f"example for {n} v{len(self.prompts)}"] for n in names})


def test_changed_description_gets_new_examples_and_old_ones_go(tmp_path):
    ex = StubExpander(tmp_path / "x.json")
    old = ToolRecord("gh", "list_issues", "List issues.")
    assert ex.generate([old]) == 1
    assert ex.generate([old]) == 0  # unchanged: nothing to do
    new = ToolRecord("gh", "list_issues", "List issues and pull requests.")
    ex.apply([new])
    assert new.expansions == ["example for gh__list_issues v1"]  # old ones still help search meanwhile
    assert ex.generate([new]) == 1  # the CLI's default run regenerates it
    assert list(ex.cache) == [ex.key_for(new)]  # stale examples were dropped
    ex.apply([new])
    assert new.expansions == ["example for gh__list_issues v2"]
    assert ex.generate([new], refresh=True) == 1


# ---------------------------------------------------------------- E2E 4.5 explicit egress

def test_no_endpoint_means_nothing_is_sent(tmp_path, monkeypatch):
    import pytest

    from quiver.errors import QuiverError

    monkeypatch.delenv("QUIVER_LLM_BASE_URL", raising=False)
    ex = Expander(tmp_path / "x.json")
    assert ex.base is None
    with pytest.raises(QuiverError, match="--use-default-endpoint"):
        ex.generate([ToolRecord("gh", "list_issues", "List issues.")])


def test_cli_expand_refuses_without_an_endpoint(tmp_path, monkeypatch, capsys):
    import pytest

    from quiver import cli

    monkeypatch.delenv("QUIVER_LLM_BASE_URL", raising=False)
    monkeypatch.setenv("QUIVER_HOME", str(tmp_path))
    with pytest.raises(SystemExit) as e:
        cli.main(["expand", "--demo"])
    assert e.value.code == 2 and "QUIVER_LLM_BASE_URL" in capsys.readouterr().err


def test_endpoint_is_announced_before_sending(tmp_path, monkeypatch):
    monkeypatch.setenv("QUIVER_LLM_BASE_URL", "http://llm.local/v1")
    ex = StubExpander(tmp_path / "x.json")
    seen = []
    ex.generate([ToolRecord("gh", "a", "A.")], on_send=lambda k: seen.append((k, ex.egress(), len(ex.prompts))))
    assert seen == [(1, f"http://llm.local/v1/chat/completions (model {ex.model})", 0)]
