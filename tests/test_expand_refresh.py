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
