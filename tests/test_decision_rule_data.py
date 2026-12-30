"""The blind5 set and the decision-rule data (evals/PREREG-decision-rule.md)."""

from collections import Counter

from quiver.demo import FLEET
from quiver.evals_blind5 import BLIND5


def test_blind5_has_thirty_tasks_ten_each_of_two_three_four_tools():
    assert len(BLIND5) == 30
    counts = Counter(len(need) for _, need in BLIND5)
    assert counts == {2: 10, 3: 10, 4: 10}


def test_blind5_tasks_use_demo_fleet_tools_only():
    names = {f"{s}__{t}" for s, specs in FLEET.items() for t, _, _, _ in specs}
    for _task, need in BLIND5:
        assert need and all(n in names for n in need), need
        assert len(set(need)) == len(need)


def test_blind5_tasks_are_unique():
    tasks = [t for t, _ in BLIND5]
    assert len(set(tasks)) == len(tasks)
