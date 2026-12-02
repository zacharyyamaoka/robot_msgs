"""IKBranchRanking (0.18): an arm's IK order preference, every branch with an explicit rank 1..N."""

from __future__ import annotations

import pytest

from robot_msgs import load, save
from robot_msgs.manipulation import IKBranchRanking

UR = [(1, -1, 1), (1, -1, -1), (1, 1, 1), (1, 1, -1), (-1, -1, 1), (-1, -1, -1), (-1, 1, 1), (-1, 1, -1)]


def test_ranks_order_and_labels():
    r = IKBranchRanking(axes=("shoulder", "elbow", "wrist"), branches=tuple(UR), ranks=(3, 1, 2, 4, 5, 6, 8, 7))
    assert r.rank((1, -1, -1)) == 1 and r.rank((1, -1, 1)) == 3
    assert r.ordered()[:3] == ((1, -1, -1), (1, 1, 1), (1, -1, 1))
    assert r.rank((0, 0, 0)) == 9  # unlisted: after every listed branch
    assert r.label((1, -1, 1)) == "shoulder +1 · elbow -1 · wrist +1"


def test_from_order_and_with_rank():
    r = IKBranchRanking.from_order(("shoulder", "elbow", "wrist"), UR, doc="UR default")
    assert r.ranks == tuple(range(1, 9)) and r.ordered() == tuple(UR)
    moved = r.with_rank(UR[5], 1)
    assert moved.ordered()[0] == UR[5] and moved.ordered()[1:] == tuple(b for b in UR if b != UR[5])
    assert sorted(moved.ranks) == list(range(1, 9)) and r.ranks == tuple(range(1, 9))  # frozen: a new value


@pytest.mark.parametrize("kwargs", [
    {"ranks": (1, 2, 3, 4, 5, 6, 7, 7)},  # not a permutation
    {"ranks": (1, 2, 3)},  # one per branch
    {"branches": tuple(UR[:-1]) + (UR[0],)},  # a branch twice
    {"labels": ("one",)},  # one label per branch or none
])
def test_bad_tables_refuse(kwargs):
    base = {"axes": ("shoulder", "elbow", "wrist"), "branches": tuple(UR), "ranks": tuple(range(1, 9))}
    with pytest.raises(ValueError):
        IKBranchRanking(**{**base, **kwargs})


def test_round_trip(tmp_path):
    r = IKBranchRanking.from_order(("j1", "elbow", "family"), [(1, -1, 1), (1, -1, -1)], labels=("a", "b"), doc="why")
    assert IKBranchRanking.from_dict(r.to_dict()) == r
    path = tmp_path / "ranking.json"
    save(r, path)
    assert load(path) == r
