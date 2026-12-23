"""The list of ConViD photos: which are used, and for what."""

import csv
from collections import defaultdict

from add_convid import LIST
from common import ANSWERS


def test_no_place_is_in_two_splits():
    uses = defaultdict(set)
    with open(LIST, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["use"] != "skip"]
    for r in rows:
        uses[r["place"]].add(r["use"])
        assert r["label"] in ANSWERS
    assert all(len(u) == 1 for u in uses.values())
    assert {r["use"] for r in rows if r["label"] == "honeycombing"} == {"train", "val", "test"}
    assert len({r["file"] for r in rows}) == len(rows)
