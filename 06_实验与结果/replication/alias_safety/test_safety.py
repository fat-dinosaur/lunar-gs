"""Analytic fixtures, independent of all generated challenge records."""
import pytest

from evidence import (FULL, MASK, NAMES, certify, contains, flag, freeze, line_mask,
                      possible, region)
from evaluate_holdout import check_subset
from archive import gate


def streams(candidates):
    return freeze(dict(methods={k: dict(peaks=candidates) for k in NAMES}))


def test_monotone_on_survivor_masks():
    s = streams([[2., 0.7, 0.96], [230., 0.7, 0.70]])
    c = certify(s)
    assert check_subset(c) == 27 and c.decide() == s[-1][0]
    assert c.decide(flag(4)) is None
    assert c.decide(flag(4) | flag(3)) == c.decide(MASK)
    assert c.decide(line_mask(s, 0., None)) is None
    with pytest.raises(ValueError):
        c.decide(-1)


def test_wrong_after_removing_runner_up():
    raw = [(120., 0., 0.99), (-120., 9., 0.989)]
    assert gate(raw) == "ambiguous" and gate(raw[:1]) == "ok"
    s = streams(raw)
    c = certify(s)
    assert c.reason == "ambiguous"
    assert c.decide(line_mask(s, 0., 0.)) is None
    assert check_subset(c) == 27


def test_unseen_rank_and_missing_support():
    x = [(100.*i, 0., 0.98-i*0.001) for i in range(5)]
    assert possible(x, 0.005, 0.10) == (FULL,)
    assert certify(streams(x)).decide() is None
    assert certify(streams(x[:1])).reason == "incomplete"
    assert certify(streams([])).decide() is None


def test_family_quorum_and_outer_box():
    narrow = streams([(7., 0.4, 0.99), (500., 0., 0.4)])
    broad = streams([(7., 0.4, 0.99), (500., 0., 0.988)])
    s = broad[:2]+narrow[2:]
    assert contains(region(s, 1), (500., 0.)) and not contains(region(s, 2), (500., 0.))
    assert certify(s, 1).decide() is None
    assert certify(s, 2).decide() == narrow[4][0]
    assert contains(region(s, 2), (7., 0.4))


def test_universal_coverage_counterexample():
    # If every proposal list hides the actual alternative, identifiability
    # from the observed archive alone is impossible.
    s = streams([(312., 0., 0.9999), (612., 23., 0.54)])
    c = certify(s)
    assert c.decide() == (312., 0., 0.9999)
    assert contains(c.boxes, (312., 0.)) and not contains(c.boxes, (0., 0.))


def test_archive_integrity():
    with pytest.raises(ValueError):
        streams([(0., 0., 0.2), (52., -1., 0.8)])
    with pytest.raises(ValueError):
        streams([(0., float("nan"), 0.9)])
