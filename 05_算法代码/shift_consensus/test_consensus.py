"""Analytic cases for the candidate-set implementation, no experiment data."""
import numpy as np
import pytest

from . import fit_consensus, project_bounds, support_count


def call(q, *, line=None, score=None, positions=None, **kwargs):
    q = np.asarray(q, float)
    n = len(q)
    if score is None:
        score = np.where(np.isnan(q), np.nan, 0.5)
    if line is None:
        line = np.linspace(0., 10., n)
    if positions is None:
        positions = np.column_stack((np.arange(n)*100., np.zeros(n)))
    return fit_consensus(q, score, line, positions, line_range=(0., 10.), **kwargs)


def test_periodic_hole_and_score_reversal():
    offsets = [[1., 14.]]*8
    result = call(offsets, score=[[0.2, 0.95]]*8, max_drift=0.)
    swapped = call(offsets, score=[[0.95, 0.2]]*8, max_drift=0.)
    for r in (result, swapped):
        assert not r["accepted"] and r["reason"] == "ambiguous"
        assert np.isnan(r["offset_px"]) and np.isnan(r["slope"])
        assert support_count(r, 7., 0.) == 0
        assert support_count(r, 1., 0.) == support_count(r, 14., 0.) == 8
        assert abs(r["diameter"]-13.22) < 1.e-12
        np.testing.assert_allclose(r["witness_bd"], [[0.89, 0], [14.11, 0]])
    assert result["max_consensus"]["offset_px"] == 14.
    assert swapped["max_consensus"]["offset_px"] == 1.


def test_exact_endpoint_ranges_and_failure_budget():
    result = call([[0.31]]*3+[[0.91]]*3, line=[0.]*3+[10.]*3,
                  max_bad=1, localization=0.04, jitter=0.01)
    assert result["accepted"] and result["min_bad_for_escape"] == 3
    np.testing.assert_allclose([result["offset_px"], result["slope"],
                                result["worst_error"], result["instantaneous_bound"]],
                               [0.61, 0.06, 0.05, 0.06])
    np.testing.assert_allclose(project_bounds(result, [0, 5, 10]),
                               [[0.26, 0.36], [0.56, 0.66], [0.86, 0.96]])
    with pytest.raises(ValueError):
        project_bounds(result, [-1])


def test_nearby_chains_and_exact_copies_are_one_vote():
    positions = np.array([[i*100., 0.] for i in range(6)] +
                         [[i*0.08, 300.] for i in range(80)] + [[0., 300.]]*200)
    result = call([[1.]]*6+[[14.]]*280, positions=positions,
                  max_bad=1, separation=0.1, max_drift=0.)
    assert result["groups"] == 7 and result["max_support"] == 6
    assert result["accepted"] and result["offset_px"] == pytest.approx(1.)


def test_empty_groups_count_against_budget():
    q = [[0.5]]*5+[[np.nan]]*2
    assert call(q, max_bad=2, max_drift=0.)["accepted"]
    rejected = call(q, max_bad=1, max_drift=0.)
    assert rejected["groups"] == 7 and rejected["required_support"] == 6
    assert rejected["reason"] == "empty"
    assert call([[np.nan]]*8)["reason"] == "empty"
    assert call([[1.]])["reason"] == "insufficient"


def test_zero_width_supported_center_must_be_in_set():
    q = [[-0.12, 0.12]]*9
    opts = dict(max_drift=0., localization=0., jitter=0.)
    accepted = call(q, limit=0.25, **opts)
    assert accepted["accepted"] and accepted["support"] == 9
    assert accepted["worst_error"] == pytest.approx(0.24)
    assert abs(accepted["offset_px"]) == pytest.approx(0.12)
    assert call(q, limit=0.20, **opts)["reason"] == "unsupported_center"


def test_prior_and_dense_grid_enclosure():
    # Brute-force grid check independent of the boundary intersections.
    q = np.array([[0.1, 0.8], [0.17, 0.58], [0.32, 0.54],
                  [0.4, 0.36], [0.48, 0.19], [0.55, 0.05]])
    r = call(q, max_bad=1, max_abs=0.48, max_drift=0.45)
    t = np.linspace(-1., 1., len(q))
    b, d = np.meshgrid(np.linspace(-0.48, 0.48, 121), np.linspace(-0.45, 0.45, 91))
    points = b[:, :, None]+d[:, :, None]*t
    distance = np.abs(points[:, :, :, None]-q).min(axis=3)
    keep = (distance <= 0.11).sum(axis=2) >= 5
    assert keep.any() and not r["accepted"]
    for row, sign in enumerate((-1., 1.)):
        values = (b+sign*d)[keep]
        low, high = r["envelope"][row]
        assert low-1.e-10 <= values.min() and high+1.e-10 >= values.max()
    for intercept, change in r["vertices_bd"]:
        assert support_count(r, intercept, change/5.) >= 5
    assert support_count(r, 0.49, 0.) == 0


def test_missing_shape_nonfinite_and_invalid_configuration():
    for options in (dict(score=[[1.2]]*8), dict(score=[[np.nan]]*8),
                    dict(line=[11.]*8), dict(max_bad=True), dict(max_drift=-0.1),
                    dict(separation=-1.), dict(positions=np.ma.array(np.zeros((8, 2))))):
        with pytest.raises(ValueError):
            call([[0.2]]*8, **options)
    with pytest.raises(ValueError):
        call([[np.inf]]*8)
