"""Synthetic checks, offline. The public sample can be checked with --fetch --verify."""
from io import BytesIO

import numpy as np
import pytest

import sample
from sample import Camera, PLAN
from benchmark import footprints, score
from stereo import select, sweep


def rig():
    k = np.array([[80., 0, 32], [0, 80, 32], [0, 0, 1]])
    return tuple(Camera(k, np.eye(3), np.array([x, 0, 2.])) for x in (0., 1.))


def test_geometry_and_boundary():
    a, b = rig()
    uv = np.array([[8, 10], [20, 20], [25, 30]])
    p = a.C + a.directions(uv) * 10.
    assert np.allclose(a.project(p)[0], uv)
    assert np.allclose(b.project(p)[0], uv - [8, 0])
    # First pixel centre is in frame but part of its footprint lies outside.
    assert footprints(a, b, uv, 10., (64, 64), 3).tolist() == [False, True, True]


def test_image_only_plane():
    left = np.random.default_rng(18).uniform(0, 255, (64, 64, 3))
    right = np.zeros_like(left)
    right[:, :-8] = left[:, 8:]
    config = dict(PLAN["matcher"], levels=16, near_multiple=5, far_multiple=20,
                  patch_radius_px=3)
    uv, raw, retained, _ = sweep(rig(), [left, right], config, 1, ["AA"])
    use = uv[:, 0] >= 16
    assert np.allclose(raw["AA"][use], 10.)
    assert np.allclose(retained["AA"][use], 10., atol=.15)


def test_bad_geometry():
    buf = BytesIO()
    np.savez(buf, intrinsics=np.eye(3), cam2world=np.diag([1, 1, -1, 1]))
    with pytest.raises(ValueError, match="improper rotation"):
        Camera.read(buf.getvalue())


def test_reject_bad_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(sample, "CACHE", tmp_path)
    bad = dict(PLAN["ranges"][0], first=0, last=3)
    (tmp_path / bad["file"]).write_bytes(b"junk")
    with pytest.raises(ValueError, match="invalid cache"):
        sample.part(bad, False)


def test_no_full_download_on_range_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(sample, "CACHE", tmp_path)
    reply = BytesIO()
    reply.status = 200
    monkeypatch.setattr(sample, "urlopen", lambda *a, **kw: reply)
    with pytest.raises(ValueError, match="byte range"):
        sample.part(PLAN["ranges"][0], True)
    assert not list(tmp_path.iterdir())


def test_abstain_and_keep_full_support():
    curve = np.array([[-np.inf] * 7, [1., .1, .7, 1., .7, .3, .2],
                      [.0, .1, .7, 1., .7, .3, .2]])
    raw, z, counts = select(curve, np.arange(1, 8), PLAN["matcher"])
    assert counts["attempted"] == 3 and counts["accepted"] == 1
    assert np.isnan(z[:2]).all() and z[2] == .25
    result = score(rig()[0], np.array([[0, 0], [1, 0], [2, 0]]),
                   np.full((1, 3), .25), {"raw": raw, "fit": z},
                   {"pair": ["raw", "fit"]}, 1.)["pair"]
    assert result["n_target"] == 3 and result["n_common"] == 1
    assert result["methods"]["fit"]["coverage"] == 1/3
    assert result["methods"]["raw"]["own"]["rmse"] > 0
    assert result["methods"]["raw"]["common"]["rmse"] == 0
