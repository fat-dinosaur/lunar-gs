"""Known-value tests, no development data, images, or truth readers."""
import numpy as np
import pytest

from .bindings import METHODS, PIDS, SPACING, Strip, core, rt
from .solver import distinct_rivals, native_strips, optimize


def test_bound_kernels_and_grid():
    assert rt.PIDS == PIDS == ("M1113965174RC", "M1113986482RC")
    assert core.Grid.__init__.__globals__["orbit"] is rt
    assert core.ranking.__globals__["peaks"] is core.suppressed
    assert core.initial.__globals__["peaks"] is core.peaks
    assert core.suppressed is not core.peaks
    hh, bb = core.axes(False)
    assert len(hh) == 1377 and len(bb) == 25
    assert (hh[0], hh[-1], bb[0], bb[-1]) == (-11000., 11000., -36., 36.)
    np.testing.assert_array_equal(core.LEVELS, np.arange(-80., 81., 2.))
    e, s = core.grid()
    assert e.shape == s.shape == (129, 129)
    assert e[0, 0] == s[0, 0] == -96. and e[-1, -1] == s[-1, -1] == 96.
    assert np.all(np.diff(e, axis=1) == SPACING) and np.all(np.diff(s, axis=0) == 1.5)


def test_science_margins_and_line_origin():
    data = np.broadcast_to(np.arange(400, dtype=np.float32)[:, None], (400, 5064))
    a, b = native_strips((Strip(data, 0), Strip(data, 51824)))
    assert np.isnan(a.data[:, :24]).all() and np.isnan(b.data[:, 5024:]).all()
    assert np.isfinite(data).all()
    xy = np.array([23.7, 24.4, 5022.5, 5023.6]), np.full(4, 51829.)
    np.testing.assert_allclose(b.sample(xy, -1.5), [np.nan, 3.5, 3.5, np.nan], equal_nan=True)
    assert np.isnan(b.sample((np.array([25.]), np.array([51823.])))).all()
    for bad in (Strip(data, 51825), Strip(data, -1), Strip(data, 1.5),
                Strip(data, 1, 1), Strip(data[:, :-1], 0)):
        with pytest.raises(ValueError):
            native_strips([a, bad])


def test_duplicate_challengers_and_near_peak_veto():
    q = dict(height_m=0., bias_px=0., score=0.93)
    refined = [None, dict(height_m=20., bias_px=3., score=0.929),
               dict(height_m=64., bias_px=0., score=0.91),
               dict(height_m=64.1, bias_px=0., score=0.92)]
    unique = distinct_rivals(q, refined)
    assert unique == [refined[-1]]
    assert core.veto(q, [core.Peak(**p) for p in refined if p])[0] == "local_competitor"
    assert core.veto(q, [None, core.Peak(20., 3., .9)])[0] == "unresolved_competition"
    assert core.veto(q, [core.Peak(20., 3.1, .8)])[0] == "ok"
    proposal = dict(status="ok", refined=[q])
    assert core.select(proposal, proposal) == ("no_competitor", None)


def test_local_gap_and_missing_pixels():
    cost = np.full((81, 2, 2), 0.2)
    cost[40] = .89
    cost[42, 0, 0] = .88
    cost[41, 0, 1] = .89
    cost[:, 1, 0] = np.nan
    z, _, gap = core.peaks(cost)
    assert gap[0, 0] == pytest.approx(.01) and gap[0, 1] == 0.
    assert np.isnan(z[1, 0]) and gap[1, 0] == 0.
    r = np.full((12, 12), 0.3)
    safe = core.distinct_neighbors(r, np.isfinite(r))
    assert np.isnan(safe[0]).all() and safe[1, 1] == .3
    r[5, 6] = np.nan
    assert np.isnan(core.distinct_neighbors(r, np.isfinite(r))[5, 6])


def test_affine_chart_motion_and_orientation():
    class Affine:
        @property
        def grid(self):
            return self

        @staticmethod
        def radial(e, s):
            return e, s

        @staticmethod
        def project(ray, z, diagnostics=False):
            return ray[0]+0.3*z, 2.*ray[1]-0.12*z

    e, s = core.grid()
    plane = 5.+0.1*e-0.2*s
    slope = core.geometry_motion((Affine(), Affine()), plane)
    k = np.array([.3, -.12])
    target = np.linalg.solve(np.diag([1., 2.])+np.outer(k, [.1, -.2]), k)
    np.testing.assert_allclose(slope, np.broadcast_to(target, slope.shape), atol=1.e-11)
    assert core.orientation(plane, plane, slope).all()
    z = plane.copy()
    z[:, :60] += 12.
    assert not core.orientation(z, plane, slope)[:, 59:61].any()
    assert not core.orientation(np.full_like(z, np.nan), plane, slope).any()


def test_six_surfaces_share_support_without_filling_holes():
    y, x = np.mgrid[:17, :17]
    z = np.sin(x*0.5)*0.4+np.cos(y*.3)*.6
    z[8, 8] = np.nan
    plane = np.full_like(z, -450.)
    data = .3+np.sin(x*.8-y*.2)*.1
    slopes = np.zeros((2, *z.shape, 2))
    slopes[0, ..., 0], slopes[1, ..., 0] = -.1, .35
    maps = optimize(dict(plane=plane, stereo=plane+z, residual_init_m=z,
                         images=np.stack([data, data]), slopes=slopes))
    assert maps["common"].any() and not maps["common"][8, 8]
    for k in METHODS[1:]:
        np.testing.assert_array_equal(np.isfinite(maps[k]), np.isfinite(z))
        assert np.nanmax(abs(maps[k]-maps["stereo"])) <= 2.501
        assert np.all(maps[k+"_inside"][maps["common"]])
