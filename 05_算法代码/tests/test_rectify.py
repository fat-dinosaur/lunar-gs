"""Independent geometric identities, native sampling and masking for E002."""
import numpy as np
import pytest

from lunargs import apollo, rectify
from lunargs.records import config


def cameras():
    B = np.array([[[2., .3], [.4, -1.75]], [[1.5, .03], [-.8, -2.]]])
    angles = np.radians([18., -28.])
    e = np.array([.8, -.6])
    f = np.array([.6, .8])
    k = -np.tan(angles)[:,None]*e + .07*f
    a = np.concatenate([B, B@k[:,:,None]], axis=2)
    b = np.array([[100., 150.], [120., 160.]])
    return rectify.Pair.from_cameras(b, a)


def test_exact_equality_skewed_cameras():
    pair = cameras()
    assert pair.shear == pytest.approx(.07)
    np.testing.assert_allclose(pair.angles_deg, [18, -28])
    esu = np.random.default_rng(81).normal(size=(51,3))*9
    local = pair.local(esu)
    np.testing.assert_allclose(pair.ground(local), esu, atol=1.e-13)
    for i in range(2):
        measured = pair.b[i]+esu@pair.A[i].T
        np.testing.assert_allclose(pair.native(pair.uv(local,i,64,.6),i,64,.6),
                                   measured, rtol=0,atol=1.e-10)
    assert pair.check(64,.6,12)["roundtrip_px"] < 1.e-10


def test_degenerate_pair_fails():
    p = cameras()
    for a in [np.zeros_like(p.A), np.stack([p.A[0],p.A[0]])]:
        with pytest.raises(ValueError):
            rectify.Pair.from_cameras(p.b, a)


def test_raw_lines_and_border():
    p = cameras()
    y, x = np.indices((202, 225),dtype=float)
    strip = x*2+(y+61)*3
    patch = p.ortho_patch(strip,61,0,36,.5)
    sl = p.native(np.indices(patch.shape)[::-1].transpose(1,2,0),0,36,.5)
    np.testing.assert_allclose(patch, sl @ [2,3], rtol=0,atol=1.e-8)
    with pytest.raises(ValueError):
        p.ortho_patch(strip,131,0,36,.5)
    strip[89,100] = np.nan
    with pytest.raises(ValueError):
        p.ortho_patch(strip,61,0,36,.5)


def test_four_valid_and_clipping():
    h = np.arange(16.,dtype=float).reshape(4,4)
    h[1,2] = np.nan
    values = rectify.sample(h, np.array([[0.,.5],[1.,0.],[2.,2.],[3.,3.],[-.01,.3]]))
    np.testing.assert_allclose(values, [2.,np.nan,10.,np.nan,np.nan],equal_nan=True)
    with pytest.raises(ValueError):
        rectify.radiometry(np.ones((5,5)),(1,99),(.1,.9))


def test_intersection_of_known_tilted_surface():
    p = cameras()
    radius, pitch = 1735000., .6
    origin = np.array([0., 0., radius])
    y, x = (np.indices((64,64))-31.5)*pitch
    h = .135*x-.18*y+1.3
    rays = np.array([[1., -3., radius], [-4.,1.,radius],[100., 0., radius]])
    rays /= np.linalg.norm(rays, axis=1,keepdims=True)
    target, observed = rectify.surface_radius(p,h,rays,origin,np.eye(3),pitch,12,12)
    a = np.array([.135,-.18]) @ p.basis
    # z - .135(e dot xy) + .18(f dot xy + s z) = 1.3
    normal = np.r_[-a, 1+.18*p.shear]
    expected = (origin@normal+1.3)/(rays@normal)
    np.testing.assert_array_equal(target,[True,True,False])
    np.testing.assert_allclose(observed[:2],expected[:2],rtol=0,atol=1.e-8)
    assert np.isnan(observed[2])


def test_constant_datum_offset_is_not_removed():
    cfg = config("E002")
    p, r0 = cameras(), cfg["radius_m"]
    yy, xx = np.mgrid[-5:6, -5:6]
    rays = np.column_stack((xx.ravel(),yy.ravel(),np.full(xx.size, r0, dtype=float)))
    rays /= np.linalg.norm(rays,axis=1,keepdims=True)
    ref = (r0/rays[:,2]-r0).reshape(xx.shape)+2.
    ref[2,2] = np.nan
    model = dict(origin_m=[0.,0.,r0],axes=np.eye(3))
    comp, rows = apollo.compare_native(cfg,p,model,dict(zero=np.zeros((64,64))),
        (rays,ref,yy,xx,np.full(xx.shape,10)))
    assert comp["n_common"]==120 and comp["n_edges"]==216
    assert comp["methods"]["zero"]["bias_m"]==pytest.approx(-2., abs=1.e-8)
    assert comp["methods"]["zero"]["increment_mae_m"] < 1.e-8
    assert len(rows)==121 and sum(row["common"] for row in rows)==120
    failed, _ = apollo.compare_native(cfg,p,model,dict(zero=np.full((64,64),20.)),
        (rays,ref,yy,xx,np.full(xx.shape,10)))
    assert failed["status"]=="insufficient" and "mae_m" not in failed["methods"]["zero"]


def test_real_coefficients_without_raw_files():
    cam = apollo.adapter(apollo.MODEL,"camera")
    cfg = config("E002")
    pair = rectify.Pair.from_cameras(*zip(*(cam.params(p) for p in cfg["pids"])))
    check = pair.check(64,.6,12)
    assert 29 < check["radius_m"] < 30
    assert cam.choose(2011, check["radius_m"]) == ("affine",32)
