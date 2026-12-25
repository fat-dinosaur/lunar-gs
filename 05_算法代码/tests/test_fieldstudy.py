"""Parameter-free checks of the E004 planar controls and projected radiometry."""
import numpy as np
from lunargs import apollo, fieldstudy
from lunargs.records import config


def test_robust_plane_uses_only_eligible_cells():
    n, pitch = 64,.6
    y,x = (np.indices((n,n))-31.5)*pitch
    truth = 1.2+x*.21-y*.015
    mask = apollo.boxmask(truth.shape,12)
    observed = truth.copy()
    observed[~mask]+=50.
    observed[18:20,:]=np.nan
    est=fieldstudy.plane(observed,mask,pitch,.5,12)
    np.testing.assert_allclose(est,truth,atol=1.e-11)
    observed[30,31]=10.
    assert np.max(np.abs(fieldstudy.plane(observed,mask,pitch,.5,12)-truth))<.002
    observed[:]=np.nan
    assert np.isnan(fieldstudy.plane(observed,mask,pitch,.5,12)).all()


def test_constant_control_uses_metric_projection():
    cfg = config("E004")
    gsd = cfg["gsd_m"]
    y,x = (np.indices((64,64))-31.5)*gsd
    target = apollo.boxmask(x.shape,12)
    angles = [9.55,-31.66]
    z = 1.8
    images=[]
    for a in np.radians(angles):
        ground = (x+z*np.sin(a))/np.cos(a)
        images.append(.4+.13*np.sin(.7*ground+.12*y)+.1*np.cos(.3*ground-.52*y))
    h=fieldstudy.constant(images,angles,gsd,cfg["stereo"],target)
    np.testing.assert_allclose(h,z,rtol=0,atol=1.e-12)
    assert np.isnan(fieldstudy.constant(np.zeros_like(images),angles,gsd,cfg["stereo"],target)).all()


def test_predeclared_centres_and_paths():
    cfg = config("E004")
    assert all(p.is_file() for p in fieldstudy.MODULES)
    rows = fieldstudy.table("centres.csv")
    assert len(set(cfg["sites"]))==25 and [r["id"] for r in rows]==cfg["sites"]
    center = [r for r in rows if float(r["east_m"])==float(r["south_m"])==0.]
    assert [r["id"] for r in center] == [cfg["reuse"]]
