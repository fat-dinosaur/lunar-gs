import numpy as np
import pytest

from lunargs.sweep import estimate
from lunargs.records import compare_trials


def test_projected_constant_height():
    n=48
    x,y = np.meshgrid(np.arange(n)-23.5, np.arange(n)-23.5)
    angles=[-25,25]
    z=0.8
    frames=[]
    for a in np.deg2rad(angles):
        world_x = (x + z*np.sin(a))/np.cos(a)
        frames.append(.4 + .12*np.sin(.8*world_x+.2*y) + .08*np.cos(.33*world_x-.51*y))
    cfg={"max_abs_m":2, "increment_m":.1,"window":5}
    got=estimate(frames,angles,1.,cfg)[5:-5,5:-5]
    np.testing.assert_allclose(got,z,atol=.051)
    assert np.isnan(estimate(np.zeros_like(frames),angles,1.,cfg)).all()


def test_csv_identity_and_tail(tmp_path):
    a,b=tmp_path/"a.csv",tmp_path/"b.csv"
    a.write_text("seed,optimal_error\n17,1e-58\n")
    for row in ["17,0","18,1e-58","17,"]:
        b.write_text(f"seed,optimal_error\n{row}\n")
        with pytest.raises(ValueError):
            compare_trials(a,b)
    compare_trials(a,a)
