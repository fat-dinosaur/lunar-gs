"""人工解析和整场文件验收。只在本工作树忽略目录生成测试文件。"""
from pathlib import Path
import hashlib
import json
from math import cos, sin, pi, exp
import sys
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_field as vf
from negative.test_schema import run

WORK = HERE.parents[2]/"local"/"R334"
F, B = 2073.606492738691, 0.30156027102057065
CX, CY = 640.2096481323242, 192.082389831543


def near(a, b, atol=1e-11):
    np.testing.assert_allclose(a, b, rtol=0, atol=atol)


def analytic():
    k = 10./F
    c, t = cos(pi/8), sin(pi/8)
    q = np.array([[c, 0, 0, t], [c, 0, 0, -t]])
    s = k*np.tile([3., 1., 2.], (2, 1))
    x = np.tile([0., 0., 10.], (2, 1))
    (left, right), d, _ = vf.geometry(x, s, q)
    near(d, 62.53173359402946)
    near(left[1], [[[5, 4], [4, 5]], [[5, -4], [-4, 5]]])
    near(right[1][:, 0, 0], 5.00363754388232)
    for i, ideal in enumerate((exp(-1/9), exp(-1))):
        state = np.array([[[0., 1.]], [[0., 1.]]])
        vf.mix(state, left[0][i:i+1], left[1][i:i+1], np.ones(1), np.ones(1), [(CX+1, CY+1)])
        near(state[:, 0, 0], [ideal, exp(-1/(9.3 if i == 0 else 1.3))])

    # +Y active sends the long X axis towards -Z. The covariance xz is negative.
    x[:] = [B/2, 10/16, 10.]
    q = q[:, [0, 1, 3, 2]]
    s = s[:, [0, 2, 1]]
    views, _, _ = vf.geometry(x, s, q)
    for i, (uv, cov, _) in enumerate(views):
        a, y = (1-2*i)*B/20., 1./16
        near(uv, np.tile([CX+F*a, CY+F*y], (2, 1)))
        for n, sign in enumerate((1., -1.)):
            cross = (4*sign+5*a)*y
            near(cov[n], [[5+8*sign*a+5*a*a, cross], [cross, 4+5*y*y]])
    # Direct central differences on a generic, non-axis quaternion.
    q = np.array([[2., -4., 3., 1.]])/np.sqrt(30.)
    from scipy.spatial.transform import Rotation
    axes = Rotation.from_quat(q[0, [1, 2, 3, 0]]).as_matrix()
    S = axes @ np.diag(s[0]**2) @ axes.T
    v, _, _ = vf.geometry(x[:1], s[:1], q)
    near(vf.ellipsoid(s[:1], -q)[0][0], S, 1e-17)
    for eye, (_, cov, _) in zip((0., B), v):
        def pin(a):
            return F*(a[:2]-[eye, 0.])/a[2]+[CX, CY]
        steps = np.eye(3)*.0001
        J = np.array([(pin(x[0]+h)-pin(x[0]-h))/.0002 for h in steps]).T
        near(J @ S @ J.T, cov[0], 2e-9)
    double, d2, _ = vf.geometry(2*x[:1], 2*s[:1], q)
    near(double[0][0], v[0][0])
    near(double[0][1], v[0][1])
    near(d2, F*B/20)
    # Different positive 3D spectra, identical two projected covariances.
    x[:] = [B/2, 0., 10.]
    scale = k*np.sqrt([[4., 4., 4.], [4.-(B/20)**2, 4., 5.]])
    twins, _, _ = vf.geometry(x, scale, np.tile([1., 0, 0, 0], (2, 1)))
    for _, cov, _ in twins:
        near(cov[0], cov[1])
        near(cov[0], np.diag([4.+4*(B/20)**2, 4.]))


def pair(z=(10., 12.)):
    z = np.asarray(z, float)
    return dict(xyz=z[:, None]*np.array([(640-CX)/F, (192-CY)/F, 1.]),
                scale=np.repeat((z*2/F)[:, None], 3, axis=1),
                quat=np.tile([1., 0, 0, 0], (2, 1)), alpha=np.array([.5, .25]),
                gray=np.array([.8, .2]), id=np.array([7, 2]),
                parent=np.array([-1, -1]), born=np.array([0, 0]))


def fixtures(root):
    index = 0

    def check(arr, expected=True, **options):
        nonlocal index
        path = root / f"fixture{index}.npz"
        index += 1
        np.savez(path, **arr)
        rec = vf.check_field(path, **options)
        assert rec["ok"] == expected, rec
        return rec

    for z, target in (((10., 12.), .425), ((10., 10.), .35)):
        x = pair(z)
        for order in (slice(None), slice(None, None, -1)):
            r = check({k: a[order] for k, a in x.items()}, initial=True)
            near(r["left"]["ideal"]["gray"][0], target)
            near(r["left"]["ideal"]["transmittance"][0], .375)
    x = pair()
    r = check(dict(x, alpha=np.array([1., 1.])))
    near(r["left"]["ideal"]["gray"][0], .8)
    near(r["left"]["plus03_cap099_min1over255"]["gray"][0], .79398)
    r = check(dict(x, alpha=np.array([.003, 0.])))
    near(r["left"]["ideal"]["gray"][0], .0024)
    near(r["left"]["plus03_cap099_min1over255"]["gray"][0], 0.)
    # True Z and Euclidean distance have reversed ordering here.
    z = np.array([10., 10.001])
    y = pair(z)
    y["xyz"][:, 0] = (np.array([1158., 1156.])-CX)*z/F
    assert np.diff(np.linalg.norm(y["xyz"], axis=1))[0] < 0
    # Project then sample using exactly the front-to-back sequence.
    ((uv, cov, _), _), _, _ = vf.geometry(y["xyz"], y["scale"], y["quat"])
    state = np.array([[[0., 1.]], [[0., 1.]]])
    vf.mix(state, uv, cov, y["alpha"], y["gray"], [(1158, 192)])
    near(state[0, 0, 0], .41561152234574467)
    # Put an analogous reversal at an actual audit pixel. File order is also reversed.
    y["xyz"][:, 0] = (np.array([960., 957.])-CX)*z/F
    y["xyz"][:, 1] = (96.-CY)*z/F
    assert np.diff(np.linalg.norm(y["xyz"], axis=1))[0] < 0
    r = check({k: a[::-1] for k, a in y.items()})
    near(r["left"]["ideal"]["gray"][2],
         .4+.025*exp(-4.5*(1+((96.-CY)/F)**2)/(4*(1+((957.-CX)/F)**2+((96.-CY)/F)**2))))
    assert check(dict(x, parent=np.array([2, 7])), False)["stage"] == "schema"
    assert check(dict(x, scale=np.full((2, 3), 1e-250)), False)["stage"] == "numeric"
    assert check(dict(x, xyz=np.array([[1e15, 0, 10.], [0., 0., 10.]])), False)["stage"] == "numeric"
    assert check(x, False, images=root/"fixture0.npz")["stage"] == "input"
    # Pin a transparent tail around the boundary. No transmittance reset or row loss.
    m = vf.BLOCK+3
    data = {k: np.repeat(a[:1], m, axis=0) for k, a in x.items()}
    data["id"] = np.arange(m)
    data["alpha"][:] = 0
    data["alpha"][[vf.BLOCK-1, vf.BLOCK]] = [.5, .25]
    data["gray"][vf.BLOCK] = .2
    a = check(data)
    b = check({k: v[::-1] for k, v in data.items()})
    assert a["left"] == b["left"] and a["right"] == b["right"]
    near(a["left"]["ideal"]["gray"][0], .425)
    print("mix, ties, chunk boundary, numerical rejection fixtures", index)


def full_field(root):
    # Fully synthetic. No images, scan, stereo algorithm, fitted model or training claims.
    y, x = np.indices((385, 1281), dtype=np.float64)
    x, y = x.ravel(), y.ravel()
    n = x.size
    z = 9.+x/1024+y/512
    i = np.arange(n)
    angle = (i % 11-5)*.1
    zero = np.zeros(n)
    data = dict(xyz=np.column_stack([z*(x-CX)/F, z*(y-CY)/F, z]),
                scale=(z/F)[:, None]*[.8, 1.2, .5],
                quat=np.column_stack([np.cos(angle), zero, zero, np.sin(angle)]),
                alpha=np.full(n, .42), gray=(i % 31)/30,
                id=i, parent=np.full(n, -1, dtype=np.int64), born=np.zeros(n, dtype=np.int32))
    path = root/"synth.npz"
    np.savez(path, **data)
    dest = root/"result.json"
    del data
    # Use the same active py312 interpreter for a separate CLI process.
    cmd = [sys.executable, "-I", "-B", str(HERE/"verify_field.py"), str(path),
           "--initial", "--output", str(dest)]
    subprocess.run(cmd, check=True)
    original = dest.read_bytes()
    bad = root/"empty.npz"
    bad.write_bytes(b"")
    cmd[4] = str(bad)
    collision = subprocess.run(cmd, capture_output=True)
    assert collision.returncode != 0 and dest.read_bytes() == original
    cmd[-1] = str(root/"invalid.json")
    assert subprocess.run(cmd, capture_output=True).returncode == 2
    assert not json.loads(Path(cmd[-1]).read_text(encoding="utf8"))["ok"]
    rec = json.loads(dest.read_text(encoding="utf8"))
    assert rec["field"]["n"] == n == rec["left"]["centers_in_crop"] == 493185
    assert rec["genealogy"]["roots"] == n
    assert rec["both_centers_in_crop"] == int((x-F*B/z >= -.5).sum())
    assert rec["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    print("synthetic", n, "both", rec["both_centers_in_crop"], "maxima", rec["worst"])


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    assert sys.argv[1:] in ([], ["--full"])
    WORK.mkdir(parents=True, exist_ok=True)
    print("schema", run(vf.check_field))
    analytic()
    print("rotation, finite differences, stereo degeneracy OK")
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        fixtures(Path(td))
        if sys.argv[1:]:
            full_field(Path(td))
