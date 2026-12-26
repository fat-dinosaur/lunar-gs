"""R006. All geometry is synthetic. No imports from the model under review."""
from pathlib import Path
import argparse
import hashlib
import json
import platform

import numpy as np
from numpy.linalg import norm
import scipy

from limits import constrained, ray_bounds, joint_threshold
from anchors import designs, line_designs
from render import compare_splats, joint_render

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
COEFF = ROOT / "01_基础知识/affine_a11/coefficients.json"
REFERENCE = ROOT / "01_基础知识/height_gauge/affine.json"


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def geometry():
    data = json.loads(COEFF.read_text(encoding="utf8"))
    names = data["pairs"]["2011"] + data["pairs"]["2013"]
    a = np.array([data["cameras"][i]["A"] for i in names])
    # Ray in physical coordinates, normalized to a 1 m rise.
    rays = np.cross(a[:, 0], a[:, 1])
    rays /= rays[:, -1:]
    g = a @ rays[0]
    d = rays[0, :2] - rays[:, :2]
    return names, a, rays, g, d


def sample():
    t = np.pi * np.arange(16) / 8
    x = np.vstack(([0., 0.], *[r * np.vstack([np.cos(t), np.sin(t)]).T
                               for r in [4., 8., 12., 16.]]))
    z = np.repeat([-2., -1.875, -1.5, -.875, 0.], [1, 16, 16, 16, 16])
    ell = np.zeros(65)
    ell[0], ell[49:] = -1., 1/16
    return x, z, ell


def system(u, g, masks=None):
    """Stack independent residual rows after QR elimination of the nuisance."""
    n = u.shape[1]
    if masks is None:
        masks = [np.arange(n)] * len(g)
    blocks = []
    for xy, direction, idx in zip(u, g, masks, strict=True):
        basis = np.c_[np.ones(len(idx)), xy[idx]]
        assert np.linalg.matrix_rank(basis) == 3
        q, _ = np.linalg.qr(basis, mode="complete")
        # The displacement is parallel to g. The cross component vanishes.
        blocks.append(norm(direction) * q[:, 3:].T @ np.eye(n)[idx])
    return np.vstack(blocks)


def sharp(operator, contrasts, delta=.02):
    """SVD in height space. Each minimum is checked using an explicit vector."""
    _, s, vt = np.linalg.svd(operator, full_matrices=True)
    rank = int(np.sum(s > 1e-11))
    n = operator.shape[1]
    out = {}
    for key, l in contrasts.items():
        coeff = vt @ l
        blind = norm(coeff[rank:])
        if blind > 1e-11:
            optimum = 0.
            h = delta * (vt[rank:].T @ coeff[rank:]) / blind**2
        else:
            inv = coeff[:rank] / s[:rank]
            optimum = delta / norm(inv)
            h = delta * (vt[:rank].T @ (inv / s[:rank])) / (inv @ inv)
        np.testing.assert_allclose([l @ h, norm(operator @ h)], [delta, optimum],
                                   atol=1e-9, rtol=0)
        out[key] = dict(null_component=blind, min_norm_px=optimum,
                        witness_span_m=np.ptp(h))
    padded = np.pad(s, (0, n-len(s)))
    return dict(height_nullity=n-rank, singular_tail_px_per_m=padded[-5:], targets=out)


def image(a, ray, x, z):
    xyz = np.c_[x, np.zeros(len(x))] + z[:, None] * ray
    return (a @ xyz.T).swapaxes(1, 2)


def sparse(a, ray, g, d, x, ell):
    # 16 common ties and 3 different interior points, one per secondary.
    pos = np.vstack([x[-16:], x[[0, 1, 5]]])
    masks = [np.r_[0:16, 16+j] for j in range(3)]
    l = ell[np.r_[49:65, 0:3]]
    out = []
    for eps, expected in [(0., 3), (1e-4, 1), (.01, 1), (.1, 1), (1., 1)]:
        z = np.r_[eps * (-1.)**np.arange(16), -2., -1.5, -1.]
        u = image(a, ray, pos, z)
        op = system(u, g, masks)
        result = sharp(op, {"depth": l})
        assert result["height_nullity"] == expected
        for m in masks:
            assert np.linalg.matrix_rank(np.c_[np.ones(len(m)), pos[m], z[m]]) == 4
        result["tie_amplitude_m"] = eps
        result["min_rms_px"] = result["targets"]["depth"]["min_norm_px"] / np.sqrt(51.)
        out.append(result)
        if not eps:
            # Same tilt for all, but no single common scale.
            c = .01 * d[0] / (d[0] @ d[0])
            h = pos @ c
            h[16:] += z[16:] * (d @ c)
            gradients = []
            for i, m in enumerate(masks):
                field = np.outer(g[i], np.linalg.solve(a[i, :, :2].T, c))
                gradients.append(norm(field, 2))
                np.testing.assert_allclose(u[i, m] @ field.T, np.outer(h[m], g[i]),
                                           rtol=0, atol=1e-12)
            np.testing.assert_allclose(l @ h, .02, rtol=0, atol=1e-12)
            result["hidden_depth_change_m"] = l @ h
            result["forward_gradients"] = gradients
            result["scale_changes"] = d @ c
    return out


def diagnostics(a, ray, g, d, x, z, ell):
    rows = []
    for k in (2, 3, 4):
        lines = a[:k, 1]
        v = np.linalg.pinv(lines[:, :2]) @ (-lines[:, 2])
        rows.append(dict(views=k, free_reference_rms_line_px=norm(lines @ np.r_[v, 1.])/np.sqrt(k),
                         fixed_reference_line_px=g[1:k, 1]))
    # Two different lengths along one axis. Affine span includes zero.
    d0 = np.array([[1., 0.], [2., 0.]])
    u = np.array([x + z[:, None] * vec for vec in d0])
    test = sharp(system(u, d0), {"depth": ell})
    assert test["height_nullity"] == 2 and test["targets"]["depth"]["min_norm_px"] > 0
    # All optical axes together with uncalibrated reference image scale.
    xyz = np.c_[x, np.zeros(len(x))] + z[:, None]*ray
    before = a @ xyz.T
    scale_err = np.max(abs(a @ (1.01*xyz.T)/1.01 - before))
    assert scale_err < 1e-9
    return dict(column_only=rows, parallel_different_lengths=test,
                free_reference_scale_max_px=scale_err,
                baseline_affine_singular=np.linalg.svd(d[2:] - d[1], compute_uv=False))


def compute():
    names, a, rays, g, d = geometry()
    x, z, ell = sample()
    tests = []
    side = np.zeros_like(z)
    side[0], side[-1] = -1., 1.
    for shape in (z, z*0):
        for m in (1, 2, 3):
            sub = slice(1, m+1)
            u = image(a[sub], rays[0], x, shape)
            op = system(u, g[sub])
            result = sharp(op, {"depth": ell, "side": side, "mean": np.ones(65)/65})
            result.update(views=m+1, depth_m=ell@shape,
                          constrained=constrained(u, g[sub], ell, shape))
            assert result["height_nullity"] == (4-m if shape[0] else 3)
            tests.append(result)
    splat = compare_splats(a[:2], rays[:2], g[1], x, z)
    u = image(a[1:2], rays[0], x, z)[0]
    out = dict(cameras=names, g_px_per_m=g, d=d, geometry=tests,
               limits=diagnostics(a, rays[0], g, d, x, z, ell),
               partial_overlap=sparse(a[1:], rays[0], g[1:], d[1:], x, ell),
               ray_uncertainty=ray_bounds(g[1:], z, ell),
               joint=joint_threshold(a, rays, d, x, z),
               controls=designs(u, g[1], z, ell), along_line=line_designs(g[1]), render=splat)
    out["four_view_render"] = joint_render(a, rays, d, out["joint"][-1]["angular_optimum"]["witness_c"])
    # Compare only after computing. Use author numbers solely as check targets.
    ref = json.loads(REFERENCE.read_text(encoding="utf8"))
    deviations = []
    for item, expected in zip(tests, ref["depth_certificate"], strict=True):
        deviations.extend([item["targets"]["depth"]["min_norm_px"] - expected["min_norm_px"],
                           item["constrained"]["old_floor_px"] - expected["constrained_lower_norm_px"]])
    for i, row in enumerate(out["limits"]["column_only"]):
        prior = ref["profiles"][i]["column_shift_free_reference"]
        deviations.append(row["free_reference_rms_line_px"] - prior["rms_line_px"])
    for group in ("splat", "splat_distinct_depths"):
        for name, val in zip(names[:2], splat[group], strict=True):
            for key, prior in ref[group][name].items():
                deviations.append(val[key]-prior)
    out["comparison"] = dict(values=len(deviations), max_absolute=max(map(abs, deviations)))
    assert max(map(abs, deviations)) < 1e-9
    files = [COEFF, REFERENCE, HERE/"protocol.md", *sorted(HERE.glob("*.py"))]
    out["sha256_lf"] = {str(p.relative_to(ROOT).as_posix()): digest(p) for p in files}
    out["versions"] = [platform.python_version(), np.__version__, scipy.__version__]
    return out


def native(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value))


def verify(obj, ref):
    if isinstance(ref, dict):
        assert set(obj) == set(ref)
        for key in ref:
            if key != "versions":
                verify(obj[key], ref[key])
    elif isinstance(ref, list):
        for val, prev in zip(obj, ref, strict=True):
            verify(val, prev)
    elif isinstance(ref, float):
        np.testing.assert_allclose(obj, ref, atol=1e-9, rtol=1e-7)
    else:
        assert obj == ref, (obj, ref)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true")
    options = parser.parse_args()
    if not __debug__:
        raise RuntimeError("run with Python assertions enabled")
    buf = json.dumps(compute(), default=native, indent=2, allow_nan=False, ensure_ascii=False)
    target = HERE / "evidence.json"
    if options.save:
        target.write_text(buf + "\n", encoding="utf8", newline="\n")
        print("R006 saved")
    else:
        verify(json.loads(buf), json.loads(target.read_text(encoding="utf8")))
        print("R006 checks and snapshot OK")
