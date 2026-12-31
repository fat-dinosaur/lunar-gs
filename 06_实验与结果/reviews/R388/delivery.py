"""New inputs only. Read the predeclared criteria in DELIVERY_PLAN.md."""
from pathlib import Path
import runpy
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
grid = runpy.run_path(str(HERE/"grid.py"))
lab, ray = grid["lab"], grid["ray"]


def scene(d, rho):
    cam = ray.Camera()
    center = [d/2+.36, -.29, d]
    xyz, cov = cam.lift(center, ray.cov3(4.5, 5., 3.5, .12, -.16, rho))
    return cam, xyz, cov


def observe(d, rho):
    cam, xyz, c = scene(d, rho)
    px, eye = lab["grid"](cam, xyz)
    g = np.zeros_like(eye)
    for dx in [-.375, -.125, .125, .375]:
        for dy in [-.375, -.125, .125, .375]:
            g += ray.ray_value(cam, xyz, c, px+[dx, dy], eye)/16.
    return cam, ray.Observations(px, eye, .15+.7*g, .005)


def verify(cam, obs, fit, status):
    payload = ray.pack(cam, fit, status)
    state, tag, picture = ray.reread(payload, obs)
    actual = ray.field.covariance(state["quat"], state["scale"])[0]
    xyz = state["xyz"][0]
    assert tag == status
    error = max(abs(xyz-fit["xyz"]).max(), abs(actual-fit["cov"]).max())
    if status != "TANGENT_PRIOR" and status != "ewa":
        error = max(error, abs(fit["pred"]-picture).max())
    assert error < 1e-7
    return (xyz, actual, error, float(np.sqrt(np.mean((picture-obs.y)**2))))


def predict(cam, obs):
    rival = {arm: ray.estimate(cam, obs, arm) for arm in ("ray", "ewa", "thin", "screen")}
    chosen, status = ray.choose(obs, rival["ray"], rival["thin"], rival["ewa"])
    out = {arm: verify(cam, obs, fit, arm) for arm, fit in rival.items()}
    out[status] = verify(cam, obs, chosen, status)
    return out


def score(key, result):
    d, rho, seed, arm = key
    xyz, c, err, rms = result
    cam, m, ref = scene(d, rho)
    j = cam.matrix(xyz)
    s = ray.project(j @ c @ j.T)
    v0 = 1/np.linalg.inv(ref)[2, 2]
    v = 1/np.linalg.inv(c)[2, 2]
    row = dict(d=d, rho=rho, seed=seed, arm=arm, relcov=np.linalg.norm(c-ref)/np.linalg.norm(ref),
               relv=abs(v/v0-1), center_mm=np.linalg.norm(xyz-m)*1e3,
               relz=abs(xyz[2]/m[2]-1), match_px=abs(rho*5/4.5-s[-1]*s[1]/s[0]),
               reload=err, photo=rms)
    return {k: format(v, ".10g") if isinstance(v, (float, np.floating)) else v
            for k, v in row.items()}


def main():
    if not __debug__ or sys.argv[1:] not in ([], ["--freeze"]):
        raise SystemExit("enable assertions, optional --freeze")
    seal = {}
    for d in (30, 240):
        for rho in (.5, .90, .999):
            cam, clean = observe(d, rho)
            for seed in range(3980, 3985):
                obs = lab["noisy"](clean, seed)
                for arm, estimate in predict(cam, obs).items():
                    seal[d, rho, seed, arm] = estimate
    rows = [score(key, val) for key, val in seal.items()]
    grid["check"](HERE/"delivery.csv", rows, bool(sys.argv[1:]))
    for d in (30, 240):
        for rho in (.5, .90, .999):
            group = [r for r in rows if int(r["d"]) == d and float(r["rho"]) == rho]
            print(d, rho, "measured", sum(r["arm"] == "MEASURED_CANDIDATE" for r in group))
            for method in dict.fromkeys(r["arm"] for r in group):
                data = [r for r in group if r["arm"] == method]
                print(method, len(data), *(f"{np.median([float(a[k]) for a in data]):.5g}"
                      for k in ["relcov", "relv", "center_mm", "match_px"]))
    print("max reload", max(float(r["reload"]) for r in rows))


if __name__ == "__main__":
    main()
