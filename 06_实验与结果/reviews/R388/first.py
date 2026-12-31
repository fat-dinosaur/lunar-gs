"""12 physical ray samples per eye. Recreate the preregistered test."""
from pathlib import Path
import sys
from io import BytesIO
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]/"05_算法代码"/"ellipsoid_gs"))
import rayfit80 as ray

CAM = ray.Camera()
PEAK = np.array([80., -40., 40.])
RHO = [.2, .85, .995]


def xyz_cov(rho):
    return CAM.lift(PEAK, ray.cov3(2.5, 2., 1.75, .15, -.1, rho))


def probes(xyz, c):
    return np.array([ray.ray_value(CAM, xyz, c, ray.PROBES+[u, -40.], k)
                     for k, u in enumerate([80., 40.])])


def reload(xyz, c):
    buf = BytesIO()
    np.savez(buf, **ray.one_state(xyz, c))
    buf.seek(0)
    f = ray.field.read(buf)
    return f["xyz"][0], ray.field.covariance(f["quat"], f["scale"])[0]


def main():
    rng = np.random.default_rng(388)
    first, tangent = [], []
    for rho in RHO:
        xyz, c = xyz_cov(rho)
        obs = probes(xyz, c)
        h = []
        for i in [0, 1]:
            j = CAM.matrix(xyz)[[i, 2]]
            w = np.linalg.inv(j @ c @ j.T)
            h.append(np.exp(-.5*((ray.PROBES @ w)*ray.PROBES).sum(-1)))
        tangent.append(h)
        mono = ray.pairs(obs[0])
        rec = ray.stereo_pairs(obs, PEAK[2])
        new = reload(*CAM.lift(PEAK, ray.cov3(*rec)))
        q = probes(*new)
        single_err = abs(np.sqrt(mono[2].mean())/(2*np.sqrt(1-rho*rho)/40)-1)
        zoom = ray.ray_value(CAM, xyz*1.5, c*2.25, ray.PROBES+[80., -40.], 0)
        print("ideal", rho, "depth", single_err, "rho", abs(rec[-1]-rho),
              "reproject", abs(obs-q).max(), "zoom", abs(obs[0]-zoom).max())
        draws = []
        for _ in range(100):
            sample = obs+rng.normal(0., .001, obs.shape)
            eta = cor = np.nan
            try:
                v = ray.pairs(sample[0])[2].mean()
                if v > 0:
                    eta = v
                s = ray.stereo_pairs(sample, PEAK[2])
                if abs(s[-1]) < 1:
                    cor = s[-1]
            except (ValueError, np.linalg.LinAlgError):
                pass
            draws.append([eta, cor])
        first.append(np.array(draws))
    print("common linearized views", np.ptp(tangent, axis=0).max())
    for rho, draws in zip(RHO, first, strict=True):
        eta, est = draws.T
        ok = abs(np.sqrt(eta)/(2*np.sqrt(1-rho*rho)/40)-1) < .2
        print("noisy", rho, "success mono / rho", ok.sum(), (abs(est-rho) < .1).sum(),
              "reject mono / rho", np.isnan(draws).sum(0))


if __name__ == "__main__":
    main()
