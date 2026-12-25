"""Finite stress tests and local sensitivities. No radiometric inputs."""
import numpy as np
from numpy.linalg import norm
from scipy.optimize import brentq

from rays import solve


def camera_info(models, L=.005, gamma=.01):
    base = models[0]
    d = models[1].k-base.k
    g = models[1].B@d
    tau = (gamma-L)/(1+gamma)
    a = np.r_[-base.k, 1.]
    b = np.r_[-models[1].k, 1.]
    altered = b+np.r_[tau*d, 0.]
    angle = lambda x, y: np.degrees(np.arctan2(norm(np.cross(x, y)), x@y))
    return dict(views=[m.cam.pid for m in models[:2]], baseline=d, g_px_per_m=g,
                baseline_angle_deg=angle(a, b), affine_angle_threshold_deg=angle(b, altered),
                slant_range_m=[m.distance for m in models[:2]],
                period_ms=[m.period*1000 for m in models[:2]],
                central_pitch_urad=[m.fov_urad for m in models[:2]],
                required_row_gradient=gamma*norm(g)/abs(g[1]),
                line_offset_1ms_px=[-.001/m.period for m in models[:2]])


class Experiment:
    def __init__(self, data):
        self.obs, self.x, self.z, self.ell = data
        self.n = len(self.obs)
        self.base = [o.nominal for o in self.obs]
        self.zero = self.calc(self.base)
        assert self.zero["best_max_gap_m"] < 1e-4

    def calc(self, rays):
        return solve(rays, self.x, self.z, self.ell)

    def one(self, idx, ray):
        rays = self.base.copy()
        rays[idx] = ray
        return self.calc(rays)

    def joint(self, changes, kind):
        return self.calc([ob.adjust(**{kind: v}) for ob, v in zip(self.obs, changes, strict=True)])

    def physical(self, kind, limit, step):
        """First-order direction and full finite replay. Orbit shift is exactly linear."""
        def derivative(scale):
            mat = []
            for i, ob in enumerate(self.obs):
                slopes = []
                for coord in scale*np.eye(3):
                    a = self.one(i, ob.adjust(**{kind: coord}))["depth_changes_m"]
                    b = self.one(i, ob.adjust(**{kind: -coord}))["depth_changes_m"]
                    slopes.append((a-b)/(2*scale))
                mat.append(np.array(slopes).T)
            return np.array(mat)

        J = derivative(step)
        diff = np.max(abs(J-derivative(step/2)))*limit
        slope = J[:, 0]
        common = slope.sum(0)
        joint = [limit*common/norm(common)]*self.n if norm(common) > 1e-10 else [np.zeros(3)]*self.n
        separate = limit*slope/norm(slope, axis=1)[:, None]
        actual = self.joint(separate, kind)
        actual_common = self.joint(joint, kind)
        predicted = limit*norm(slope, axis=1).sum()
        if kind == "shift":
            np.testing.assert_allclose(actual["depth_changes_m"][0]-self.zero["depth_changes_m"][0],
                                       predicted, atol=1e-8, rtol=0)
            np.testing.assert_allclose(actual_common["depth_changes_m"], self.zero["depth_changes_m"],
                                       atol=1e-8, rtol=0)
        return dict(unit_limit=limit, derivative_step=step, J_depth=slope,
                    half_step_max_delta_m=diff,
                    common_linear_support_m=limit*norm(common),
                    independent_linear_support_m=predicted, independent_witness=separate,
                    common_witness=joint, common_replay=actual_common, independent_replay=actual)

    def time(self, step=.001):
        out = {}
        for what, orbit, attitude in [("clock", step, step), ("orbit_time", step, 0.),
                                      ("attitude_time", 0., step)]:
            plus = [ob.timed(orbit, attitude) for ob in self.obs]
            minus = [ob.timed(-orbit, -attitude) for ob in self.obs]
            derivatives = []
            for i in range(self.n):
                pos, neg = self.one(i, plus[i]), self.one(i, minus[i])
                derivatives.append(.5*(pos["depth_changes_m"][0]-neg["depth_changes_m"][0]))
            out[what] = dict(common=self.calc(plus), secondary=self.one(1, plus[1]),
                             differential=self.calc([minus[0], *plus[1:]]),
                             first_order_support_m=sum(abs(t) for t in derivatives))
        return out

    def pixel_controls(self):
        o = self.obs[1]
        m = o.model
        g = m.B@(m.k-self.obs[0].model.k)
        e = g/norm(g)
        original = o.uv-m.origin
        cases = dict(col_1px=np.array([1., 0.]), line_1px=np.array([0., 1.]),
                     scan_drift_col_005=np.c_[.005*original[:, 1], np.zeros_like(self.z)],
                     scan_drift_line_005=np.c_[np.zeros_like(self.z), .005*original[:, 1]],
                     sample_gain_005=np.c_[.005*original[:, 0], np.zeros_like(self.z)],
                     affine_005=original@(.005*np.outer(e, e)),
                     affine_010=original@(.01*np.outer(e, e)))
        rows = {key: self.one(1, o.pixels(v)) for key, v in cases.items()}
        rows["clock_as_pixel_offset"] = self.one(1, o.pixels(np.array([0., .001/m.period])))
        return rows

    def jitter(self, frequency=6., search=False):
        """Rotate only the secondary around its camera X (detector plane normal)."""
        o = self.obs[1]
        phase = 2*np.pi*frequency*o.local_t
        rad_per_px = o.model.fov_urad*1e-6

        def run(cos, sin):
            theta = rad_per_px*(cos*np.cos(phase)+sin*np.sin(phase))
            return self.one(1, o.adjust(rotation=np.outer(theta, [1., 0., 0.])))

        def jac(a):
            p = np.array([run(a, 0.)["depth_changes_m"], run(0., a)["depth_changes_m"]])
            n = np.array([run(-a, 0.)["depth_changes_m"], run(0., -a)["depth_changes_m"]])
            return (p-n)/(2*a)

        sens = jac(.1)
        direction = sens[:, 0]/norm(sens[:, 0])
        influence = norm(sens, axis=0)
        profile = lambda a: run(*(a*direction))
        out = dict(frequency_hz=frequency, amplitude_1px_urad=rad_per_px*1e6,
                   linear_m_per_px=influence, phase_cos_sin=direction,
                   rim_time_span_s=np.ptp(o.local_t[-16:]),
                   chord_time_abs_s=abs(o.local_t[[-16, -8, -12, -4]]),
                   response_02px=profile(.2), response_2px=profile(2.))
        if search:
            out["derivative_change_m_per_px"] = np.max(abs(sens-jac(.05)))
            out["linear_amplitude_for_2cm_px"] = .02/influence[0]
        if out["response_2px"]["depth_changes_m"][0] >= .02:
            hit = brentq(lambda a: profile(a)["depth_changes_m"][0]-.02, 0., 2., xtol=1e-9)
            out["reached"] = dict(amplitude_px=hit, amplitude_urad=1e6*rad_per_px*hit,
                                  replay=profile(hit))
            assert abs(out["reached"]["replay"]["depth_changes_m"][0]-.02) < 1e-8
        return out

    def full(self):
        time = self.time()
        pixels = self.pixel_controls()
        for key in ("depth_changes_m", "rms_best_m", "rms_target_m"):
            np.testing.assert_allclose(time["clock"]["secondary"][key],
                                       pixels["clock_as_pixel_offset"][key], atol=1e-10, rtol=0)
        common_shift = self.joint([np.array([1., 2., 3.])]*self.n, "shift")
        np.testing.assert_allclose(common_shift["mean_height_change_m"],
                                   self.zero["mean_height_change_m"]+3., atol=1e-9, rtol=0)
        return dict(zero=self.zero, clock_1ms=time, pixel_controls=pixels,
                    position_m=self.physical("shift", 10., 1.),
                    rotation_rad=self.physical("rotation", .000210, .000010),
                    jitter=self.jitter(search=True), common_shift_123m=common_shift)
