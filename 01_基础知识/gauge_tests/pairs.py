"""Tests on all two-coordinate observations. No height-only indistinguishability assumption."""
import numpy as np
from numpy.linalg import norm
from scipy.optimize import brentq
from scipy.special import ndtr

from sensor import capture, harmonic, intersect, measures, terrain, CONTRAST, ELL


def signed_worlds(refsensor, sec, coefficient, sigma=.01):
    ref = capture(refsensor, sec, terrain(), harmonic(sec, np.zeros(3)))
    rays = ref.uv

    def state(scale, full=False):
        law = harmonic(sec, scale*np.asarray(coefficient))
        angles = law(sec.uv[:, 1])
        z = intersect(ref, sec, angles)[0]
        xyz = ref.at(z)
        assert np.max(abs(z)) < 12 and np.max(norm(xyz[:, :2], axis=1)) < 60
        vals = measures(z)
        if not full:
            return vals[0]-vals[-1]
        # Re-solve the two original scan equations. No fitting to a height map.
        refpix = refsensor.project(xyz, initial=rays)
        secpix = sec.sensor.project(xyz, law, sec.uv)
        return dict(targets_m=vals, left_m=ELL@z[17:34], right_m=ELL@z[34:],
                    max_pointing_urad=2*norm(coefficient)*abs(scale),
                    reference_closure_px=np.max(abs(refpix-rays)),
                    shape_minmax_m=[min(z), max(z)]), secpix

    def pair(scale):
        (a, p), (b, q) = (state(k, True) for k in (-scale, scale))
        # Reference rays are identical by construction. All 102 secondary coordinates count.
        separation = norm(p-q)
        per_coordinate = max(abs((p-q).ravel()))
        fail = ndtr(-separation/(2*sigma))
        targets = abs(a["targets_m"]-b["targets_m"])
        assert max(a["reference_closure_px"], b["reference_closure_px"]) < 1e-5
        assert max(a["max_pointing_urad"], b["max_pointing_urad"]) < 20.
        return dict(amplitude_fraction=scale, minus=a, plus=b,
                    full_separation_px=separation,
                    max_coordinate_px=per_coordinate, deterministic_half_px=per_coordinate/2,
                    iid_coordinate_sigma_px=sigma, optimal_class_error=fail,
                    absolute_risk_floor_mm=targets[0]*fail*1000,
                    ring_change_mm=targets[0]*1000, relative_change_mm=targets[-1]*1000)

    small = brentq(lambda k: max(abs(state(-k)), abs(state(k)))-.002, 0., 1., xtol=1e-10)
    return {"free_guards": pair(1.), "mean_guard_2mm": pair(small)}


def noise_gain(ref, sec, rng, sigma=.01):
    """Linearization under independent secondary-column and line errors."""
    def slope(delta):
        values, basis = [], np.eye(2)
        for unit in basis:
            def pert(dx):
                ob = sec.sensor.make(sec.uv+dx)
                return intersect(ref, ob)[0]
            values.append((pert(delta*unit)-pert(-delta*unit))/(2*delta))
        return np.stack(values, axis=1)

    H = slope(.01)
    change = norm(H-slope(.005))/norm(H)
    assert change < 1e-4
    base = intersect(ref, sec)[0]
    weights = np.zeros((4, len(base)))
    weights[0, :17] = ELL
    weights[1:3, 0] = -1.
    weights[1, [1, 9]] = .5
    weights[2, [5, 13]] = .5
    weights[-1] = CONTRAST
    std = sigma*norm(weights*norm(H, axis=1), axis=1)
    simulated = base + sigma*rng.normal(size=(4096, len(base)))*norm(H, axis=1)
    median = np.median(simulated[:, 1:17], axis=1)-simulated[:, 0]
    rms = np.std(median, ddof=1)
    return dict(sigma_px=sigma, directional_step_relative=change,
                linear_std_mm=1000*std, median_std_mc_mm=1000*rms,
                cost_ratio=std[-1]/std[0],
                sigma_px_for_95pct_halfwidth_2cm=sigma*.02/(1.96*std[-1]))


def epipolar_price(ref, sec, sigma=.01):
    """Compare keeping only the secondary line when the unknown rotation is camera-X."""
    def exact_height(uv):
        other = sec.sensor.make(uv)
        n = other.r[:, :, 0]
        slope = np.c_[ref.v, np.ones(len(ref.v))]
        zs = (ref.c[:, 2]+np.sum((other.c-ref.c)*n, axis=1)/np.sum(n*slope, axis=1))
        return zs

    temp = np.array([0., .005])
    gain = (exact_height(sec.uv+temp)-exact_height(sec.uv-temp))/.01
    assert np.all(np.isfinite(gain))
    return dict(line_only_m=measures(exact_height(sec.uv)),
                ring_std_mm=1000*sigma*norm(gain[:17]*ELL),
                line_m_per_pixel_range=[min(abs(gain)), max(abs(gain))])
