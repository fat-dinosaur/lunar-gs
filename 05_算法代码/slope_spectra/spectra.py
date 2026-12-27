"""R195 deterministic checks on a two-view, normalized first variation. ENU, metres."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "shape_truth"))
from camera import SUN, VIEW  # Public nominal A directions, no observations or projection calls.
sys.path.pop(0)

S = SUN[:, :2] / SUN[:, 2:]
T = VIEW[:, :2] / VIEW[:, 2:]
C = (SUN + VIEW)[:, :2] / (SUN + VIEW)[:, 2:]
LAWS = ("Lambert", "LS")
EAST = np.array([1., 0.])
ANGLES = (0, 45, 90)
PITCH = .625
WAVE = 16.
LEVEL = .001
PI = np.pi


def need(condition, name):
    if not np.all(condition):
        raise ArithmeticError(name)


def response(mix):
    """v from the negative log derivative of (1-mix)*i + mix*2i/(i+e)."""
    w = 2*mix / ((1-mix)*(SUN + VIEW)[:, 2:] + 2*mix)
    return S - w*C


def radiance(slope, mix):
    n = np.r_[-np.asarray(slope), 1.]
    n /= np.linalg.norm(n)
    i, e = SUN @ n, VIEW @ n
    return (1-mix)*i + mix*2*i/(i+e)


def angle(x):
    return float(np.degrees(np.arctan2(x[1], x[0])) % 180.)


def direction(deg):
    return np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])


def otf(n, wave, width=PITCH):
    return float(np.prod(np.sinc(width*n/wave)))


def gradient_check(mix):
    v = response(mix)
    h = 1.e-6
    numeric = np.column_stack([(np.log(radiance(-h*d, mix))-np.log(radiance(h*d, mix)))/(2*h)
                               for d in np.eye(2)])
    error = np.max(abs(v - numeric))
    need(error < 1.e-7, "slope sensitivity")
    return float(error)


def geometry(mix):
    v = response(mix)
    gap, total = v[0]-v[1], v.sum(axis=0)
    tensor = np.outer(v[0], v[0]) - np.outer(v[1], v[1])
    zeros = [(angle(z)+90) % 180 for z in (gap, total)]
    for a in zeros:
        n = direction(a)
        need(abs(n @ tensor @ n) < 1.e-13, "zero")
    return dict(v=v.tolist(), gradient_error=gradient_check(mix), norm_delta=np.linalg.norm(gap),
                delta_axis_deg=angle(gap), noise_rms_gain=np.sqrt(2)/np.linalg.norm(gap),
                zero_delta_then_sum_deg=zeros, tensor=tensor.tolist(),
                eigenvalues=np.linalg.eigvalsh(tensor).tolist(), isotropic=np.trace(tensor)/2,
                directional_weight=[direction(a) @ tensor @ direction(a) for a in ANGLES])


def mixed_zero():
    # Diagnostic consequence of comparing the two physical endpoints, not a fitted law.
    def east_gap(lam):
        return (response(lam)[0]-response(lam)[1]) @ EAST
    need(east_gap(0) * east_gap(1) < 0, "endpoint reversal")
    lo, hi = 0., 1.
    for _ in range(55):
        m = (lo+hi)/2
        if east_gap(m)*east_gap(0) > 0:
            lo = m
        else:
            hi = m
    return dict(weight=m, sensitivity=response(m).tolist(), gradient_error=gradient_check(m),
                delta_east=east_gap(m))


def tones(v):
    """Power is variance from both conjugate lines. z=Zpk*cos, a=Apk*cos(+phi)."""
    out = []
    phase = 2*PI*np.arange(256)/256
    amp, slope = .03, .02
    for theta in ANGLES:
        n = direction(theta)
        b = v @ n
        h = otf(n, WAVE)
        weight = b[0]**2 - b[1]**2
        for lag in (0, 90, -90):
            phi = np.radians(lag)
            samples = h*(amp*np.cos(phase + phi) + slope*b[:, None]*np.sin(phase))
            p = samples.var(axis=1)
            corrected = (p[0]-p[1])/h**2
            pred = weight*slope**2/2 - (b[0]-b[1])*amp*slope*np.sin(phi)
            need(abs(corrected-pred) < 1.e-16, "material cross term")
            ratio = corrected/(weight*slope**2/2)
            if not lag:
                need(abs(ratio-1.) < 1.e-10, "co-phase")
            lower, upper = (abs(np.sqrt(p[0])+sign*np.sqrt(p[1])) /
                            (h*abs(b[0]-b[1])) for sign in (-1, 1))
            need(lower-1e-12 <= slope/np.sqrt(2) <= upper+1e-12, "two-power interval")
            out.append(dict(angle_deg=theta, material_phase_deg=lag, box=h, powers=p.tolist(),
                            delta_before_box=corrected, signed_estimate_over_truth=ratio,
                            slope_rms_bounds=[lower, upper]))
    return out


def flat_transfer():
    # Equal scalar albedo contrast in the two images, zero slopes. Ignore a residual mismatch.
    out = []
    for w in (2., 4., 8., WAVE):
        h = otf(EAST, w)
        for key, g in (("same", h), ("wide", otf(EAST, w, .75)), ("gain", 1.01*h)):
            diff = .03**2/2 * (1 - (g/h)**2)
            wrong = {}
            for j, law in enumerate(LAWS):
                a, b = response(j) @ EAST
                wrong[law] = diff/(a*a - b*b)
            out.append(dict(wavelength_m=w, condition=key, H1=h, H2=g, power_diff=diff,
                            naive_signed_slope_variance=wrong))
    return out


def joint_min(x, y):
    """Smallest l2 discrepancy over one translation of a harmonic pair.

    Stationary points on the unit circle are obtained from a quartic. The
    polynomial roots are numerical diagnostics, not rigorous certificates.
    """
    w = np.conj(x)*y
    polynomial = [2*w[1], w[0], 0, -w[0].conjugate(), -2*w[1].conjugate()]
    unit = np.roots(polynomial)
    phases = [0.] + [np.angle(z) for z in unit if abs(abs(z)-1) < 1.e-7]
    def gap(t):
        return float(np.linalg.norm(x - y*np.exp(1j*t*np.arange(1, 3))))
    return min(gap(t) for t in phases)


def coherent(v):
    out = []
    t = np.linspace(0., 2*PI, 131073)
    steps = np.exp(1j*t[:, None]*np.arange(1, 3))
    for sign in (1, -1):
        x = np.full(2, LEVEL)
        y = LEVEL*np.array([1, sign])
        least = joint_min(x, y)
        closed = 0. if sign == 1 else np.sqrt(7/4)*LEVEL
        grid = np.min(np.linalg.norm(x - steps*y, axis=1))
        need(abs(least-closed) < 1e-14 and abs(grid-closed) < 1e-10, "harmonic minimum")
        # Explicit compatible world at the optimum, including phases of albedo and height.
        phi = 0. if sign == 1 else np.arccos(.25)
        w = 2*PI/WAVE*np.arange(1, 3)
        q1, q2 = (v @ EAST)[:, None]*w
        aligned = y*np.exp(1j*np.arange(1, 3)*phi)
        z = 1j*(x-aligned)/(q1-q2)
        a = x + 1j*q1*z
        need(abs(a-1j*q2*z-aligned) < 1e-14, "attainment")
        diff = v[0]-v[1]
        guarded = max(0., closed - np.sqrt(2)*.1*LEVEL)
        f = np.sqrt(2)/np.linalg.norm(diff)
        out.append(dict(second_sign=sign, lower_single_bins=0., exact_l2=closed, numeric_l2=least,
                        sampled_l2=grid, rms_direction=closed*f, rms_direction_guarded=guarded*f,
                        rms_east=np.sqrt(2*np.sum(abs(z*w)**2)), peak_albedo_bound=2*sum(abs(a)),
                        peak_slope_bound=2*sum(abs(z*w))))
    return out


def finite_window():
    """Flat field at 256 centres with analytic box integration; no wrapped shifts."""
    coord = (np.arange(256)+.5)*.5 - 64
    k = 2*PI/WAVE*np.arange(1, 3)
    rows = []
    for detune in (0., .33):
        # number of cycles over 128 m: 8 or 8.33, and its second harmonic.
        def coef(shift, stretch):
            freq = k*(8+detune)/8
            # Field evaluated at (1+stretch)*detector coordinate - shift, then boxed.
            phase = np.outer(coord*(1+stretch)-shift, freq) + [.37, -.62]
            pixels = 2*LEVEL*np.sin(phase) @ np.sinc((1+stretch)*freq*PITCH/(2*PI))
            return pixels @ np.exp(-1j*np.outer(coord, k))/256 / np.sinc(k*PITCH/(2*PI))
        first = coef(0., 0.)
        for shift, stretch in ((0., 0.), (.25, 0.), (0., 1/256)):
            second = coef(shift, stretch)
            dp = 2*(abs(first)**2-abs(second)**2)
            least = joint_min(first, second)
            envelope = np.linalg.norm(abs(first)-abs(second))
            need(least+1e-14 >= envelope, "consistency")
            if not (detune or stretch):
                need(least < 1e-13, "periodic translation")
            rows.append(dict(extra_cycles=detune, shift_m=shift, stretch=stretch,
                             first_modulus=abs(first).tolist(), second_modulus=abs(second).tolist(),
                             power_differences=dp.tolist(), per_bin_l2=envelope, joint_l2=least))
    return rows


def main():
    need(abs(np.linalg.norm(SUN, axis=1)-1) < 1e-13, "sun unit")
    need(abs(np.linalg.norm(VIEW, axis=1)-1) < 1e-13, "view unit")
    def angle_deg(vec):
        return float(np.degrees(np.arccos(vec[0] @ vec[1])))
    return dict(sun_angle_deg=angle_deg(SUN), view_angle_deg=angle_deg(VIEW),
                law={law: dict(geometry=geometry(j), tones=tones(response(j)),
                               coherent=coherent(response(j))) for j, law in enumerate(LAWS)},
                additional_mixed_zero=mixed_zero(), flat_transfer=flat_transfer(),
                finite_window=finite_window())
