"""Synthetic detector stressors. Inputs are expectations in electrons or raw DN, not CDR arrays."""
import json
import math
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
SET = json.loads((HERE/"plan.json").read_text(encoding="utf8"))
CONFIG = json.loads((HERE.parent/"lalt_sim/protocol.json").read_text(encoding="utf8"))


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def compand_code0():
    """A camera code table and a hypothetical bin-midpoint decoder, neither a calibration."""
    cfg = SET["code0"]
    x = np.arange(4096)
    j = np.searchsorted(cfg["x"], x, side="right")-1
    code = np.floor(np.array(cfg["m"])[j]*x+np.array(cfg["b"])[j]).astype(int)
    width = np.bincount(code)
    require(np.all(np.diff(code) >= 0) and len(width) == 256 and np.all(width > 0), "code 0")
    midpoint = np.bincount(code, weights=x)/width
    return code, midpoint, width


def echo(line, fraction):
    """Illustrative normalized 2-sample causal mixture. No edge wrap, first two values unchanged."""
    require(0 <= fraction < .5 and line.shape[-1] >= 3, "echo")
    out = np.array(line, dtype=float)
    out[..., 2:] = (1.-fraction)*line[..., 2:]+fraction*line[..., :-2]
    return out


def readout(mean_dn, generator, gain=None, read=None):
    """Idealized CCD + ADC + code 0. No bias pedestal, dark current or signal correction."""
    if gain is None:
        gain = SET["nac_gain_e_DN"]
    if read is None:
        read = SET["nac_noise_e"]
    x = np.asarray(mean_dn, dtype=float)
    require(np.isfinite(x).all() and x.min() >= 0 and gain > 0 and read >= 0, "raw signal")
    electrons = generator.poisson(x*gain)+generator.normal(0, read, size=x.shape)
    raw = np.clip(np.rint(electrons/gain), 0, 4095).astype(int)
    table, decoder, _ = compand_code0()
    enc = table[raw]
    return raw, enc.astype("uint8"), decoder[enc]


def charge_trials():
    g = np.random.default_rng(SET["seed"])
    table, _, width = compand_code0()
    results = []
    for dn in SET["raw_DN"]:
        x, _, y = readout(np.full(SET["noise_trials"], dn), g)
        results.append(dict(raw_dn=dn, bin_width_dn=int(width[table[dn]]),
                            before_rmse_dn=float(np.sqrt(np.mean((x-dn)**2))),
                            after_rmse_dn=float(np.sqrt(np.mean((y-dn)**2))),
                            midpoint_bias_dn=float(y.mean()-dn),
                            companding_rms_dn=float(np.sqrt(np.mean((y-x)**2)))))
    return results


def synthetic_noise():
    g, read, col = (CONFIG[k] for k in ("exposure_gain_e_per_IF", "gauss_noise_IF", "striping_IF"))
    return [dict(signal_IF=v, synthetic_std_IF=float(np.sqrt(v/g+read**2+col**2)),
                 synthetic_SNR=float(v/np.sqrt(v/g+read**2+col**2))) for v in SET["artificial_IF"]]


def post_sample(f, sigma):
    """Interior Fourier gain of the normalized sampled Gaussian used by the generator."""
    radius = int(4*sigma+.5)
    x = np.arange(-radius, radius+1)
    w = np.exp(-.5*(x/sigma)**2)
    return float(np.dot(w, np.cos(2*np.pi*f*x))/w.sum())


def presample(f, along, sub=None):
    """Continuous sinusoidal target. Gaussian optics, 1 px box, optionally 1 line of smear."""
    optics = SET["reference_optical_nyquist"]**((f/.5)**2)
    if sub is None:
        aperture = np.sinc(f)
    else:
        # Midpoints of subpixels and, independently, exposure samples.
        t = (np.arange(sub)+.5)/sub-.5
        aperture = np.mean(np.cos(2*np.pi*f*t))
    return float(optics*aperture**(2 if along else 1))


def responses():
    out = []
    for f in SET["response_cpp"]:
        for j, axis in enumerate(("line", "sample")):
            new = presample(f, j == 0)
            old = post_sample(f, CONFIG["psf_sigma_px"][j])
            item = dict(cycles_per_px=f, axis=axis, original=old, independent=new,
                        folded_cycles_per_px=abs(f-round(f)))
            for sub in SET["oversampling"]:
                item[f"midpoint_error_{sub}"] = abs(presample(f, j == 0, sub)-new)
            out.append(item)
    return out


def echo_tests():
    f = .25
    x = np.sin(2*np.pi*f*np.arange(258)+.43)
    result = []
    for delta in SET["raw_echo_fraction"]:
        y = echo(x, delta)
        gain = float(np.linalg.norm(y[2:])/np.linalg.norm(x[2:]))
        require(abs(gain-(1-2*delta)) < 1e-12, "echo response")
        result.append(dict(mixture=delta, gain_at_quarter_cycle=gain, centroid_offset_px=2*delta))
    return result


def jitter(period):
    """Phase-averaged RMS for one differential sample shift after removing the strip mean."""
    seconds = CONFIG["shape"][1]*period
    result = []
    for f in SET["jitter_hz"]:
        amp = SET["jitter_peak_px"]
        t = period*np.arange(CONFIG["shape"][1])
        mean = abs(np.mean(np.exp(2j*np.pi*f*t)))
        sd = amp*math.sqrt((1.-mean**2)/2.)
        result.append(dict(hz=f, strip_cycles=f*seconds, period_lines=1./(period*f),
                           centered_phase_averaged_rms_px=sd))
    return result


def summary(period):
    return dict(response=responses(), raw_dn_examples=charge_trials(), artificial=synthetic_noise(),
                echo=echo_tests(), jitter=jitter(period),
                period_drift_end_to_end_px={str(ppm): (CONFIG["shape"][1]-1)*ppm*1e-6
                                               for ppm in SET["line_clock_ppm"]})
