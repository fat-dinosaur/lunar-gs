"""Additional, registered, exact point-sampled synthetic row shear."""
import numpy as np

from finite_probe import runners, rms, torch


def run(*, affine=False):
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    n, pitch = 30, 1.5
    y, x = np.indices((n, n))
    B = (y % 3 == 0)
    X = B-1/3
    s = np.tan(np.deg2rad(20.))
    slopes = np.array([[s, 0.], [-s, 0.]])
    init = np.zeros_like(X)
    fits = runners()
    mask = None

    def images(amplitude):
        return np.stack([.5+.25*B+.04*np.cos(2*np.pi*(x-sign*s*amplitude*X/pitch)/10.)
                         for sign in (1., -1.)])

    def evaluate(data, fit):
        nonlocal mask
        out = fit(data, init, slopes, pitch, 40, .00020, .00065, affine, True, 60., 2.5, .60)
        if mask is None:
            mask = out["valid"].copy()
            if not mask.any():
                raise ArithmeticError("empty support")
        np.testing.assert_array_equal(mask, out["valid"])
        return out["delta_m"][mask]

    zero = {m: rms(evaluate(images(0.), fit)) for m, fit in fits.items()}
    result = dict(zero_rms_m=zero, valid_count=int(mask.sum()))
    for a in (.75, 3.):
        pos, neg = images(a), images(-a)
        np.testing.assert_array_equal(pos, neg[::-1])
        mean_pair = np.repeat(pos.mean(axis=0, keepdims=True), 2, axis=0)
        out = {"rms_half_difference": rms((pos[0]-pos[1])*.5)}
        target = a*X[mask]
        heights = {m: [evaluate(pair, fit) for pair in (pos, neg, mean_pair)]
                   for m, fit in fits.items()}
        norm = heights["normalized"]
        ref_d = target-(norm[0]-norm[1])*.5
        ref_u = (norm[0]+norm[1])*.5
        ref_P = np.mean(np.maximum(abs(ref_u)-abs(ref_d), 0.))
        ref_J = np.mean(np.sign(ref_d*ref_u)*np.minimum(abs(ref_d), abs(ref_u)))
        np.testing.assert_allclose(norm[0], -norm[1], atol=1.e-5, rtol=0)
        np.testing.assert_allclose(heights["reversed"][:2],
                                   -np.stack(heights["0.5"][:2][::-1]), atol=1.e-5, rtol=0)
        for m, (plus, minus, z) in heights.items():
            odd = (plus-minus)*.5
            even = (plus+minus)*.5
            d = target-odd
            C = np.mean(abs(d)-abs(ref_d))
            P = np.mean(np.maximum(abs(even)-abs(d), 0.))
            J = np.mean(np.sign(d*even)*np.minimum(abs(d), abs(even)))
            plus_err, minus_err = np.mean(abs(target-plus)), np.mean(abs(target+minus))
            deltas = np.array([plus_err-np.mean(abs(target-norm[0])),
                               minus_err-np.mean(abs(target+norm[1]))])
            common = C+(P-ref_P)
            direction = J-ref_J
            np.testing.assert_allclose(deltas, [common-direction, common+direction],
                                       rtol=0, atol=1.e-14)
            out[m] = dict(mae_plus_m=plus_err, mae_minus_m=minus_err, C_m=C, P_m=P, J_m=J,
                          gap_plus_m=deltas[0], gap_minus_m=deltas[1],
                          predicted_order=bool(deltas[0] < 0. < deltas[1]),
                          rms_O_m=rms(odd), rms_U_m=rms(even), rms_U_minus_Z_m=rms(even-z),
                          odd_mae_m=np.mean(abs(d)), rms_Z_m=rms(z))
        result[str(a)] = out
    return result
