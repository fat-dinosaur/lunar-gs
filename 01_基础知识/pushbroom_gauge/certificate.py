"""Finite-rate obstruction and a constructive smooth two-axis jitter family."""
import numpy as np
from numpy.linalg import norm
from scipy.optimize import least_squares


def finite(exp, j=1, delta=.02, H=1., C=10., alpha=.00021, omega=2*np.pi*6, px=2.):
    """A necessary angle-rate bound, fixed reference, secondary position C metres."""
    obs = exp.obs[j]
    # R maps camera coordinates into the local frame. q is X'(height).
    c0, q = exp.base[0]
    c, ray = exp.base[j]
    base = c0+(exp.z-c0[:, 2])[:, None]*q
    diff = base-c
    distance = norm(diff, axis=1)
    Rt = obs.r.transpose(0, 2, 1)
    actual = (Rt@diff[:, :, None])[:, :, 0]/distance[:, None]
    nominal = (Rt@(-ray/norm(ray, axis=1)[:, None])[:, :, None])[:, :, 0]
    J = (np.eye(3) - actual[:, :, None]*actual[:, None, :]) @ Rt / distance[:, None, None]
    v = (J@q[:, :, None])[:, :, 0]
    motion = C + H*norm(q, axis=1)
    assert np.all(distance > motion)
    # For unit-vector normalization, ||D^2 n(x)[u,u]|| <= (2/sqrt(3))||u||^2/||x||^2.
    remainder = (motion/(distance-motion))**2/np.sqrt(3)
    A = obs.model.fov_urad*1e-6*px
    speed = A*omega
    accel = A*omega**2 + speed**2
    records = []
    for ell in exp.ell:
        weights = abs(ell)
        signal = norm(v[0])*abs(delta)
        err = dict(variable_direction=H*(weights@norm(v-v[0], axis=1)),
                   orbit=C*norm(np.einsum("i,ijk->jk", ell, J), 2),
                   remainder=weights@remainder, numeric=norm(ell@(actual-nominal)),
                   constant_rotation=2*np.sin(alpha/2)*norm(ell@nominal))
        need = max(0., signal-sum(err.values()))
        lever = weights@abs(obs.local_t)
        accel_lever = .5*(weights@obs.local_t**2)
        signed = norm((ell*obs.local_t)@nominal)
        available = min(speed*lever, speed*signed+accel*accel_lever)
        required_rate = need / lever
        impossible = need > available
        # Every angular miss r_j contributes <= |ell_j| ||r_j||.
        records.append(dict(signal=signal, deductions=err, angular_budget=available,
                            time_lever_s=lever, required_speed_rad_s=required_rate,
                            necessary_peak_miss_urad=max(need-available, 0.)*1e6/sum(weights),
                            excluded=bool(impossible)))
    return dict(max_height_change_m=H, max_position_error_m=C, angle_cap_rad=alpha,
                allowed_speed_rad_s=speed, allowed_accel_rad_s2=accel, checks=records)


def smooth(exp, frequency=6., target=.02):
    """Cosine minus its central value. Fit two-axis angles to close all rays."""
    from rays import intercept
    z, ell = exp.z, exp.ell[0]
    obs = exp.obs[1:]
    waves = [np.cos(2*np.pi*frequency*o.local_t)-1 for o in obs]

    def deformed(weights):
        axes = np.c_[weights.reshape(-1, 2), np.zeros(len(obs))]*1e-6
        return [exp.base[0]]+[o.adjust(rotation=wave[:, None]*axis)
                             for wave, o, axis in zip(waves, obs, axes, strict=True)]

    def residual(weights):
        # Exact per-point elimination with the ring contrast fixed.
        rays = deformed(weights)
        dz = np.array([ray[:, :2] for _, ray in rays])
        pos = np.array([intercept(r, z) for r in rays])
        d, w = dz[0]-dz[1:], pos[0]-pos[1:]
        den = (d*d).sum((0, 2))
        h = -(d*w).sum((0, 2))/den
        h += (target-ell@h)*(ell/den)/(ell@(ell/den))
        return (w+d*h[:, None]).ravel()*1e6

    def jac(weights):
        scale = .001
        return np.stack([(residual(weights+p)-residual(weights-p))/(2*scale)
                         for p in np.eye(len(weights))*scale], axis=1)

    opt = least_squares(residual, np.zeros(2*len(obs)), jac=jac, max_nfev=100,
                        bounds=(-20., 20.), xtol=1e-10, ftol=1e-10, gtol=1e-10)
    angles = opt.x.reshape(-1, 2)
    amp = norm(angles, axis=1)
    rays = deformed(opt.x)
    actual = exp.calc(rays)
    np.testing.assert_allclose(norm(residual(opt.x))*1e-6/np.sqrt(len(obs)*len(z)),
                               actual["rms_target_m"], atol=1e-10, rtol=0)
    return dict(angular_vectors_urad=angles, amplitudes_urad=amp, frequency_hz=frequency,
                converged=bool(opt.success), replay=actual)


def forward(exp, angles, frequency=6., measure=False):
    """Reproject the targeted inverse-ray solution at new scan-plane roots."""
    from scipy.spatial.transform import Rotation
    from rays import solve, edges, intercept

    vectors = np.c_[angles, np.zeros(len(angles))]*1e-6
    rays = [exp.base[0]]
    for ob, axis in zip(exp.obs[1:], vectors, strict=True):
        wave = np.cos(2*np.pi*frequency*ob.local_t)-1
        rays.append(ob.adjust(rotation=wave[:, None]*axis))
    heights = solve(rays, exp.x, exp.z, exp.ell, profiles=True)
    out = []
    for h in heights:
        xyz = np.c_[intercept(rays[0], exp.z+h), exp.z+h]
        assert np.max(abs(xyz[:, 2])) < 12 and max(norm(xyz[:, :2], axis=1)) < 17
        changes = []
        for ob, axis in zip(exp.obs[1:], vectors, strict=True):
            model = ob.model
            cam = model.cam
            pixels = []
            for (sample, line), point in zip(ob.uv, xyz, strict=True):
                world = model.centre + model.axes@point
                guess = line
                for _ in range(3):
                    a, u, b, v, la, lb = edges(cam, guess, model.step)

                    def local(pos, direction, l):
                        dt = (l-ob.uv[0, 1])*cam.period
                        angle = (np.cos(2*np.pi*frequency*dt)-1)*axis
                        return Rotation.from_rotvec(angle).inv().apply(direction.T@(world-pos))

                    near, far = local(a, u, la), local(b, v, lb)
                    fraction = near[0]/(near[0]-far[0])
                    guess = la + fraction*(lb-la)
                assert 0 <= fraction <= 1
                _, sy, dist = near + fraction*(far-near)
                y = cam.f*sy/dist
                corrected = 2*y/(1+np.sqrt(1-4*cam.k*y*y))
                px = corrected/cam.pitch+cam.bore-1
                assert cam.inside(px, guess)
                pixels.append([px-sample, guess-line])
            changes.append(pixels)
        lengths = norm(np.array(changes), axis=2)
        out.append(dict(depth_change_m=exp.ell@h, max_abs_change_m=max(abs(h)),
                        rms_px=np.sqrt(np.mean(lengths**2)), worst_px=np.max(lengths),
                        rms_per_view_px=np.sqrt(np.mean(lengths**2, axis=1))))
        if len(out) == 1 and measure:
            from footprints import evaluate
            out[0]["linearized_covariances"] = [evaluate(exp, changes, h, vectors, frequency, step)
                                                 for step in (.05, .15)]
    return dict(target=out[0], similar=out[1])
