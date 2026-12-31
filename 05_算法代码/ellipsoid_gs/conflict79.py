"""R381. Fixed-window two-camera conflict proposals. NumPy CPU, no file inputs.

The optimizer accepts calibrated rays and an existing field, never a reference
surface. Widths are unfiltered screen standard deviations. Its uniform layers
are in disparity pixels, not an assertion about physical extinction in metres.
"""

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from scipy.spatial.transform import Rotation

if __package__:
    from . import field, recenter76
else:
    import field
    import recenter76


@dataclass(frozen=True)
class Rays:
    xy: np.ndarray       # (2, P), concatenated left and right pixel centres
    eye: np.ndarray      # (P,), 0 left and 1 right
    values: np.ndarray   # (P,), same linear gray scale as field

    @classmethod
    def from_images(cls, images, masks):
        """Take fixed pixel sets. The caller supplies masks, not thresholded residuals."""
        coords, eyes, samples = [], [], []
        for eye, (image, mask) in enumerate(zip(images, masks, strict=True)):
            if eye > 1 or mask.ndim != 2 or mask.shape != image.shape or mask.dtype != bool:
                raise ValueError("two boolean masks matching each image required")
            y, x = np.nonzero(mask)
            coords.append(np.array([x, y], float))
            eyes.append(np.full(len(x), eye, np.int8))
            samples.append(image[y, x])
        return cls(np.hstack(coords), np.concatenate(eyes), np.concatenate(samples).astype(float))

    def validate(self):
        p = len(self.eye)
        if (self.xy.shape != (2, p) or self.values.shape != (p,) or
                set(np.unique(self.eye)) != {0, 1} or not np.isfinite(self.values).all()
                or not np.isfinite(self.xy).all()):
            raise ValueError("need a nonempty finite support in each eye")


@dataclass(frozen=True)
class Screen:
    # A purely layered model. No hidden left-right correlation is supplied.
    x: np.ndarray        # (N,4) u_left, d, log s_left, log s_right
    v: np.ndarray
    vertical: np.ndarray
    shear: np.ndarray    # (N,2) horizontal-on-vertical slope per view
    alpha: np.ndarray
    gray: np.ndarray

    def validate(self):
        n = len(self.v)
        arrays = (self.x, self.v, self.vertical, self.shear, self.alpha, self.gray)
        sizes = [(n, 4), (n,), (n,), (n, 2), (n,), (n,)]
        if n < 1 or any(a.shape != size or not np.isfinite(a).all()
                        for a, size in zip(arrays, sizes, strict=True)):
            raise ValueError("invalid projected field")
        if (min(self.vertical.min(), self.x[:, 1].min()) <= 0 or self.alpha.min() < 0
                or self.alpha.max() >= 1 or self.gray.min() < 0 or self.gray.max() > 1):
            raise ValueError("need positive depths, unsaturated alpha and valid colors")


@dataclass
class Frame:
    image: np.ndarray
    weights: np.ndarray   # (N,P) actual per-ray absorption
    solo: np.ndarray      # (N,P) absorption with all other kernels absent
    visibility: np.ndarray
    rates: np.ndarray
    jac: np.ndarray | None


@dataclass
class Decision:
    proposal: np.ndarray
    tag: str
    before: Frame
    after: Frame
    audit: dict


def from_field(rig, state):
    """Read first-order margins. The returned rho is never fed into solve()."""
    center, cov = recenter76.project(rig, state)
    change = np.array([[1., 0., 0.], [1., 0., -1.], [0., 1., 0.]])
    c = change @ cov @ change.T
    var_v = c[:, 2, 2]
    shear = c[:, :2, 2]/var_v[:, None]
    horizontal = c[:, :2, :2] - shear[:, :, None]*c[:, None, 2, :2]
    sig = np.sqrt(np.diagonal(horizontal, axis1=1, axis2=2))
    rho = horizontal[:, 0, 1]/sig.prod(axis=1)
    if not np.all(np.abs(rho) < 1):
        raise ValueError("singular or poorly conditioned input shape")
    scr = Screen(np.c_[center[:, 0], center[:, 2], np.log(sig)], center[:, 1],
                 np.sqrt(var_v), shear, state["alpha"].astype(float), state["gray"].astype(float))
    scr.validate()
    return scr, rho


def lift(rig, scr, rho, lineage, proposal=None):
    """Convert the updated retinal state to a full camera-space SPD field."""
    scr.validate()
    x = scr.x if proposal is None else np.asarray(proposal, float)
    rho = np.broadcast_to(np.asarray(rho, float), (len(x),))
    if x.shape != scr.x.shape or not np.all(np.abs(rho) < 1) or np.any(x[:, 1] <= 0):
        raise ValueError("invalid candidate or prior")
    xyz = rig.inverse(np.c_[x[:, 0], scr.v], x[:, 1])
    z = xyz[:, 2]
    # Lower-dimensional factor in (L,R,V): two conditional horizontal
    # innovations and one shared vertical innovation.
    sl, sr = np.exp(x[:, 2:]).T
    factor = np.zeros((len(x), 3, 3))
    factor[:, 0, 0] = sl
    factor[:, 1, 0] = sr*rho
    factor[:, 1, 1] = sr*np.sqrt(1-rho*rho)
    factor[:, :2, 2] = scr.shear*scr.vertical[:, None]
    factor[:, 2, 2] = scr.vertical
    jac = np.zeros_like(factor)
    jac[:, 0, 0] = jac[:, 1, 0] = rig.fx/z
    jac[:, 0, 2] = -(x[:, 0]-rig.cx)/z
    jac[:, 1, 2] = -(x[:, 0]-x[:, 1]-rig.cx)/z
    jac[:, 2, 1] = rig.fy/z
    jac[:, 2, 2] = -(scr.v-rig.cy)/z
    axes, scale, _ = np.linalg.svd(np.linalg.solve(jac, factor))
    if np.any(scale[:, -1] <= 1e-8*scale[:, 0]):
        raise ValueError("near singular lift")
    axes[:, :, -1] *= np.sign(np.linalg.det(axes))[:, None]
    quat = Rotation.from_matrix(axes).as_quat()[:, [3, 0, 1, 2]]
    result = dict(xyz=xyz, scale=scale, quat=quat, alpha=scr.alpha.copy(), gray=scr.gray.copy())
    result.update({key: lineage[key].copy() for key in ("id", "parent", "born")})
    field.validate(result)
    return result


def _layers(rates, d, gray):
    """Integrate all uniform layers exactly between successive endpoints."""
    n = len(d)
    boundary = np.r_[d+0.5, d-0.5]
    order = np.argsort(-boundary, kind="stable")
    events = order % n
    dz = -np.diff(boundary[order])
    # Coincident events have zero interval length. The order here selects a
    # one-sided Jacobian proxy; actual line-search trials always re-sort.
    active = np.cumsum(np.eye(n)[events]*np.where(order < n, 1., -1.)[:, None], axis=0)[:-1]
    total = active @ rates
    emission = active @ (rates * gray[:, None])
    color = np.divide(emission, total, out=np.zeros_like(total), where=total > 0)
    optical = dz[:, None]*total
    transmission = np.exp(-np.cumsum(np.vstack([np.zeros_like(total[0]), optical]), axis=0))
    integrated = np.divide(-np.expm1(-optical), total, out=np.zeros_like(total), where=total > 0)
    return events, dz, active, total, color, transmission, integrated


def render(scr, x, rays, diff=()):
    """Full fixed-window forward. Derivative columns are grouped by active row."""
    u, d, log_l, log_r = x.T
    eye = rays.eye.astype(int)
    dy = rays.xy[1] - scr.v[:, None]
    dx = (rays.xy[0] - u[:, None] + d[:, None]*eye
          - scr.shear[:, eye]*dy)
    inv_var = np.exp(-2*np.where(eye, log_r[:, None], log_l[:, None]))
    rates = (-np.log1p(-scr.alpha)[:, None]
             * np.exp(-0.5*(dx**2*inv_var + (dy/scr.vertical[:, None])**2)))
    solo = -np.expm1(-rates)
    events, dz, active, total, color, trans, gain = _layers(rates, d, scr.gray)
    weights = rates*(active.T @ (trans[:-1]*gain))
    image = scr.gray @ weights
    visible = []
    for side in (0, 1):
        mask = eye == side
        den = solo[:, mask].sum(axis=1)
        visible.append(np.divide(weights[:, mask].sum(axis=1), den,
                                 out=np.zeros_like(den), where=den > 1e-15))
    jac = None
    if len(diff):
        # Reverse sweep. Each segment blends its local constant color with
        # the image behind it. Differentiate the blend and its two endpoints.
        idx = np.asarray(diff, int)
        front_grad = np.zeros_like(rates)
        tail = np.zeros_like(image)
        length_grad = np.zeros_like(total)
        tg = trans[:-1]*gain
        for j in range(len(active)-1, -1, -1):
            delta = color[j]-tail
            length_grad[j] = trans[j+1]*total[j]*delta
            front_grad[events[j]] += length_grad[j]
            front_grad[events[j+1]] -= length_grad[j]
            tail += -np.expm1(-dz[j]*total[j])*delta
        common = np.divide(dz[:, None]*length_grad, total, out=np.zeros_like(total), where=total > 0)
        pull = active[:, idx].T
        grad_rate = pull @ (common - tg*color) + scr.gray[idx, None]*(pull @ tg)
        grad_u = grad_rate*rates[idx]*dx[idx]*inv_var[idx]
        spread = grad_u*dx[idx]
        jac = np.stack([grad_u, front_grad[idx] - eye*grad_u,
                        (1-eye)*spread, eye*spread], axis=2).transpose(1, 0, 2)
        jac = jac.reshape(len(image), -1)
    return Frame(image, weights, solo, np.stack(visible, axis=1), rates, jac)


def exclusion(scr, rays, frame, i):
    """Necessary lower bound, *one* possible insertion, known material and black sky."""
    others = np.arange(len(scr.v)) != i
    y = rays.values
    if not others.any():
        return float(np.sum((y-np.clip(y, 0., scr.alpha[i]*scr.gray[i]))**2))
    _, _, _, total, color, trans, gain = _layers(
        frame.rates[others], scr.x[others, 1], scr.gray[others])
    segments = trans[:-1]*total*gain*color
    tail = np.cumsum(np.vstack([segments, np.zeros_like(y)])[::-1], axis=0)[::-1]
    effect = trans*scr.gray[i]-tail
    lo = tail[0]+scr.alpha[i]*np.minimum(0., effect.min(axis=0))
    hi = tail[0]+scr.alpha[i]*np.maximum(0., effect.max(axis=0))
    return float(np.sum((y-np.clip(y, lo, hi))**2))


def component(rays, frame, seed, rows, *, x=None, dmax=0):
    """Overlap at the initial pose. This graph alone cannot certify new contacts."""
    take = set()
    todo = [int(seed)]
    while todo:
        i = todo.pop()
        if i in take:
            continue
        take.add(i)
        for j in rows:
            if j in take:
                continue
            for eye in (0, 1):
                pick = rays.eye == eye
                a, b = frame.solo[i, pick], frame.solo[j, pick]
                if x is not None and eye == 1:
                    mid = x[[i, j], 0]-x[[i, j], 1]
                    edge = abs(mid[0]-mid[1]) <= 2*dmax+3*np.exp(x[[i, j], 3]).sum()
                else:
                    edge = a @ b > 0.05*min(a.sum(), b.sum())
                if edge:
                    todo.append(int(j))
                    break
    return sorted(take)


def solve(scr, rays, mode="staged", *, noise=0., dmax=4, budget=60, rows=None):
    """Optimize a small connected patch. No access to the generating scene.

    The reported cost counts full renders, including analytic derivatives and
    line search, and one prescreen call with its own K exclusion calculations.
    """
    scr.validate()
    rays.validate()
    initial = scr.x
    ids = list(range(len(initial))) if rows is None else list(map(int, rows))
    if (len(set(ids)) != len(ids) or not 1 <= len(ids) <= 6
            or min(ids) < 0 or max(ids) >= len(initial)):
        raise ValueError("one to six unique active rows required")
    if (not np.isfinite(noise) or noise < 0 or not 2 <= budget <= 60 or
            not 1 <= dmax <= 64 or int(dmax) != dmax):
        raise ValueError("invalid budget, disparity extent or noise")
    if mode not in ("staged", "independent", "all", "keep", "staged2", "all2"):
        raise ValueError("unknown mode")
    adaptive = mode in ("staged2", "all2")
    if adaptive and budget < 8:
        raise ValueError("budget too small for the terminal checks")
    cap = budget - (2 if mode == "staged2" else int(adaptive))
    sig2 = max(noise**2, 1e-8)
    tau = max(1e-5, 2.5*sig2*len(rays.eye))
    log = dict(eval=0, jac_columns=0, render_calls=0, screened=0, tau=tau,
               trials=[], bounds=[], group=[], scan=[], declined=0)

    def score(x, diff=()):
        if log["eval"] >= budget:
            raise RuntimeError("budget exceeded")
        log["eval"] += 1
        log["render_calls"] += 1
        log["jac_columns"] += 4*len(diff)
        frame = render(scr, x, rays, diff)
        res = frame.image-rays.values
        return x, frame, float(res @ res)

    def legal(x, selected):
        a = x[selected]
        ok = (np.isfinite(a).all() and (a[:, 1] >= 0.125).all()
              and (np.abs(a[:, :2]-initial[selected, :2]) <= dmax+1e-12).all()
              and (a[:, 2:] >= np.log(0.25)).all() and (a[:, 2:] <= np.log(8.)).all())
        if not ok:
            log["declined"] += 1
        return ok

    def optimize(current, selected, quota, *, rigid=False, protect=False):
        stop = min(cap, log["eval"]+quota)
        damping = 1e-3
        while log["eval"]+2 <= stop and current[2] > 1e-14:
            x, _, loss = current
            _, tangent, _ = score(x, selected)
            j = tangent.jac
            if rigid:
                j = j[:, 1::4].sum(axis=1, keepdims=True)
            scale = np.maximum(np.linalg.norm(j, axis=0), 1e-8) if adaptive else 1.
            u, s, vt = np.linalg.svd(j/scale, full_matrices=False)
            ok = s > max(1e-12, (1e-4 if adaptive else 1e-3)*s[0])
            r = tangent.image-rays.values
            direction = -vt[ok].T @ ((u[:, ok].T @ r)*s[ok]/(s[ok]**2 + damping))/scale
            if np.max(np.abs(direction)) < 1e-10:
                break
            for eta in (1., 0.5, 0.25):
                if log["eval"] >= stop:
                    break
                trial = x.copy()
                if rigid:
                    trial[selected, 1] += eta*direction[0]
                else:
                    trial[selected] += eta*direction.reshape(-1, 4)
                if not legal(trial, selected):
                    continue
                result = score(trial)
                if protect and np.min(result[1].visibility[selected]) < 0.5:
                    continue
                if result[2] < loss-1e-14:
                    current = result
                    break
            if current[0] is x:
                if not adaptive or damping >= 100.:
                    break
                damping = min(100., 8*damping)
            elif adaptive:
                damping = max(1e-9, damping/4)
        return current

    original = score(initial.copy())

    def finish(result, tag):
        x, after, loss = result
        log["initial_sse"] = original[2]
        log["sse"] = loss
        log["moves"] = int(np.any(x != initial, axis=1).sum())
        lost = ((original[1].visibility.min(axis=1) >= 0.5)
                & (after.visibility.min(axis=1) < 0.5))
        log["lost"] = np.flatnonzero(lost).tolist()
        log["lost_stationary"] = np.flatnonzero(lost & (x == initial).all(axis=1)).tolist()
        return Decision(x.copy(), tag, original[1], after, log)

    def guarded(result, tag, selected, audit_rows=None):
        """Audit a single right-centre swap. One test is not a uniqueness proof."""
        if mode not in ("staged2", "all2"):
            return finish(result, tag)
        x, frame, loss = result
        if mode == "staged2" and tag not in ("PERIODIC", "ALREADY_FIT"):
            for ix, i in enumerate(selected):
                checked = False
                for j in selected[ix+1:]:
                    du = (x[j, 0]-x[j, 1])-(x[i, 0]-x[i, 1])
                    if (abs(du) < 1e-7 or abs(scr.gray[i]-scr.gray[j]) >= 0.02 or
                            abs(scr.alpha[i]-scr.alpha[j]) >= 0.02 or
                            np.max(abs(x[i, 2:]-x[j, 2:])) >= 0.02 or
                            abs(scr.v[i]-scr.v[j]) > 1e-7):
                        continue
                    swapped = x.copy()
                    swapped[i, 1] -= du
                    swapped[j, 1] += du
                    if not legal(swapped, [i, j]):
                        continue
                    alternative = score(swapped)
                    log["swap"] = [int(i), int(j), alternative[2]-loss]
                    if abs(alternative[2]-loss) <= 1e-5+2*noise**2*len(rays.eye):
                        return finish(original, "SWAP")
                    checked = True
                    break
                if checked:
                    break
        if tag in ("ALL", "COMMON", "SOLO", "JOINT"):
            _, end, _ = score(x, selected if audit_rows is None else audit_rows)
            j = end.jac
            if tag == "COMMON":
                j = j[:, 1::4].sum(axis=1, keepdims=True)
            norms = np.maximum(np.linalg.norm(j, axis=0), 1e-8)
            _, s, vt = np.linalg.svd(j/norms, full_matrices=False)
            weak = (len(s) < j.shape[1] or s[-1] < 1e-3*max(1e-12, s[0]))
            if not weak:
                # This is a local sensitivity signal conditional on the chosen mode.
                err = np.linalg.norm(vt / s[:, None], axis=0)*np.sqrt(sig2)/norms
                scalar = float(np.max(err if tag == "COMMON" else err[1::4]))
                log["local_se_px"] = scalar
                weak = scalar > 0.25
            log["low_observability"] = bool(weak)
        return finish(result, tag)

    if mode == "keep":
        return finish(original, "KEEP")
    if mode in ("all", "all2"):
        return guarded(optimize(original, ids, cap), "ALL", ids)
    if mode == "independent":
        current = original
        while log["eval"]+2 <= budget:
            old = current
            for i in ids:
                if current[1].visibility[i].min() < 0.5 or log["eval"]+2 > budget:
                    continue
                current = optimize(current, [i], 4, protect=True)
            if current is old:
                break
        return finish(current, "INDEPENDENT")

    if original[2] <= tau:
        return finish(original, "ALREADY_FIT")
    log["bounds"] = [exclusion(scr, rays, original[1], i) for i in ids]
    log["screened"] = len(ids)
    log["eval"] += 1
    pick = int(np.argmin(log["bounds"]))
    seed = ids[pick]
    log["seed"] = seed
    if mode == "staged2":
        feasible = sorted((b, i) for b, i in zip(log["bounds"], ids) if b <= tau)
        for _, i in feasible[:2]:
            single = optimize(original, [i], 16)
            drop = float((original[1].visibility-single[1].visibility).max())
            log["trials"].append(["single", single[2], drop])
            if (single[2] <= tau and single[2]+8*sig2 < original[2] and
                    np.min(np.exp(single[0][i, 2:])) > 0.25):
                return guarded(single, "SOLO", ids, [i])
    elif log["bounds"][pick] <= tau:
        single = optimize(original, [seed], 20)
        drop = float((original[1].visibility-single[1].visibility).max())
        log["trials"].append(["single", single[2], drop])
        if single[2] <= tau and drop <= 0.15:
            return finish(single, "SOLO")

    group = component(rays, original[1], seed, ids,
                      x=initial if adaptive else None, dmax=dmax)
    log["group"] = group
    shifts = [(0, original)]
    for k in range(-int(dmax), int(dmax)+1):
        if not k:
            continue
        trial = initial.copy()
        trial[group, 1] += k
        if legal(trial, group):
            if log["eval"] >= cap:
                return finish(original, "INCOMPLETE")
            shifts.append((k, score(trial)))
    shifts.sort(key=lambda row: row[0])
    log["scan"] = [[k, data[2]] for k, data in shifts]
    # Endpoints are one-sided minima. Never discard a distant equal basin.
    valleys = [(k, data) for j, (k, data) in enumerate(shifts)
               if (j == 0 or data[2] <= shifts[j-1][1][2])
               and (j+1 == len(shifts) or data[2] <= shifts[j+1][1][2])]
    valleys.sort(key=lambda row: (row[1][2], abs(row[0]), row[0]))
    offset, best = valleys[0]
    if any(abs(k-offset) >= 2 and data[2] <= 1.05*best[2]+1e-4 for k, data in valleys[1:]):
        return finish(original, "PERIODIC")
    rigid = optimize(best, group, 6, rigid=True)
    log["trials"].append(["rigid", rigid[2]])
    pool = [(original[2], "KEEP", original), (rigid[2]+2*sig2, "COMMON", rigid)]
    if rigid[2] > tau and cap-log["eval"] >= (8 if adaptive else 6):
        joint = optimize(original, group, budget)
        log["trials"].append(["joint", joint[2]])
        pool.append((joint[2]+8*sig2*len(group), "JOINT", joint))
    _, tag, result = min(pool, key=lambda row: row[0])
    return guarded(result, tag, group)


def update(rig, state, rays, *, mode="staged", rows=None, **options):
    """One transactional patch including caller-supplied frozen surroundings.

    Returns a new full field. For a large scene slice the patch first; do not
    expand all N kernels by all P rays. Never modify the caller's arrays.
    """
    scr, rho = from_field(rig, state)
    decision = solve(scr, rays, mode, rows=rows, **options)
    changed = np.any(decision.proposal != scr.x, axis=1)
    result = {k: state[k].copy() for k in field.KEYS}
    if changed.any():
        new = lift(rig, scr, rho, state, decision.proposal)
        for k in ("xyz", "scale", "quat"):
            result[k] = result[k].astype(float)
            result[k][changed] = new[k][changed]

    buffer = BytesIO()
    np.savez(buffer, **result)
    buffer.seek(0)
    saved = field.read(buffer)
    check, prior = from_field(rig, saved)
    actual = render(check, check.x, rays)
    discrepancy = max(float(np.max(abs(actual.image-decision.after.image))),
                      float(np.max(abs(decision.proposal-check.x))),
                      float(np.max(abs(prior-rho))))
    decision.audit["reload_error"] = discrepancy
    if (not np.isfinite(discrepancy) or discrepancy > 1e-8
            or any(not np.array_equal(state[k], saved[k])
                   for k in ("alpha", "gray", "id", "parent", "born"))):
        raise ArithmeticError("round trip failed, discard the candidate")
    return saved, decision
