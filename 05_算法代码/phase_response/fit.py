"""Image-only solves. No reference surface, phase index or controls derived from truth."""
from __future__ import annotations

import inspect
import json
from textwrap import dedent
from time import process_time
from statistics import median

from design import (D, FORWARD, HERE, METHODS, PHASES, PITCH, REGION, STEPS, array_digest,
                    np, pilot, require, solver, torch, versions)


def no_layer_gradient():
    """Detached copy of one expression. Optical ordering, footprint and values are retained."""
    original = solver.old._Splat.render
    src = dedent(inspect.getsource(original))
    before = "depth = -.5*z.flatten() + .5"
    require(src.count(before) == 1, "unexpected layer formula")
    namespace = original.__globals__.copy()
    exec(compile(src.replace(before, "depth = -.5*z.detach().flatten() + .5"),
                 "<phase response detached layer>", "exec"), namespace)
    return type("_StopLayerGradient", (solver.old._Splat,), {"render": namespace["render"]})


DETACHED = no_layer_gradient()
BUDGET = HERE/"budget.json"


def validate(result, init, control=None):
    require(result["valid"][D | REGION.rim | REGION.core].all(), "missing evaluation cell")
    z = result["height_m"]
    require(np.isfinite(z).all() and np.max(np.abs(z-init)) <= 2.50001, "invalid height")
    require(np.isfinite(result["fitted"][:, D]).all(), "invalid prediction")
    if control is not None:
        for field in ("valid", "gain", "bias"):
            require(np.array_equal(result[field], control[field]), "inconsistent "+field)


def direct(image, init, slopes, method, steps=40, *, control=None):
    args = (image, init, slopes, PITCH)
    before = tuple(map(array_digest, args[:3]))
    t = process_time()
    if method == "detach":
        ans = solver.changed_forward(DETACHED)(*args, steps=steps, device="cpu")
        ans["height_m"] = ans["residual_m"]
    else:
        ans = solver.solve(*args, method="gs" if method in PHASES else method, steps=steps,
                           layer_intercept=PHASES.get(method, .5))
    ans["cpu_s"] = process_time()-t
    require(tuple(map(array_digest, args[:3])) == before, "solver changed inputs")
    validate(ans, init, control)
    return ans


def trace(image, init, slopes, method, control):
    """Read heights before steps 2–320 and use the solver's final array at 320."""
    require(method in FORWARD and not np.any(init), "trace restricted to main design")
    base = solver.old._Splat if method == "gs" else solver._Normalized
    saved, counter = {}, 0

    class Observer(base):
        def render(self, z, color, observed=None):
            nonlocal counter
            if observed is None:
                if counter in STEPS:
                    saved[counter] = z.detach().numpy().astype(float)*PITCH
                counter += 1
            return super().render(z, color, observed)

    before = tuple(map(array_digest, (image, init, slopes)))
    # Avoid caching observer classes with captured tensors.
    fit = solver._bind(solver.old._fit, _Splat=Observer)
    refine = solver._bind(solver.old.refine, _fit=fit)
    refine.__kwdefaults__ = solver.old.refine.__kwdefaults__.copy()
    ans = refine(image, init, slopes, PITCH, steps=STEPS[-1], device="cpu")
    ans["height_m"] = ans["residual_m"]
    validate(ans, init, control)
    saved[STEPS[-1]] = ans["height_m"]
    require(counter == STEPS[-1] and tuple(saved) == STEPS, "observation schedule")
    require(np.array_equal(saved[40], control["height_m"]), "trace differs from direct solve")
    require(tuple(map(array_digest, (image, init, slopes))) == before, "trace changed inputs")
    for z in saved.values():
        require(np.isfinite(z).all() and np.max(np.abs(z)) <= 2.50001, "invalid trace")
    return saved


def steps_from(times):
    require(set(times) == set(METHODS) and all(len(a) == 7 and min(a) > 0.
                                               for a in times.values()), "bad calibration")
    return {m: round(40*median(times["gs"])/median(times[m])) for m in METHODS}


def calibrate():
    require(not BUDGET.exists(), "CPU budget already recorded")
    args = pilot()
    for m in METHODS:
        direct(*args, m)
    times = {m: [] for m in METHODS}
    for k in range(7):
        i = k % len(METHODS)
        for m in (METHODS[i:]+METHODS[:i]):
            times[m].append(direct(*args, m)["cpu_s"])
    result = dict(versions=versions(), pilot_sha256=array_digest(args[0]),
                  cpu_seconds=times, iterations=steps_from(times))
    with BUDGET.open("x", encoding="utf8", newline="\n") as f:
        f.write(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result)


def budgets():
    data = json.loads(BUDGET.read_bytes())
    require(data["pilot_sha256"] == array_digest(pilot()[0]), "pilot changed")
    require(data["iterations"] == steps_from(data["cpu_seconds"]), "invalid CPU match")
    return data["iterations"]


if __name__ == "__main__":
    calibrate()
