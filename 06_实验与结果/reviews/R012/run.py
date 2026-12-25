"""R012. Rebuild with --save, otherwise verify the committed small report."""

import argparse
import json
from g13 import HERE, PIN, run, np, native
from algebra import physical, stress
import jets, images, budget


def one(s, key, step, source):
    fit, free, _ = physical(s)
    old = source["forward"]["target"]["linearized_covariances"][0]
    report = dict(projection=s["rec"], footprint=fit, rate_test=jets.evaluate(s))
    report["pg01"] = dict(fixed_rms=old["frozen_rms_px2"], free_rms=old["fitted_rms_px2"])
    assert abs(fit["fixed_rms"] / old["frozen_rms_px2"] - 1) < 0.001
    assert abs(fit["free_rms"] - old["fitted_rms_px2"]) < (1e-7 if key == "four" else 1e-9)
    assert fit["free_rms"] <= fit["shared_lower"] <= fit["shared_upper"] + 1e-13
    assert fit["shared_upper"] <= fit["fixed_rms"] + 1e-13
    rates = report["rate_test"]["centres_only"]
    assert all(r["peak_px_lower"] <= s["rec"]["max_px"] + 1e-12 for r in rates)
    assert all(
        r["min_abs_determinant"] > 0.1 for r in report["rate_test"]["no_twist"]["per_secondary"]
    )
    report["envelopes"] = [
        budget.dual(s, h, rates, b, save=(step == 0.5 and h == 1 and b == 10))
        for h, b in [(1.0, 0.0), (0.05, 10.0), (1.0, 10.0)]
    ]
    if key == "four":
        last = report["envelopes"][-1]
        assert last["lower_px"] > 5.5e-5 and last["rms_lower_px"] > 2.8e-5
    if step == 0.5:
        report["images"] = images.measure(s, free)
    return report


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key], b[key])
    elif isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            compare(x, y)
    elif isinstance(a, float):
        np.testing.assert_allclose(a, b, rtol=2e-5, atol=1e-12)
    else:
        assert a == b


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--save", action="store_true")
    opt = args.parse_args()
    result = dict(pg=PIN, algebra=stress(), image_examples=images.examples(), geometry=run(one))
    out = json.dumps(result, default=native, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    path = HERE / "audit.json"
    if opt.save:
        path.write_text(out, encoding="utf8", newline="\n")
    else:
        compare(json.loads(out), json.loads(path.read_text(encoding="utf8")))
    for k, s in result["geometry"]["0.5"].items():
        print(
            k,
            s["projection"]["secondary_rms_px"],
            s["footprint"]["free_rms"],
            s["images"]["free"]["l2"],
        )
    print("R012 passed", "(saved)" if opt.save else "(read only)")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main()
