"""Cross-check the reported scores without rerunning or selecting any fit."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent


def verify_case(results):
    values = [results[name] for name in "PMF"]
    p, m, f = values
    assert m["reference_m"] == f["reference_m"]
    for item in values:
        assert item["valid"] > 0 and 0 <= item["saturated"] <= item["valid"]
        assert 0 <= item["iterations"] <= 100
    a = mean(item["mae_m"] for item in values)
    b = mean(abs(item["reference_m"] - item["relief_m"]) for item in values)
    c = abs((p["relief_m"]-m["relief_m"]) - (p["reference_m"]-m["reference_m"]))
    scores = dict(A=a, B=b, C=c, L=(2*a+b+c)/4, M_minus_F=m["relief_m"]-f["relief_m"])
    for k, value in scores.items():
        assert math.isclose(value, results["metrics_m"][k], abs_tol=1.e-12, rel_tol=0)
    return scores


def verify(stage):
    source = json.loads((HERE / (stage + ".json")).read_text(encoding="utf-8"))
    for name, value in source["sha256_lf"].items():
        if stage == "select" and name in ("illumination.py", "development.py"):
            continue  # Historical sources archived at commit 72a8f3a
        path = HERE / name if (HERE / name).is_file() else HERE.parent / "src/lunargs" / name
        assert hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == value
    records = source["result"]
    assert records["terrain"] == {"select": 3, "check": 9}[stage]
    means = records["mean_m"]
    totals = {key: [] for key in means}
    count = 0
    for angle in (16, 4):
        for tag in ("static", "modest", "large"):
            case = records["cases"][f"{angle}_{tag}"]
            if tag == "static":
                assert verify_case(case["fallback"]) == verify_case(case["stereo"])
                continue
            assert case.keys() == means.keys()
            for key, readings in case.items():
                totals[key].append(verify_case(readings))
                count += 3*int(key != "stereo")
    assert count == {"select": 36, "check": 24}[stage]
    for key, values in totals.items():
        for score in "ABCL":
            recomputed = mean(item[score] for item in values)
            assert math.isclose(recomputed, means[key][score], rel_tol=0, abs_tol=1.e-12)
    if stage == "select":
        best = min((1., 0.25, 4.), key=lambda x: means[str(x)]["L"])
        assert best == records["decision"]
    else:
        full = means["illumination"]
        beats = {key: min(means[k][key] for k in ("stereo", "horizontal")) for key in "ALC"}
        decision = full["L"] < beats["L"] and all(full[k] <= beats[k] for k in "AC")
        assert decision == records["decision"]
    print(stage, count, "fits checked from saved summaries, decision", records["decision"])


def linear_response(offset):
    """Interior y sinusoid on a flat Lambertian patch, no blur or texture."""
    e1, e2 = map(math.radians, (52., 52. + offset[0]))
    a1, a2 = map(math.radians, (-27., -27. + offset[1]))
    q = math.sin(a2)/math.tan(e2) - math.sin(a1)/math.tan(e1)
    k = 2*math.pi/16
    s1, s2 = math.sin(e1), math.sin(e2)
    data = (0.33/0.015)**2 * (q*math.sin(k))**2 / (1/s1**2 + 1/s2**2)
    lap = 2-2*math.cos(k)
    prior = 0.25*(lap/0.20**2 + lap**2/0.08**2)
    print(offset, "data", data, "prior", prior, "response", data/(data+prior))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O to check all assertions")
    for stage in ("select", "check"):
        verify(stage)
    for shift in ((0., 0.), (4., 8.), (0., 65.)):
        linear_response(shift)
    for angle in (16., 4.):
        print(angle, "deg, 0.1 pixel registration bias height (m)",
              0.5 * 0.1 / (2*math.sin(math.radians(angle))))
