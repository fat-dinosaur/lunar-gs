"""Read-only checks for the public interface and archived counts."""
import csv
from pathlib import Path
import runpy
import numpy as np

HERE = Path(__file__).resolve().parent
extra = runpy.run_path(str(HERE/"delivery.py"))
ray, lab = extra["ray"], extra["lab"]


def records(name):
    with (HERE/name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    data, final = records("delivery.csv"), records("tier.csv")
    assert len(data) == 150 and len(final) == 402
    for d, rho in ((30, .5), (240, .999)):
        cam, obs = extra["observe"](d, rho)
        obs = lab["noisy"](obs, 3980)
        blob, field, image = ray.reconstruct(cam, obs)
        saved, tag, second = ray.reread(blob, obs)
        assert np.array_equal(image, second)
        assert all(np.array_equal(saved[k], field[k]) for k in field)
        expected = [r for r in data if int(r["d"]) == d and float(r["rho"]) == rho
                    and int(r["seed"]) == 3980 and r["arm"] == tag]
        assert len(expected) == 1 and np.isclose(np.sqrt(np.mean((image-obs.y)**2)),
                                                float(expected[0]["photo"]), atol=1e-9)
        print("public API", tag, "bytes", len(blob))
    for arm in ("from_ewa", "flat0", "direct"):
        rows = [r for r in final if r["arm"] == arm]
        print(arm, "levels -1,0,1,2", [sum(int(r["level"]) == n for r in rows) for n in range(-1, 3)],
              "released v failures", sum(int(r["level"]) == 2 and float(r["relv"]) >= .25
                                         for r in rows))
        print("weak tilt errors at level 1 or 2",
              sum(r["case"] == "weak" and int(r["level"]) >= 1 and float(r["dg"]) >= .15
                  for r in rows))
    grid = records("grid.csv")
    views = {(r["case"], r["seed"]): r for r in grid if r["arm"] == "screen"}
    print("largest difference in relative error between physical and screen profile",
          max(abs(float(r["relcov"])-float(views[r["case"], r["seed"]]["relcov"]))
              for r in grid if r["arm"] == "ray"))
    for r in data:
        if r["arm"] not in ("TANGENT_PRIOR", "MEASURED_CANDIDATE"):
            continue
        key = str(r["d"])+"_"+str(float(r["rho"]))
        [other] = [s for s in final if s["arm"] == "direct" and s["case"] == key
                   and r["seed"] == s["seed"]]
        assert (r["arm"] == "MEASURED_CANDIDATE") == (int(other["level"]) == 2)
        for k in ("center_mm", "match_px", "relv", "relcov"):
            assert np.isclose(float(r[k]), float(other[k]), rtol=1e-8, atol=1e-10)
    print("30 shared decisions checked")


if __name__ == "__main__":
    main()
