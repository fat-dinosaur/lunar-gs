"""R257 post-registration replay. Run R250 with local, in-memory observers."""

from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
from runpy import run_path
from types import FunctionType

from audit import camera, check_metric


def observe(func, **replacements):
    """A new function object and a new globals dict. Original functions stay intact."""
    return FunctionType(func.__code__, {**func.__globals__, **replacements}, func.__name__)


def replay():
    root = Path(__file__).resolve().parent.parent / "R250"
    source = run_path(str(root / "verify.py"))
    counts = Counter()

    def photo(n, m, fields):
        worlds = [tuple(row[x, y] for y in range(m + 1) for x in range(n + 1))
                  for row in fields]
        assert camera(n, m, worlds) == 2
        counts["grid_images" if len(worlds) == 4 else "metric_images"] += 1
        return source["photo"](n, m, fields)

    grid = observe(source["disp_grid"], photo=photo)
    metric = observe(source["metric"], photo=photo)

    def compare(t, theta):
        cert, r, R, _ = check_metric(t, theta, new=False)
        data = metric(t, theta)
        assert tuple(map(Q, (data["t"], data["theta"], data["kappa"]))) == (t, theta, 2 / t)
        assert tuple(map(Q, (data["r_m"], data["R_m"], data["ratio"]))) == (r, R, R / r)
        D = t / (2 - t)
        c = D - r
        alpha = 2 - 2 * t
        predicate = 1 - 2 * t * D + (1 - 3 * alpha * (1 / t - D)) * c - 2 * alpha * c**2
        assert (predicate > 0) == (R > r) == (cert == "Y")
        counts["active_" + cert] += 1
        return data

    result = observe(source["summary"], disp_grid=grid, metric=compare)()
    assert result == json.loads((root / "checks.json").read_text(encoding="utf-8"))
    assert counts["grid_images"] == result["grid_tests"]
    assert counts["metric_images"] == counts["active_B"] + counts["active_Y"] == result["metric_tests"]
    counts["grid_addresses"] = result["grid_pixels"]
    return counts


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("This check needs assertions. Disable Python optimization.")
    print(json.dumps(replay(), sort_keys=True))
