"""纯人工数组。运行 python -B selfcheck.py。"""
from copy import deepcopy
import numpy as np
from recount import station, totals

q = np.ones((1, 2, 6), dtype=bool)
lower = q.copy()
lower[0, 0, 4] = False
d = np.full(q.shape, 10.)
z = np.full(q.shape, 10.)
d0 = np.array([[[9, 10, np.nan, 10, 11, 10], [np.nan]*6]])
d1 = np.array([[[10, 10, np.nan, 10, np.nan, 10], [10, np.nan, 10, 10, 10, 10]]])
z0 = np.where(np.isfinite(d0), z, np.nan)
z1 = np.where(np.isfinite(d1), z, np.nan)
z0[0, 0, 0] = 11  # 100/9 会误判为超米
z0[0, 0, 1] = 9   # 两灯同视差命中，沿用第二灯
t = np.where(np.isfinite(d0), d0, d1)
t[0, 1, 4] = 8  # 误差 2.5 m
args = (q, lower, d, z, 100., t, (d0, z0), (d1, z1))
s = station(*args)
f, r = s["full"], s["lower"]
assert (f["q"], f["both"], f["only30"], f["only270"], f["neither"]) == (12, 4, 1, 5, 2)
assert f["both_hits_unequal_depth"] == f["gross"] == 1
assert f["30"]["raw_fine"] == 5 and f["30"]["raw_gross"] == 0
assert f["30"]["x4_n"] == 2 and f["30"]["x4_mm"] == 500
assert f["270"]["x4_n"] == 2 and f["270"]["x4_mm"] == 1250
assert r["30"]["x4_n"] == 1 and r["30"]["x4_mm"] == 0
t[0, 1, 4] = np.nan
try:
    station(*args)
    raise AssertionError("unavailable T")
except ValueError as exc:
    assert str(exc) == "invalid T"

rows = {k: deepcopy(s) for k in "ABC"}
try:
    totals(rows)
    raise AssertionError("wrong denominator")
except ValueError as exc:
    assert "denominators" in str(exc)
for key, target in (("n", 1420202), ("raw_gross", 60121), ("raw_fine", 897069)):
    rows["A"]["full"]["30"][key] += target - sum(
        row["full"][light][key] for row in rows.values() for light in ("30", "270"))
assert totals(rows)["lower"]["x4_mm"] == 625
for row in rows.values():
    row["lower"]["30"]["x4_mm"] = 5.6
    row["lower"]["270"]["x4_mm"] = 5.6
rows["A"]["lower"]["gross"] = 5498
assert totals(rows)["joint"]
rows["A"]["lower"]["gross"] += 1
assert not totals(rows)["joint"]
print("R312 recount synthetic checks OK")
