"""Independent aggregation checks, plus synthetic tests that do not initiate replay."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from post_replay import CUT, FAMILIES, GROUPS, METHODS, REGIMES, require
import numpy as np


def audit(rows, report, examples):
    """Recompute selected counts, all means, cluster SEs and literal group deletions."""
    seen = set()
    expected = set()
    for s in report:
        fam, cond, method = s["family"], s["regime"], s["method"]
        require((fam,cond,method) not in seen, "duplicate stratum")
        seen.add((fam,cond,method))
        fs = {"all":FAMILIES, "nonflat":FAMILIES[1:]}.get(fam, (fam,))
        rs = {"all":REGIMES, "middle_stress":REGIMES[1:]}.get(cond, (cond,))
        rr = [(g,f,r) for g in range(GROUPS) for f in fs for r in rs]
        require(len(rr) == s["n"] and s["groups"] == GROUPS, "denominator")
        def extract(m):
            return np.array([[rows[g,f,r,m][k] for g,f,r in rr] for k in ("a","b","p","u","ell","d","h")])
        base, x = extract("plane"), extract(method)
        diff = x-base
        tests = {"a":x[0],"b":x[1],"p":x[2],"u":x[3],"ell":x[4],
                 "dp":diff[2],"du":diff[3],"dl":diff[4]}
        for k, v in tests.items():
            b = v.reshape(GROUPS,-1).mean(axis=1)
            require(abs(s[k]-b.mean()) < 1e-12 and abs(s[k]-v.mean()) < 1e-12, "cluster mean")
            if k.startswith("d"):
                deletes = np.broadcast_to(b,(GROUPS,GROUPS))[~np.eye(GROUPS,dtype=bool)]
                deletes = deletes.reshape(GROUPS,-1).mean(axis=1)
                require(abs(s[k+"_loo_min"]-deletes.min()) < 1e-12 and
                        abs(s[k+"_loo_max"]-deletes.max()) < 1e-12 and
                        abs(s[k+"_se"]-b.std(ddof=1)/math.sqrt(GROUPS)) < 1e-12, "cluster variation")
        atten = (diff[2] > CUT) & (x[1] >= 0) & (x[1] < base[1]) & (base[1] <= x[0])
        both = np.all(diff[5:] < -CUT, axis=0)
        useful = both & np.all(-diff[5:] >= .01*base[5:], axis=0)
        flags = {"strict":atten, "useful":useful, "both":both, "useful_atten":useful & atten,
                 "both_atten":both & atten, "useful_betterL_atten":useful & atten & (diff[4] < -CUT)}
        for k, v in flags.items():
            require(s[k] == v.sum() and s[k+"_groups"] == v.reshape(GROUPS,-1).any(axis=1).sum(),
                    "grouped event "+k)
        if fam in FAMILIES and cond in REGIMES and flags["useful_betterL_atten"].any():
            group = int(np.flatnonzero(flags["useful_betterL_atten"])[0])
            expected.add((method,fam,cond,group,rows[group,fam,cond,method]["case"]))
    require(len(seen) == 25*len(METHODS), "strata")
    require(len(examples) == len(expected) and expected == {
        (v["method"],v["family"],v["regime"],v["group"],v["case"]) for v in examples}, "first witness")


class PostTests(unittest.TestCase):
    def test_shrink(self):
        from post import pair
        base = dict(case="k", h=2., d=1., a=1., b=.8, p=.04, u=.9, ell=.94, useful=0)
        x = dict(base, b=.4, p=.36, u=.1, ell=.46, h=1., d=.8, useful=1)
        self.assertTrue(pair(x,base)["useful_betterL_atten"])
        self.assertTrue(pair(base,base)["same_scores"])
        self.assertFalse(pair(dict(x,b=-.4,p=1.96,ell=2.06),base)["strict"])
        self.assertFalse(pair(x,dict(base,b=1.2))["strict"])
        tiny = pair(dict(x,d=.999,useful=0),base)
        self.assertTrue(tiny["both_atten"])
        self.assertFalse(tiny["useful"])
        with self.assertRaises(ValueError):
            pair(dict(x,useful=0),base)

    def test_aggregate(self):
        from post import aggregate
        rows = {}
        for g in range(64):
            for f in FAMILIES:
                for r in REGIMES:
                    for m in METHODS:
                        ok = g == 9 and f != "smooth" and m == "calibrated"
                        base = dict(case=str(g), h=2.,d=1.,a=1.,b=1.,p=0.,u=2.,ell=2.,useful=0)
                        rows[g,f,r,m] = dict(base,b=0.,p=1.,u=0.,ell=1.,h=1.,d=.5,useful=1) if ok else base
        result, w = aggregate(rows)
        audit(rows, result, w)
        row = next(t for t in result if t["method"]=="calibrated" and t["regime"]==t["family"]=="all")
        self.assertEqual((row["useful_atten"],row["useful_atten_groups"]),(9,1))
        self.assertEqual(row["dp_loo_min"],0.)
        self.assertEqual(len(w),9)


if __name__ == "__main__":
    unittest.main()
