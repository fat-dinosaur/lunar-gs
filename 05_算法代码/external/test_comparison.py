"""Synthetic end-to-end reductions. No real science products or images are opened."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from storage import encoded, digest, sha
from accept_track import registered, values
from compare_track import combine, METHODS, READINGS, DAYS, edge
from score_track import stats
from one_comparison import reserve, allowed_records, roster, reduced


def artificial():
    entries, observations, pairs, pulses = [], [], [], []
    for i,pos in enumerate(registered()):
        d, n = pos["date"], int(pos["row"])
        key = SimpleNamespace(day=d,row=n)
        observations.append(SimpleNamespace(key=key,elevation_m=0,axis_to_radial_deg=.25,issues=()))
        pulses.append(dict(day=d,row=n,notices=[],pps="NON",start_mode="NML",threshold="LO"))
        if i not in (52, 105, 153):
            pairs.append(dict(day=d, row=n, next_row=n+1, status_ok=True, notices=[]))
        scores = {}
        for k in METHODS:
            z = float({"inverse": 5, "gs": 1, "joint": -1, "prior": 2, "plane": -3, "stereo": 4}[k])
            scores[k] = dict(**{s:z for s in READINGS}, n=9409, clearance_m=96., guard40=True,
                             nominal30=True, nominal40=True, nominal50=True, disks=[[z]*17 for _ in range(3)])
        result = dict(status="ok", h0_proxy=dict(category="dim"), counts=dict(common=9409, fixed=9409),
                      native_support={k:dict(nominal40=True) for k in METHODS},
                      sparse=dict(comparison="consistent"), estimands=dict(common=scores,fixed=copy.deepcopy(scores)))
        entries.append((dict(position=pos),result))
    return entries, reduced(observations,pulses,pairs)


def withhold(result):
    result.update(status="no_overlap",native_support={}, estimands={})


class Synthetic(unittest.TestCase):
    def test_ledger(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"first.json"
            self.assertEqual(reserve(p, {"t":1}), sha(encoded({"t":1})))
            with self.assertRaises(FileExistsError):
                reserve(p, {"t":2})
            self.assertEqual(digest(p),sha(encoded({"t":1})))

    def test_isolation(self):
        keys = roster()
        self.assertEqual(len(keys),154)
        k = SimpleNamespace(day=DAYS[0],row=1)
        v = b"Z"*162 + bytes(range(1,163))
        r, = allowed_records([k], {k.day:v})
        self.assertEqual(r.offset,162)
        self.assertEqual(r.data, bytes(b if 10<=i<67 or 102<=i<138 or i>=160 else 0
                                       for i,b in enumerate(v[162:])))
        self.assertEqual(len(r.data),162)

    def test_reduction(self):
        entries, obs = artificial()
        rows, q = stats(entries,obs)
        encoded(q)
        self.assertEqual((len(rows),q["point"]["evaluated"], q["difference"]["evaluated"]),(924,154,147))
        self.assertEqual(q["coverage"][DAYS[0]]["pair_tiers"], {"sensitivity":51,"sampling":1})
        self.assertEqual(q["coverage"][DAYS[1]]["pair_tiers"], {"candidate":51,"sampling":1})
        self.assertEqual(q["coverage"][DAYS[2]]["pair_tiers"], {"candidate":45,"sampling":2})
        self.assertEqual([r["id"] for r in rows[::6] if r["next_tier"]=="sampling"],
                         ["20080312_47498","20080629_70395","20080326_16942","20080326_16949"])
        self.assertEqual(q["point"]["equal_pass_gain_m"]["inverse"],4.)
        self.assertEqual(q["difference"]["equal_pass_gain_m"]["joint"],0.)
        self.assertEqual(q["sensitivity"]["pressure_point"]["40"]["gain_m"]["inverse"],[4.]*17)
        self.assertEqual(q["sensitivity"]["disjoint"]["evaluated"],75)
        self.assertEqual(q["candidate_only"]["protected"]["evaluated"],96)
        self.assertEqual(q["verified_continuous_arc_pairs"],0)

    def test_broken(self):
        entries, obs = artificial()
        withhold(entries[2][1])
        obs[4]["height_m"] = None
        obs[7]["status_next"] = None
        obs[8]["status_next"] = False
        obs[9]["state_verified"] = False
        obs[10]["issues"] = ["outside_planning_band"]
        obs[10]["height_m"] = 11001
        obs[11]["issues"] = ["direction_norm"]
        trials, q = stats(entries,obs)
        encoded(q)
        self.assertEqual(q["point"]["evaluated"],152)
        self.assertEqual(q["difference"]["evaluated"],142)
        self.assertEqual(q["sensitivity"]["confirmed_state"]["evaluated"],141)
        self.assertEqual(q["sensitivity"]["state"]["evaluated"],151)
        self.assertEqual(q["sensitivity"]["clean"]["evaluated"],150)
        self.assertEqual(q["sensitivity"]["clean_edge"]["evaluated"],139)
        for i in (1,2,3,4,8,52,105,153):
            self.assertIsNone(trials[6*i]["next_diff_error_m"])
        self.assertEqual(trials[6*9]["next_diff_error_m"], -11001.)
        self.assertEqual(trials[6*7]["next_diff_error_m"],0.)

    def test_incomplete(self):
        for n in (53,154):
            entries, obs = artificial()
            for _,r in entries[:n]:
                withhold(r)
            _, q = stats(entries,obs)
            self.assertEqual(q["point"]["evaluated"],154-n)
            self.assertIsNone(q["point"]["equal_pass_gain_m"]["inverse"])
            self.assertIsNone(q["difference"]["equal_pass_gain_m"]["prior"])
            encoded(q)

    def test_unequal(self):
        entries, obs = artificial()
        t = dict(result=entries[0][1], maps={k:"a"*64 for k in
                 (*METHODS,"images","slopes","common","fixed")})
        values(t)
        for prop in ("sparse","h0_proxy","status"):
            bad = copy.deepcopy(t)
            del bad["result"][prop]
            with self.assertRaises(ValueError):
                values(bad)
        bad = copy.deepcopy(t)
        bad["result"]["counts"]["common"] = 0
        for v in bad["result"]["estimands"]["common"].values():
            v["n"] = 0
        with self.assertRaises(ValueError):
            values(bad)
        t["result"]["estimands"]["common"]["gs"]["d40_m"] = None
        with self.assertRaises(ValueError):
            values(t)
        with self.assertRaises(ValueError):
            combine(entries,obs)
        with self.assertRaises(ValueError):
            combine(entries,obs[::-1])
        with self.assertRaises(ValueError):
            combine(entries[:-1],obs[:-1])

    def test_partial_domain(self):
        entries, obs = artificial()
        for v in entries[1][1]["estimands"]["common"].values():
            v.update(guard40=False,disks=None,clearance_m=65.)
        _, q = stats(entries,obs)
        self.assertEqual(q["point"]["evaluated"],154)
        self.assertEqual(q["protected"]["point"]["evaluated"],153)
        self.assertEqual(q["protected"]["difference"]["evaluated"],145)
        self.assertEqual(q["sensitivity"]["pressure_edge"]["40"]["n"],q["protected"]["difference"]["n"])

    def test_order(self):
        entries, obs = artificial()
        full = combine(entries,obs)
        with self.assertRaises(ValueError):
            edge(full[1],full[3])
        with self.assertRaises(ValueError):
            edge(full[52],full[53])
        full[1]["lon"] += 1.
        self.assertEqual(edge(full[0],full[1]),"sampling")


if __name__ == "__main__":
    unittest.main()
