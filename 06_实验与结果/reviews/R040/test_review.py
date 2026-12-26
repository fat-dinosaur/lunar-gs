"""Small portable referee checks. Standard library only; no GS/LP imports."""
import csv
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import unittest
from worlds import catalogue, truth_check, ZERO, C, N, I, DENSE, SPARSE, depth, World

HERE = Path(__file__).resolve().parent


def exact(value):
    if type(value) not in (int,F,str):
        raise TypeError("pass integers, rational strings, or exact Fractions")
    return F(value)


def evaluate_action(x,z,lo,hi,rows,*,contract_verified=False,bound=F(1,4)):
    """Referee an exact 1-D proposal. Each form is a dict with distinct indices.

    The external attestation is an input, never inferred here. End points of
    the scalar truth interval suffice for |new-t| <= |old-t| for every t:
    the difference of squares is affine in t. Enumerate raw corners instead
    of implementing the production LP. For small supports only.
    """
    if type(contract_verified) is not bool:
        raise TypeError("contract_verified must be bool")
    x,z,lo,hi = [tuple(map(exact,r)) for r in (x,z,lo,hi)]
    n = len(z)
    if n==0 or any(len(r)!=n for r in (x,lo,hi)) or any(a>b for a,b in zip(lo,hi)):
        raise ValueError("missing or reversed intervals")
    cells = tuple(i for i,(v,s,a,b) in enumerate(zip(x,z,lo,hi))
                  if any(abs(v-t)>abs(s-t) for t in (a,b)))
    bad = []
    for j,row in enumerate(rows):
        if len(row)>10 or any(type(k)!=int or not 0<=k<n for k in row):
            raise ValueError("use small sparse rows with valid indices")
        ids = list(row)
        coeff = [exact(row[i]) for i in ids]
        def dot(values):
            return sum((c*y for c,y in zip(coeff,values,strict=True)),F())
        new,old = dot(x[i] for i in ids),dot(z[i] for i in ids)
        for corner in product(*[(lo[i],hi[i]) for i in ids]):
            t = dot(corner)
            if abs(new-t)>abs(old-t):
                bad.append(j)
                break
    exceed = tuple(i for i in range(n-1) if abs(x[i]-x[i+1])>exact(bound))
    inside = all(a<=v<=b for v,a,b in zip(x,lo,hi))
    allow = (contract_verified or x==z) and not (cells or bad or exceed)
    return dict(allowed=allow,failed_cells=cells,failed_forms=tuple(bad),
                slope_violations=exceed,inside_box=inside)


def conditional(covered,selected):
    hits = [a for a,b in zip(covered,selected,strict=True) if b]
    return F(sum(hits),len(hits)) if hits else None


def load(name):
    return json.loads((HERE/name).read_bytes())


def read_table(name):
    with (HERE/name).open(encoding="ascii",newline="") as f:
        return list(csv.DictReader(f))


def forms(ids):
    return [{j-4:F(1,2),j:-1,j+4:F(1,2)} for j in ids]


class Referee(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = load("witness.json")
        cls.x = {k:tuple(map(F,x)) for k,x in cls.m["profiles"].items()}
        cls.lo,cls.hi = [tuple(map(F,cls.m[k])) for k in ("lo","hi")]
        cls.worlds = {w.name:w for w in catalogue()}
        cls.extra = load("additional.json")
        cls.scores = {(d["world"],d["method"]):d for d in read_table("tests.csv")}

    def check(self,x,js=(),ok=True):
        return evaluate_action(x,ZERO,self.lo,self.hi,forms(js),contract_verified=ok)

    def test_inputs_and_off_contract(self):
        self.assertEqual(len(self.scores),9*16)
        for world in self.worlds.values():
            s,d,b,_ = truth_check(world)
            breached = sum([s>F(1,4),d>F(1,16),b>0])
            self.assertEqual(breached,int(world.name in ("camera","radiance","notch")))
        self.assertEqual(self.m["worlds"]["notch"]["union_missed"],[15])
        self.assertEqual(self.m["worlds"]["notch"]["shared_bins_missed"],0)
        # Post hoc scalar-mean check. Same image and same true row mean do
        # not suffice to certify membership of this particular terrain.
        flat_dip = tuple(F(3,4) if 4<=j<=7 else F(1) for j in I)
        self.assertEqual(sum(flat_dip),sum(self.worlds["notch"].truth))
        self.assertEqual(truth_check(World("mean_twin",flat_dip))[:3],(F(1,4),0,0))
        self.assertTrue(all(a<=t<=b for a,t,b in zip(self.lo,flat_dip,self.hi)))

    def test_auth_and_support(self):
        self.assertFalse(self.check(self.x["projection"],ok=False)["allowed"])
        self.assertTrue(self.check(ZERO,ok=False)["allowed"])
        self.assertFalse(self.check(ZERO)["inside_box"])
        with self.assertRaises(TypeError):
            self.check(ZERO,ok=1)
        with self.assertRaises(ValueError):
            evaluate_action([1],[0],[2],[1],[])
        # Correctness against a failed premise cannot be granted by a Boolean.
        for name in ("camera","radiance"):
            self.assertEqual(int(self.scores[name,"projection"]["harmed"]),7)

    def test_action_not_terrain(self):
        w = self.x["projection"]
        self.assertTrue(self.check(w)["allowed"])
        self.assertTrue(self.check(w)["inside_box"])
        for t,block in zip(w,self.m["sets_tick256"],strict=True):
            self.assertTrue(any(a<=256*t<=b for a,b in block))
        # Independently substitute the two 8/3-code residuals.
        e = F(8,3*4096)*(1+F(9,7))
        bound = 1-F(2,16)-F(9,8)*e
        self.assertEqual(bound-w[C],F(1,448))
        self.assertEqual(bound,F(self.extra["stronger_bound"]["lower"]))
        risk = self.x["point_risk"]
        self.assertTrue(self.check(risk)["allowed"])
        s,d,b,_ = truth_check(World("alternative",risk,(F(-1,256),F(1,256))))
        self.assertEqual((s,d,b),(F(1,4),F(1,256),0))

    def test_disjoint_and_full_lock(self):
        t = self.worlds["tent"].truth
        self.assertEqual((t[12],t[20]),(0,0))
        self.assertEqual(depth(self.worlds["plane"].truth,C),0)
        self.assertGreater(self.lo[C],0)
        self.assertEqual(self.check(self.x["projection"],SPARSE)["failed_forms"],(1,))
        # One objective returning z cannot establish that all actions are locked.
        self.assertEqual(self.x["sparse_gs"],ZERO)
        self.assertEqual(sum(self.x["sparse_max"]),F(63,32))
        self.assertEqual(self.x["dense_max"],ZERO)
        for name,x in self.x.items():
            if name=="raw":
                continue
            js = SPARSE if name.startswith("sparse") else DENSE if name.startswith("dense") else ()
            self.assertTrue(self.check(x,js)["allowed"])
            if js:
                self.assertFalse(self.check(x,js)["inside_box"])
            if js==DENSE:
                self.assertEqual(x,ZERO)

    def test_hidden_shape_and_mean_cancellation(self):
        x = self.x["sparse_proj"]
        self.assertTrue(self.check(x,SPARSE)["allowed"])
        self.assertFalse(self.check(x,DENSE)["allowed"])
        deltas = []
        for w in self.worlds.values():
            if w.name.startswith(("pit_","hill_")):
                j = w.hidden
                t = depth(w.truth,j)
                deltas.append(abs(depth(x,j)-t)-abs(t))
        self.assertEqual(sum(deltas),0)
        self.assertEqual(max(deltas),F(97,512))
        self.assertEqual(sum(v>0 for v in deltas),2)

    def test_selection_and_denominators(self):
        block = self.m["coverage"]
        self.assertEqual(len(block["location_table"]),17)
        for entry in block["location_table"]:
            self.assertEqual(entry["missed"],[entry["c"]-1])
            self.assertEqual(entry["missed"],entry["harmed"])
            self.assertEqual(len(entry["moved"]),7)
            self.assertLess(F(entry["delta"]),0)
        self.assertEqual((block["left_covered"],block["left_n"]),(0,561))
        self.assertEqual((block["moved_missed"],block["moved_n"]),(561,3927))
        self.assertEqual(F(block["mean_cell"]),F(1088,1089))
        self.assertEqual(F(block["worst_fixed"]),F(560,561))
        self.assertEqual(F(block["simultaneous"]),0)
        for w in ("notch","camera"):
            covered = [i not in self.m["worlds"][w]["union_missed"] for i in I]
            self.assertIsNone(conditional(covered,ZERO))
            self.assertEqual(conditional(covered,self.x["projection"]),F(6,7) if w=="notch" else 0)

    def test_remote_constant_rows(self):
        rows = read_table("additional.csv")
        self.assertEqual(len(rows),2*9*16)
        for k in ("2","3"):
            block = self.extra["extra"][k]
            for name in ("point_gs","sparse_gs","dense_gs"):
                js = {"point_gs":(),"sparse_gs":SPARSE,"dense_gs":DENSE}[name]
                self.assertTrue(self.check(block["profiles"][name],js)["allowed"])
            self.assertEqual(block["other_moves"],0 if k=="2" else 810)
            r = next(x for x in rows if x["k"]==k and x["world"]=="notch" and x["method"]=="sparse_gs")
            self.assertEqual(F(r["profile_max_harm"]),0 if k=="2" else F(1,4))
            self.assertLessEqual(F(r["delta"]),0)


if __name__=="__main__":
    unittest.main(verbosity=2)
