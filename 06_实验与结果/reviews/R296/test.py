"""No private data required. Published tables plus tiny synthetic features."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import unittest
from types import SimpleNamespace
from statistics import fmean
import numpy as np
from source import layers, HERE, load_csv, SHAPE
from features import BITS, classify, combine, summary, prepare, TABLE, strong
from ledger import groups
from compare import compare
from paired import stats


def read(name):
    return load_csv(HERE/(name+".csv"))


class Synthetic(unittest.TestCase):
    def test_boundary(self):
        a = np.array([np.nan,101.,98.,101.,100.])
        z = np.array([np.nan,4.,4.,6.00001,5.])
        self.assertEqual(layers(a,z,100.,5.).tolist(),[0,1,2,3,1])
        self.assertIsNone(stats(np.array([]))["mean"])

    def test_labels(self):
        scores = [np.array([v]) for v in (65,4089,16,4,4089,65,.6)]
        full = np.ones(1,dtype=bool)
        self.assertEqual(int(classify(scores,full)[0]),0)
        for i,v,flag in ((0,64,"dark"),(1,4090,"sat"),(2,15.99,"low_sd"),
                         (3,3.99,"low_gx"),(4,4095,"full_code"),(5,64,"center_dark"),(6,.59,"low_corr")):
            test = scores.copy()
            test[i] = np.array([v])
            self.assertEqual(int(classify(test,full)[0]),BITS[flag])
        self.assertEqual(TABLE[1|2|4],1)
        self.assertEqual(TABLE[2|4],2)
        self.assertEqual(groups(np.array([0,0,4,2,0,128]),np.array([0,2,0,1,128,2])).tolist(),list(range(5))+[4])

    def test_ambiguous_two_pixel_period(self):
        # Alternating columns are strong yet exactly invariant under a two-pixel shift.
        row = np.resize(np.array([48,112],"u2"),SHAPE[1])
        left = np.broadcast_to(row,SHAPE)
        valid = np.broadcast_to(np.array(True),SHAPE)
        v = SimpleNamespace(left=left,right=left,vl=valid,vr=valid)
        x,y = np.array([16]),np.array([10])
        d = np.array([4.])
        masks = prepare(v,x,y,d,d+2)
        self.assertTrue(strong(masks["main"])[0] and strong(masks["self"])[0])
        self.assertFalse(strong(masks["right1"])[0])
        dim = prepare(v,x,y,d,d+2,.5,False)["scaled"]
        self.assertTrue(bool(dim[0]&2))
        self.assertEqual(prepare(v,x,y,d,np.array([np.nan]))["self"][0],128)
        self.assertEqual(prepare(v,x,y,np.array([12.5]),d)["main"][0],128)
        self.assertNotEqual(prepare(v,x,y,np.array([12.]),d)["main"][0],128)

    def test_constant(self):
        raw = np.full((1,81),80.)
        im = summary(raw,raw)
        v = classify(combine(im,im),np.ones(1,dtype=bool))
        self.assertEqual(int(v[0]),4|8|16)
        self.assertFalse(strong(v)[0])

    def test_smaller_difference(self):
        old,new = np.array([.25,-.25]),np.array([.5,.5])
        self.assertTrue((np.abs(new-old)<=.8).all() and (np.abs(new)>np.abs(old)).all())
        self.assertLess(abs(new[0]-new[1]),abs(old[0]-old[1]))


class Tables(unittest.TestCase):
    def test_old_scores(self):
        compare(read("baseline"),read("bridge"))
        v = [r for r in read("baseline") if r["start"]=="fine"]
        self.assertEqual(sum(int(r["n"]) for r in v),2858074)
        self.assertAlmostEqual(fmean(float(r["D_mm"]) for r in v),7.228722481)
        self.assertEqual(sum(int(r["both"]) for r in read("overlap")),919704)

    def test_fine(self):
        v = read("ledger")
        m = read("macro")
        for r in v:
            self.assertEqual(sum(int(r[k]) for k in ("worse_n","better_n","tie_n")),int(r["n"]))
            self.assertAlmostEqual(float(r["net_mm"])/int(r["n0"]),float(r["contribution_mm"]),places=8)
        for field in set(r["field"] for r in m):
            z = [r for r in m if r["field"]==field]
            self.assertEqual(sum(int(r["n"]) for r in z),2858074)
            self.assertEqual(sum(int(r["H_gt1m"]) for r in z),2880)
            self.assertAlmostEqual(sum(float(r["plus"])-float(r["minus"]) for r in z),7.228722481)
        for r in m:
            z = [s for s in v if (s["field"],s["cell"])==(r["field"],r["cell"])]
            self.assertEqual(len(z),6)
            self.assertAlmostEqual(fmean(float(t["contribution_mm"]) for t in z),float(r["macro_mm"]),places=8)
        for r in read("light_terrain"):
            self.assertTrue(int(r["H_gt1m"])<=int(r["n"]))

    def test_illumination_terrain(self):
        v = read("light_terrain")
        for r in read("ledger"):
            if r["field"] not in ("either","region"):
                continue
            f = "cause" if r["field"]=="either" else "terrain"
            z = [t for t in v if t["view"]==r["view"] and t[f]==r["cell"]]
            self.assertEqual(sum(int(s["n"]) for s in z),int(r["n"]))
            self.assertAlmostEqual(sum(float(s["contribution_mm"]) for s in z),
                                   float(r["contribution_mm"]),places=8)

    def test_paired(self):
        d = read("paired_domain")
        for r in d:
            for prefix in ("valid","fine"):
                self.assertEqual(int(r[prefix+"30"])+int(r[prefix+"270"]),
                                 int(r[prefix+"_both"])+int(r[prefix+"_any"]))
        self.assertEqual(sum(int(r["fine_both"]) for r in d if r["terrain"]=="all"),269354)
        delta = read("differences")
        def key(r):
            return tuple(r[k] for k in ("site","terrain","scenario","layer","state","condition"))
        get = {(key(r),r["kind"]):r for r in delta}
        for r in read("relations"):
            num = int(r["n"])
            a,b,c = [get[key(r),m] for m in ("original","step","PC7")]
            self.assertTrue(int(r["shrunk_both_worse"])<=int(r["shrunk_sum_worse"])<=int(r["shrunk"])<=num)
            for v in (a,b,c):
                self.assertEqual(int(v["n"]),num)
                if num:
                    self.assertEqual(sum(int(v[k]) for k in ("neg","zero","pos")),num)
                else:
                    self.assertEqual(v["mean"],"")
            if num:
                self.assertAlmostEqual(float(a["mean"])+float(b["mean"]),float(c["mean"]),delta=2e-8)
                self.assertEqual(int(a["zero"]),int(r["zero_orig"]))
            if r["condition"]=="all" and r["layer"]=="both" and r["state"]=="SS" and r["scenario"]=="main":
                w = [g for g in read("link") if (r["site"]=="ABC" or g["view"][0]==r["site"])
                     and g["terrain"]==r["terrain"] and g["rule"]=="SS_both"]
                self.assertEqual(sum(int(g["n"]) for g in w),num*2)
        target = get[("ABC","L","main","both","SS","all"),"PC7"]
        self.assertEqual(int(target["n"]),85605)

    def test_witness(self):
        v = read("witness")
        for r in v:
            old = np.array([float(r["raw30"]),float(r["raw270"])])
            pc = np.array([float(r["pc30"]),float(r["pc270"])])
            for x,t in ((old,"raw"),(pc,"pc")):
                self.assertAlmostEqual(abs(x[0]-x[1]),float(r[t+"_abs_gap"]))
            if r["event"]=="closer_both_worse":
                self.assertTrue((np.abs(pc)>np.abs(old)).all())
                self.assertLess(float(r["pc_abs_gap"]),float(r["raw_abs_gap"]))
            elif r["event"]=="close_both_miss":
                self.assertTrue((np.abs(pc)>1).all() and float(r["pc_abs_gap"])<=.25)
            else:
                self.assertTrue((np.abs(pc)<np.abs(old)).all())
                self.assertGreater(float(r["pc_abs_gap"]),float(r["raw_abs_gap"]))


if __name__=="__main__":
    unittest.main(verbosity=2)
