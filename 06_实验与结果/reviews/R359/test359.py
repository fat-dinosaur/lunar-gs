"""Synthetic tests only. Run with -I -B. Never import a loader or scorer from the project."""
from fractions import Fraction
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score359 as s
from sampling359 import audit_samples
import examples359 as ex


def args(z, old=None, fb=100., bound=.001):
    z = np.asarray(z, dtype=float)
    m = np.ones_like(z, bool)
    return dict(roi=m.copy(), q=m.copy(), terrain=m.copy(), ref_z_m=z, ref_d_px=fb/z,
                old_d_px=fb/z if old is None else old, fb_px_m=fb, pooled_e073=False, bound_m=bound)


def package(arm, base):
    outputs = {k: arm.copy() if k == "field" else base.copy() for k in s.ARMS}
    idx = {k: np.full_like(arm, 0 if k == "field" else -1, dtype=np.int32)
           for k in outputs if k != "zer"}
    return dict(candidates_px=arm[None].copy(), eligible=np.ones_like(arm[None], bool),
                fallback_px=base.copy(), selected=idx, outputs=outputs)


def assess(ref, a, b, old=None, bound=.001):
    pack = package(100./a, 100./b)
    s.replay(**pack)
    p = s.Panel(**args(ref, old=old, bound=bound))
    verdict = s.compare(p, pack["outputs"])
    json.dumps(verdict, allow_nan=False)
    return verdict


class Protocol(unittest.TestCase):
    def test_shape_and_units(self):
        kw = args([[5.]*6])
        d = kw["ref_d_px"]
        for name, value in (("fb_px_m", -1), ("ref_z_m", kw["ref_z_m"]*1000),
                            ("bound_m", -1.), ("q", kw["q"].astype(int)), ("roi", kw["roi"].T),
                            ("old_d_px", d.T), ("pooled_e073", True)):
            with self.subTest(name=name), self.assertRaises(ValueError):
                s.score(d, **{**kw, name: value})
        with self.assertRaises(TypeError):
            s.score(d)
        with self.assertRaises(ValueError):
            s.score(np.ma.masked_array(d, mask=True), **kw)
        with self.assertRaises(ValueError):
            s.score(d, half=True, **kw)

    def test_unit_thresholds(self):
        # fB=12. A -1m and a +1m difference are not failures.
        z = np.array([[3., 3., 3., 3., 3., 3., 3., 3., 3.]])
        d = np.array([[6., 3., 8., 9., 2., 0., -1., np.nan, np.inf]])
        row = s.score(d, **args(z, fb=12.))["main"]
        self.assertEqual([row[k] for k in ("n","answered","missing","gt1_answered","fail")],
                         [9, 5, 4, 3, 7])
        self.assertEqual((row["near_gt1m"], row["far_gt1m"]), (2,1))
        self.assertEqual((row["le1px"], row["gt1_le4px"], row["gt4px"]), (1,3,1))
        self.assertIsNone(row["complete_mae_mm"])
        self.assertEqual(row["capped_mm"], 1000.)
        self.assertEqual(row["fine_hits"], 1)
        self.assertAlmostEqual(row["bias_mm"], 1000.*(-1.+1.-1.5+12/9-3+3)/5)
        # Historical binary64 comparison and exact ratio disagree at this machine boundary.
        almost = 69.47970399336606
        self.assertGreater(Fraction(s.FB_T11)/Fraction(almost), 9)
        row = s.score(np.array([[almost]]), **args([[8.]], fb=s.FB_T11))
        self.assertEqual(row["main"]["gt1_answered"], 0)

    def test_alpha_and_half(self):
        a = np.array([[.01, .50, 1., 1.01, np.nan, 0., -.1]])
        kw = args([[4.]*7])
        x = kw["ref_d_px"]
        self.assertEqual(s.score(x,alpha=a,**kw)["main"]["answered"], 3)
        self.assertEqual(s.score(x,alpha=a,half=True,**kw)["main"]["answered"], 2)

    def test_refusal_and_strata(self):
        z = np.array([[4.]*5])
        prior = np.array([[25., 20., 10., 25., np.nan]])
        kw = args(z, old=prior)
        d = np.array([[25., 25., 25., 10., 25.]])
        a = s.score(d, **kw)
        d[0, 3] = np.nan
        b = s.score(d, **kw)
        self.assertEqual([a[k]["n"] for k in ("tt","main","fine","middle","coarse","outside")],
                         [5, 4, 2, 1, 1, 1])
        self.assertEqual(a["coarse"]["recovered_to_1m"],1)
        self.assertEqual(a["main"]["newly_bad_or_missing"],1)
        self.assertLess(b["main"]["conditional_mae_mm"],a["main"]["conditional_mae_mm"])
        for k in ("n","fail","capped_mm"):
            self.assertEqual(b["main"][k],a["main"][k])
        self.assertFalse(b["fine"]["mean_protected"])

    def test_no_wrap_missing_edge(self):
        z = np.array([[5.]*5]*2)
        kw = args(z)
        d = kw["ref_d_px"].copy()
        d[1,-1] = np.nan
        a = s.score(d, **kw)["x4"]["fine"]
        self.assertEqual((a["n"], a["missing"], a["capped_mm"]), (2,1,500.))
        kw["roi"][0,2] = False
        self.assertEqual(s.score(d,**kw)["x4"]["fine"]["n"],2)  # endpoint-only legacy rule

    def test_unchanged_outside_reference(self):
        ref = np.full((3,9),4.)
        kw = args(ref)
        kw["roi"][:, 1] = False
        kw["q"][:, 2] = False
        kw["terrain"][:, 3] = False
        first = s.score(kw["ref_d_px"],**kw)
        for k in ("ref_z_m", "ref_d_px", "old_d_px"):
            kw[k][:,1:3] = np.nan
        self.assertEqual(s.score(kw["ref_d_px"],**kw), first)
        self.assertEqual(first["detail_vs_flat"]["x4"]["n"], 0)
        self.assertEqual(first["main"]["n"], 18)
        kw["q"][:]=False
        empty = s.score(kw["ref_d_px"],**kw)
        self.assertIsNone(empty["fine"]["mean_protected"])
        self.assertIsNone(empty["detail_vs_flat"]["pooled"]["gain_mm"])
        self.assertIsNone(empty["main"]["complete_mae_mm"])
        json.dumps(empty, allow_nan=False)

    def test_full_shape_artificial_counts(self):
        # Purely invented grid. 731 long runs plus one singleton remove 4*731+1 x4 edges.
        shape = (385,1281)
        z = np.full(shape, 8.)
        fine = np.zeros(shape,bool)
        length, extra = divmod(50702,731)
        for i in range(731):
            offset = (i%2)*100
            fine[i//2, offset:offset+length+int(i<extra)] = True
        fine[-1,-1] = True
        mask = fine.copy()
        mask.ravel()[np.flatnonzero(~mask)[:75660-50703]] = True
        old = np.where(fine,s.FB_T11/8.,s.FB_T11/10.)
        kw = args(z, old=old, fb=s.FB_T11)
        kw.update(roi=mask, pooled_e073=True)
        a = s.score(kw["ref_d_px"],**kw)
        self.assertTrue(a["pooled_e073"])
        self.assertEqual(a["coarse"]["recovered_to_1m"],24957)
        self.assertEqual(a["x4"]["fine"]["n"],47778)
        kw["roi"][-1,-1] = False
        with self.assertRaises(ValueError):
            s.score(kw["ref_d_px"],**kw)

    def test_random_scalar(self):
        # Independent element and edge loops. Missing predictions never change eligible samples.
        rng=np.random.default_rng(359)
        for _ in range(24):
            shape = (9,14)
            z = rng.uniform(3.,7.,shape)
            pred = z + rng.uniform(-1.75,1.75,shape)
            d = 100./pred
            old = 100./(z+rng.uniform(-1.2,1.2,shape))
            old[rng.random(shape) < .1] = np.nan
            d[rng.random(shape) < .12] = np.nan
            kw = args(z, old=old)
            for k in ("q","roi","terrain"):
                kw[k] = rng.random(shape) > .05
            report = s.score(d,**kw)
            tt = kw["q"] & kw["roi"] & kw["terrain"]
            main = tt & np.isfinite(old)
            fine = main & (abs(z-100./old)<=1.) & (abs(100./z-old)<=1.)
            for group, mask in (("main",main),("fine",fine),("tt",tt)):
                loss, edge = [], []
                for y,x in zip(*np.where(mask)):
                    e = 100./d[y,x]-z[y,x]
                    loss.append(abs(e))
                    if x>=4 and mask[y,x-4]:
                        edge.append(abs(e-100./d[y,x-4]+z[y,x-4]))
                for seq, row in ((loss,report[group]),(edge,report["x4"][group])):
                    charged = [min(1.,v) if np.isfinite(v) else 1. for v in seq]
                    self.assertEqual(row["n"],len(seq))
                    self.assertEqual(row["fail"],sum(not(v<=1.) for v in seq))
                    if seq:
                        self.assertAlmostEqual(row["capped_mm"],1000*sum(charged)/len(seq))
            for name,(dy,dx,k) in s.STENCILS.items():
                seq = []
                for y,x in zip(*np.where(tt)):
                    ids = [(y+j*dy,x+j*dx) for j in range(-k,k+1)]
                    if all(0<=r<shape[0] and 0<=c<shape[1] and tt[r,c] for r,c in ids):
                        a,b = ids[0], ids[-1]
                        seq.append(abs((100./d[y,x]-z[y,x])-.5*(100./d[a]-z[a]+100./d[b]-z[b])))
                item = report["detail_vs_flat"][name]
                self.assertEqual(item["n"],len(seq))
                if seq:
                    charged = [min(1.,v) if np.isfinite(v) else 1. for v in seq]
                    self.assertAlmostEqual(item["capped_mm"],1000*sum(charged)/len(seq))


class Sampling(unittest.TestCase):
    def test_exposure(self):
        L,R = np.zeros((1,18)),np.zeros((1,18))
        L[0,15:18] = [0., .5, 1.]
        R[0,5:11] = [1., 0., .25, .5, 0., 1.]
        valid = np.ones_like(L,bool)
        g = {k: np.array([[0. if k=="zero" else -1.,0.]]) for k in s.ARMS if k!="zer"}
        taps = {k: np.array([[[0.,0.],[.5,.5],[1.,1.]]]) for k in g}
        taps["zero"] = np.array([[[0.,.25],[.5,.5],[1.,0.]]])
        kw = dict(left=L,right=R,valid_left=valid,valid_right=valid.copy(),
                  centers_xy=np.array([[16,0]]), offsets_xy=np.array([[-1,0],[0,0],[1,0]]),
                  d_px=np.array([8.]), gradients=g, samples=taps)
        self.assertEqual(audit_samples(**kw)["common_taps"],3)
        kw["valid_right"][0,10]=False
        for k in ("field","depth","ablation"):
            taps[k][0,2]=np.nan
        row=audit_samples(**kw,policy="native")
        self.assertEqual((row["common_taps"],row["unequal_native_taps"]),(2,1))
        with self.assertRaises(ValueError):
            audit_samples(**kw)
        taps["zero"][0,2]=np.nan
        self.assertEqual(audit_samples(**kw)["common_taps"],2)
        taps["field"][0,0,1]=.01
        with self.assertRaises(ValueError):
            audit_samples(**kw)

    def test_positive_taps(self):
        im=np.array([[0.,.5,1.]])
        valid=np.ones_like(im,bool)
        g={k:np.zeros((1,2)) for k in s.ARMS if k!="zer"}
        a=np.array([[[1.,.25]]])
        kw=dict(left=im,right=im,valid_left=valid.copy(),valid_right=valid,
                centers_xy=np.array([[2,0]]),offsets_xy=np.array([[0,0]]),
                d_px=np.array([1.5]),gradients=g,samples={k:a for k in g})
        self.assertEqual(audit_samples(**kw)["common_taps"],1)
        valid[0,0]=False
        with self.assertRaises(ValueError):
            audit_samples(**kw)
        kw["d_px"][0]=1.
        a[0,0,1]=.5
        self.assertEqual(audit_samples(**kw)["common_taps"],1)
        kw["d_px"][0]=3.
        a[:]=np.nan
        self.assertEqual(audit_samples(**kw)["no_shared_tap_rows"],1)


class Critique(unittest.TestCase):
    def test_examples(self):
        v = ex.rounded(ex.make())
        p = v["period"]
        self.assertTrue(all(row["x4_mm"]==0. for row in p.values()))
        self.assertEqual([p[k]["h1_mm"] for k in ("flat","shifted","reversed","correct")],
                         [30.,30.,60.,0.])
        self.assertEqual(p["shifted"]["residual_rms_mm"],30.)
        self.assertEqual(p["reversed"]["scale"],-1.)
        self.assertEqual(v["noise"],dict(gain_mm=.5,lower_gain_mm=-.3))
        self.assertEqual([v["survivors"][k]["mm"] for k in ("old_only_a","old_only_b","all_a","all_b")],
                         [0.,30.,45.,15.])
        self.assertEqual(v["patch"]["depth"],v["patch"]["field"])
        self.assertEqual(v["patch"]["zero"]["chosen"],9)
        self.assertEqual(v["patch"]["depth"]["chosen"],8)
        self.assertEqual(v["patch"]["depth"]["valid_if_x10_missing"],[False,True])
        a,b = v["covariance"]
        self.assertEqual(a["left"],b["left"])
        self.assertEqual(a["gradient"][0],-b["gradient"][0])
        self.assertEqual(v["mixture"]["derivative"],.5)

    def test_rational_grid(self):
        # All breakpoints have denominator 8. Brute force over every reference eighth.
        grid = list(range(-12,13,2))+[None]
        cases = [(a,b,t) for a in grid for b in grid for t in range(-10,11)]
        x,y,z = np.array(cases,dtype=float).T/8
        def charge(v,r):
            return min(abs(v-r),8) if v is not None else 8
        for radius in (0,1,5,10):
            expected = [min(charge(b,i)-charge(a,i) for i in range(t-radius,t+radius+1))/8
                        for a,b,t in cases]
            np.testing.assert_array_equal(s.lower_gain(x,y,z,radius/8), expected)

    def test_mask_bank(self):
        y,x=np.indices((5,5))
        z=6.+.125*x*y
        p=s.Panel(**args(z))
        d = p.score(100./np.full_like(z,6.))["detail_vs_flat"]
        self.assertLess(d["x1"]["capped_mm"],1.e-8)
        self.assertLess(d["y1"]["capped_mm"],1.e-8)
        self.assertAlmostEqual(d["diag1"]["capped_mm"],125.)
        self.assertAlmostEqual(d["anti1"]["capped_mm"],125.)

    def test_replay(self):
        base = np.full((1,5),10.)
        base[0,0] = np.nan
        a = np.full_like(base,11.)
        pack = package(a,base)
        row=s.replay(**pack)
        self.assertEqual(row["field"]["changed"],5)
        self.assertEqual(row["zero"]["missed"],1)
        self.assertEqual(row["zero"]["versus_field"]["control_only_fallback"],5)
        for group,key,pos,val in (
                ("selected","field",(0,0),-2), ("selected","field",(0,0),1),
                ("outputs","field",(0,1),np.nextafter(11.,12.)),
                ("outputs","depth",(0,0),10.), ("outputs","zer",(0,1),10.1)):
            p=package(a,base)
            p[group][key][pos]=val
            with self.assertRaises(ValueError):
                s.replay(**p)
        pack["eligible"][0,0,1]=False
        with self.assertRaises(ValueError):
            s.replay(**pack)

    def test_coverage_only(self):
        for tail in ([],[1000.]):
            ref = np.array([[10.,10.,10.25,10.,10.,10.]+[10.]*len(tail)])
            a,b = ref.copy(),ref.copy()
            b[0,5:]=np.nan
            if tail:
                a[0,-1]=tail[0]
            report = assess(ref,a,b,old=100./b)
            r=report["paired_detail"]["depth"]["pooled"]
            self.assertGreater(r["lower_gain_mm"],0.)
            self.assertEqual(r["paired_gain_mm"],0.)
            self.assertEqual(r["paired_lower_mm"],0.)
            self.assertAlmostEqual(r["gain_mm"],r["paired_gain_mm"]+r["added_gain_mm"]+r["lost_gain_mm"])
            self.assertEqual(report["screen"],"fail")
            self.assertIn("depth/paired",report["failed"])
            if tail:
                self.assertIn("depth/unsafe_fill",report["failed"])

    def test_noise_reversal_at_points(self):
        ref=np.array([[10.,10.,10.25,10.,10.]])
        b=np.full_like(ref,10.)
        a=ref+.0499
        r=assess(ref,a,b,old=100./b)
        self.assertEqual(r["selection_screen"],"conditional_gain")
        self.assertEqual(r["screen"],"point_risk")
        delta=r["point_margins"]["zer"]["main"]["complete_lower_mm"]
        self.assertLess(delta,0.)
        t=ref.copy()
        t[0,2]-=.001
        self.assertLess(abs(a-ref).mean(),abs(b-ref).mean())
        self.assertGreater(abs(a-t).mean(),abs(b-t).mean())

    def test_old_is_not_fallback(self):
        ref=np.array([[10.,10.,10.25,10.,10.]])
        b=np.full_like(ref,10.)
        r=assess(ref,(ref+b)/2,b)
        self.assertEqual(r["selection_screen"],"conditional_gain")
        self.assertFalse(r["scores"]["field"]["fine"]["mean_protected"])
        self.assertEqual(r["screen"],"legacy_not_preserved")

    def test_positive_null_and_tie(self):
        ref=np.array([[10.,10.,10.25,10.,10.]])
        b=np.full_like(ref,10.)
        r=assess(ref,ref,b)
        self.assertEqual(r["screen"],"conditional_gain")
        self.assertEqual(r["transitions_tt"]["zer"]["closer"],1)
        self.assertEqual(assess(ref,ref,b,bound=None)["screen"],"nominal_only")
        self.assertEqual(assess(ref,ref,b,bound=.1)["screen"],"noise_unresolved")
        self.assertEqual(assess(ref,b,b)["screen"],"fail")
        self.assertEqual(assess(ref,ref,ref)["screen"],"fail")


if __name__ == "__main__":
    unittest.main(verbosity=2)
