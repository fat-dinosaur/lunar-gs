"""Full public denominators with invented relative heights and prediction masks."""
from copy import deepcopy
from fractions import Fraction
import unittest

from .population import design, SIZES, references, observations, ORBITS
from .score import score, flag, gain, edge_vectors, counts


def fixture(full=True):
    centers,order,blocks,edges=design()
    rows=[]
    relative={}
    for c in centers:
        spots=[]
        for j,k in enumerate(blocks[c["window"]]):
            base=dict(key=k)
            relative[k]=100*j
            for d,n in SIZES.items():
                values=[.1*j]*n
                values[2]+=.25*int(k.rsplit("/",1)[1])
                if not full:
                    values=[None]*n
                base[d]=dict(point_full=full,disc_full=full,point_m=list(values),disc_m=values)
            spots.append(base)
        rows.append(dict(spots=spots,result=dict(status="ok" if full else "test")))
    return rows,[dict(window=w,local_id=k,relative_mm=relative[k] if full else None,
                      reason="" if full else "prediction_missing") for w,k in order]


def rehearse(rows):
    """Repeat the support of the sealed predictions, using no real reference."""
    beams,eligible,order,edges=observations(rows)
    out={}
    for mode in ("empty","all"):
        records=[]
        index={}
        for w,k in order:
            ok=eligible[k] and mode=="all"
            delta=index.setdefault(w,0)*100 if ok else None
            index[w]+=int(ok)
            reason="" if ok else ("radius_missing" if eligible[k] else "prediction_missing")
            records.append(dict(window=w,local_id=k,relative_mm=delta,reason=reason))
        trials,summary,strata=score(rows,records,False)
        if len(trials)!=10749 or len(strata)!=16*4*26:
            raise ValueError("denominator")
        check={}
        for key,x in summary["groups"].items():
            check[key]={}
            for d in SIZES:
                y=x[d]
                n=y["available"]
                if n!=(0 if mode=="empty" else y["predicted"]):
                    raise ValueError("synthetic reference availability")
                if not n:
                    for result in y["methods"].values():
                        if result["mae_m"] is not None or result["service5"]!=5.:
                            raise ValueError("empty scoring")
                check[key][d]=dict(n=n,coverage=y["coverage"])
        out[mode]=check
    return out


class TestService(unittest.TestCase):
    def test_empty(self):
        rows,records=fixture(False)
        trial,s,t=score(rows,records,False)
        self.assertEqual(len(trial),10749)
        self.assertFalse(s["primary"]["passes"])
        a=s["groups"]["same_disc"]["common6"]
        self.assertEqual(a["methods"]["gs"]["service5"],5.)
        self.assertIsNone(a["methods"]["gs"]["mae_m"])
        self.assertEqual(s["primary"]["potential_low_m"],-5.)
        self.assertEqual(s["primary"]["potential_high_m"],5.)
        self.assertTrue(all(r["reference_mm"] is r["gs_error_m"] is None for r in trial))
        self.assertEqual(len(t),1664)

    def test_full(self):
        rows,records=fixture()
        trial,s,t=score(rows,records,True)
        a=s["groups"]["same_disc"]["common6"]
        self.assertTrue(s["primary"]["passes"])
        self.assertFalse(s["primary"]["reverse_passes"] or s["secondary"]["all_pass"])
        self.assertLess(a["methods"]["gs"]["mae_m"],1.e-12)
        self.assertEqual(a["coverage"],1.)
        expected=sum(abs(int(e.a[-1])-int(e.b[-1]))*e.weight/4 for e in design()[-1] if e.kind=="same")
        self.assertAlmostEqual(float(expected),s["primary"]["net_m"])
        self.assertEqual(len(t),1664)
        self.assertEqual(len(trial),10749)
        self.assertEqual(trial[0]["reference_mm"],100)
        self.assertAlmostEqual(trial[0]["prior_error_m"],.25)

    def test_nested(self):
        rows,records=fixture()
        x=rows[0]["spots"][0]["common"]
        x["disc_full"]=False
        x["disc_m"]=[None]*10
        trials,s,t=score(rows,records,False)
        d=s["groups"]["same_disc"]
        self.assertEqual(d["common"]["available"],4201)
        self.assertEqual(d["common6"]["available"],4202)
        self.assertEqual(d["loss_to_common"]["predicted_mass"],1/256)
        self.assertEqual(s["groups"]["same_point"]["common"]["available"],4202)
        x["disc_m"]=[0.]*10
        self.assertRaises(ValueError,observations,rows)

    def test_missing(self):
        rows,r=fixture()
        beams,eligible,order,edges=observations(rows)
        for key,v in (("window","x"),("reason","unknown"),("relative_mm",False),("relative_mm",1)):
            bad=[{**r[0],key:v}]+r[1:]
            self.assertRaises(ValueError,references,order,eligible,bad)
        bad=[dict(r[0],relative_mm=None,reason="radius_missing")]+r[1:]
        self.assertRaises(ValueError,references,order,eligible,bad)
        bad[1]=dict(bad[1],relative_mm=0)
        refs,cnt=references(order,eligible,bad)
        t,d,z=edge_vectors(edges[0],beams,refs,"fixed","point")
        self.assertTrue(t is z is None and d is not None)
        self.assertEqual(cnt["radius_missing"],1)
        self.assertRaises(ValueError,references,order,eligible,r[::-1])

    def test_exact_and_leave(self):
        self.assertEqual(counts(design()[-1],[e.kind=="same" for e in design()[-1]])[1],1)
        m=[Fraction(1,32)]*16
        w=[.001]*16
        self.assertTrue(flag(sum(m),w,m)["passes"])
        self.assertFalse(flag(sum(m)-Fraction(1,10**20),w,m)["passes"])
        self.assertFalse(flag(sum(m),[.01/16]*16,m)["passes"])
        self.assertFalse(flag(sum(m),[.4]+[-.0001]*15,m)["passes"])
        self.assertFalse(flag(sum(m),w,[0]+m[1:])["passes"])
        z=gain([6,-3,7],[4,-4,-10],[.125,.125,.125],.375,5)
        self.assertEqual(z["net_m"],0.)
        self.assertEqual(z["cancellation"],1.)
        self.assertEqual(z["conditional_prediction_difference_m"],20/3)


if __name__=="__main__":
    unittest.main()
