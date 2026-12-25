"""Synthetic only. Use public beam keys, fake relative readings and no access to RDR."""
from copy import deepcopy
from fractions import Fraction
from types import SimpleNamespace
import unittest

from population import *
from contrasts import score,estimate


def suite(missing=(),point_only=()):
    reader,sites,pts,edges=layout()
    rows=[]
    for idx,s in enumerate(sites,1):
        keys=s["point_keys"].split("|")
        pos=dict(key=f"{idx:03d}",site=s["site"],frames=int(s["frames"]),orbit=int(s["orbit"]),
                 lon_E=float(s["lon_e_deg"]),lat_N=float(s["lat_n_deg"]),point_keys=keys,
                 same_edges=int(s["same_edges"]))
        same=[dict(key_a=e.a,key_b=e.b,bin15=e.angle,inv_weight=e.inv) for e in edges
              if e.kind=="same" and e.site==s["site"]]
        r=dict(binding=dict(position=pos),result=dict(status="ok"),spots=[],same_edges=same)
        if all(k in missing for k in keys):
            r["result"]["status"]="weak"
        for k in keys:
            p=pts[k]
            m,n=int(p["record"]),int(p["spot"])
            # Independent large additive offset for each station, plus an arbitrary common slope.
            v=[idx*3+n*gain+m*.125 for gain in (4.,2.,3.,0.,1.,-1.)]
            ok=k not in missing
            full=ok and k not in point_only
            nom=dict(point_full=ok,disc_full=full,point_m=list(v) if ok else [None]*6,
                     disc_m=list(v) if full else [None]*6)
            r["spots"].append(dict(key=k,spot=n,record=m,lon_E=float(p["lon_e_deg"]),
                                   lat_N=float(p["lat_n_deg"]),common=nom,fixed=deepcopy(nom)))
        rows.append(r)
    views,flags,states=collect(rows)
    values=[]
    for p,f in zip(reader.spots,flags,strict=True):
        dz=None if f.flags else -3000000+int(pts[p.key]["record"])*125
        values.append(SimpleNamespace(key=p.key,site=p.site,height_mm=dz,flags=f.flags))
    d={x.key:x.height_mm for x in values}
    y=relative(SimpleNamespace(stop=None,points=values,edges=[SimpleNamespace(edge=e,delta_mm=estimate(e,d))
                                                         for e in reader.plan.edges]))
    return rows,y


class Checks(unittest.TestCase):
    def test_sign(self):
        rows,y=suite()
        tbl,q=score(rows,y)
        encode(q)
        self.assertEqual(q["end_point"],"complete")
        self.assertEqual(len(tbl),2579)
        for kind in ("same","cross"):
            part=q["edges"][kind]["common_disc"]
            self.assertTrue(part["complete"])
            self.assertEqual(part["full"]["methods"]["gs"]["mae_m"],0.)
            edges=[e for e in layout()[-1] if e.kind==kind]
            val=float(sum(e.mass*abs(e.j-e.i) for e in edges))
            self.assertAlmostEqual(part["full"]["gain_m"]["inverse"],val,places=12)
        self.assertTrue(all(r["relative_mm"] in (0,125,250) for r in y))

    def test_partial(self):
        k=layout()[0].spots[-1].key
        rows,y=suite(point_only={k})
        tbl,q=score(rows,y)
        self.assertEqual(q["end_point"],"incomplete")
        self.assertIsNone(q["edges"]["same"]["common_disc"]["full"])
        self.assertTrue(q["edges"]["same"]["common_point"]["complete"])
        self.assertEqual(q["supports"]["common_disc"],1265)
        self.assertEqual(q["reference_available"],1266)
        for r in tbl:
            if r["a"]==k or r["b"]==k:
                self.assertIsNone(r["gs_error_m"])
                self.assertFalse(r["delivered"])

    def test_pass_missing(self):
        keys={p.key for p in layout()[0].spots if p.key.startswith("8155/")}
        rows,y=suite(missing=keys)
        tbl,q=score(rows,y)
        encode(q)
        s=q["edges"]["same"]["common_disc"]
        self.assertIsNone(s["conditional_equal_orbit_gain_m"])
        self.assertIsNotNone(s["omit_one"]["8155"]["full_gain_m"])
        self.assertIsNone(s["omit_one"]["1028"]["full_gain_m"])
        self.assertEqual(s["evaluated_mass"],.875)

    def test_empty(self):
        rows,y=suite(missing=set(layout()[2]))
        tbl,q=score(rows,y)
        encode(q)
        s=q["edges"]["same"]["common_disc"]
        self.assertFalse(s["complete"])
        self.assertEqual(s["evaluated_mass"],0.)
        self.assertIsNone(s["conditional"]["gain_m"]["inverse"])
        self.assertEqual(len(tbl),2579)

    def test_invalid(self):
        rows,y=suite()
        with self.assertRaises(ValueError):
            score(rows,y[::-1])
        with self.assertRaises(ValueError):
            score(rows[:-1],y)
        r=deepcopy(rows)
        r[-1]["same_edges"][0]["inv_weight"]+=1
        with self.assertRaises(ValueError):
            score(r,y)
        r=deepcopy(rows)
        r[0]["spots"][0]["common"]["disc_m"][5]=None
        with self.assertRaises(ValueError):
            score(r,y)
        y[0]["relative_mm"]=1
        with self.assertRaises(ValueError):
            score(rows,y)


if __name__=="__main__":
    unittest.main()
