"""Regression and corruption tests for the archived development comparison."""
import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pit_inverse import compare as b


class TableTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rows=b.read_b()
        cls.summary=b.summarise(cls.rows)
        cls.pairs=list(b.differences(cls.rows))

    def test_categories(self):
        self.assertEqual([b.tag(d,e) for d,e in ((1,2),(3,-2),(-1,2),(-2,-3),
                (-1e-8,2),(1,1e-15),(None,0))],["pp","pn","np","nn","tie","tie","shift"])
        self.assertEqual(b.as_csv(self.summary),(b.RECORD/"B_contrasts.csv").read_bytes())
        self.assertEqual(len(self.summary),729)
        for r in self.summary:
            self.assertEqual(sum(r[f] for f in ("pp","pn","np","nn","tie","shift")),r["n"])

    def test_fail_closed(self):
        for field,val in (("a_normal","NaN"),("method",""),("a_out","9999"),
                          ("mse","0"),("depth","0.1"),("unsupported","1"),
                          ("b_img_sha","f"*64),("albedo_sha","e"*64),
                          ("corr_crop","1"),("b_turn","1")):
            with self.subTest(field=field):
                bad=list(self.rows)
                bad[0]=dict(bad[0],**{field:val})
                with self.assertRaises(ValueError):
                    b.audit(bad)
        with self.assertRaises(ValueError):
            b.audit(self.rows[:-1])

    def test_false_improvements(self):
        flat=[r for r in self.pairs if r["ref"]=="zero" and r["world"]!="P"
                    and r["method"]=="transport" and r["mse"]>b.TOL_M]
        self.assertEqual(len(flat),60)
        self.assertEqual(sum(r["noise"]=="0.0" for r in flat),38)
        self.assertTrue(all(r["delta"]<-b.TOL_D for r in flat))
        self.assertEqual(sum(min(r["inside"],r["outside"])>b.TOL_M for r in flat),30)
        self.assertEqual(len({r["group"] for r in flat}),8)
        self.assertAlmostEqual(max(-r["delta"] for r in flat),.033060878,places=8)

    def test_group_weighting(self):
        for m,expected in (("negative",[0,0,0]),("shift",[58,30,103]),("transport",[128]*3)):
            pairs=[r for r in self.pairs if r["world"]=="P" and r["ref"]=="zero" and r["method"]==m]
            self.assertEqual([sum(r[k]>b.TOL_M for r in pairs) for k in
                              ("mse","inside","outside")],expected)
            if m=="shift":
                self.assertTrue(all(r["delta"] is None for r in pairs))
                for key,sign in (("inside",-1.),("outside",1.)):
                    for g in range(8):
                        self.assertGreater(sign*sum(r[key] for r in pairs if r["group"]==str(g)),0)

    def test_crop_and_coverage(self):
        vals=[abs(float(r["depth"])-float(r["corr_crop"])) for r in self.rows
              if r["method"]=="corr" and r["b_turn"]=="0"]
        self.assertEqual(len(vals),192)
        self.assertAlmostEqual(max(vals),.00019197167727,places=12)
        self.assertAlmostEqual(sum(vals)/len(vals),.00002495032789,places=12)
        self.assertTrue(all(r["a_out"]==r["unsupported"]=="0" for r in self.rows))


if __name__=="__main__":
    unittest.main()
