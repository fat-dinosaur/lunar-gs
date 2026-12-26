"""Regression tests against the disclosed E016 development batch only."""
import unittest
from copy import deepcopy
from fractions import Fraction as F
from io import BytesIO
import tempfile
import numpy as np

import score16 as s
from paired_batch import generate_batch,reveal
from paired_batch.public import archive
from predict16 import output,load_data,ledger
from guarded_relief import predict


class Tests(unittest.TestCase):
    def test_geometry(self):
        for x in range(14,19):
            for y in range(14,19):
                measure,c,r=s.hidden([x,y])
                self.assertEqual(measure(.25+s.X/64+s.Y/32),0)
                self.assertEqual(measure(c.astype(float)),1)
                self.assertEqual(measure(r.astype(float)),-1)
        h=np.arange(33**2).reshape(33,33)
        self.assertTrue((s.denorm(h)[0]==[[-4,4],[-8,8],[-12,12]]).all())

    def test_cut(self):
        # All thresholds reached exactly except motion (54.45 cells is not integral).
        val={"initial":dict(height=F(1,50),contrast=F(1,100))}
        for rival in s.RIVALS:
            val[rival]=dict(height=F(),contrast=F(),relief=F(1,10))
        val["proposed"]=dict(height=F(-1,200),contrast=F(),relief=F(1,10))
        rows={"direct1":dict(moved=55,recovered=1)}
        data={key:deepcopy((rows,val)) for key in s.LEVELS}
        self.assertEqual([s.test_group(0,data)[k] for k in ("h1","h2")],[1,1])
        data[s.LEVELS[0]][0]["direct1"]["moved"]-=1
        data[s.LEVELS[1]][1]["proposed"]["height"]+=F(1,2**60)
        self.assertEqual([s.test_group(0,data)[k] for k in ("h1","h2")],[0,0])

    def test_boxes_and_injections(self):
        import torch
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as top:
            folder=s.Path(top)
            a,b=generate_batch(bytes(range(32)),folder/"v",folder/"i",dev=True)
            records=reveal(folder/"v",a,dev=True)
            hashes=s.json.loads((folder/"i/manifest.json").read_bytes())
            key=next(k for k,r in records.items() if r["level"]=="a_pit")
            c,z=load_data(folder/"i"/(key+".npz"),hashes[key])
            x=predict(c,z,verified_nonempty=True)
            raw=archive(**x)
            row=output(raw)
            s.one(key,records[key],row,(c,z))
            with self.assertRaises(ValueError):
                output(raw+b"x")
            bad=deepcopy(row)
            bad["upper"]=np.minimum(bad["upper"],records[key]["truth_m"]-.01)
            self.assertRaises(ValueError,s.one,key,records[key],bad,(c,z))
            bad=deepcopy(row)
            bad["proposed"][0,0]+=1/2**41
            self.assertRaises(ValueError,s.one,key,records[key],bad,(c,z))
            bad=deepcopy(row)
            bad["proposed1"][:]=row["initial"]+2
            self.assertRaises(ValueError,s.one,key,records[key],bad,(c,z))


if __name__=="__main__":
    unittest.main()
