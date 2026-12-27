"""No new random draws. Control isolation and equality of flat inputs on pilot seed 3."""
from pathlib import Path
from types import SimpleNamespace as Box
from unittest.mock import patch
import sys
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/p) for p in ("02_高斯泼溅学习","04_月球数据","05_算法代码")]
from shape_gate import estimate as e


class Inputs(unittest.TestCase):
    def test_error(self):
        geom=Box(lambert=0.,law_axis=1.)
        def finish(y,*args):
            if y==-1:
                raise ValueError("second endpoint failed")
            return (Box(depth_m=.31,mse=.06),)
        with patch.object(e,"ratios",return_value=0.),patch.object(e,"finish",finish), \
                patch.object(e,"solve",return_value=(Box(depth_m=.45),)):
            r=e.controls(np.zeros(0),geom)
        self.assertEqual(r,dict(endpoint_error="ValueError",endpoint=0.,profile_error="",
                                profile=.45,geom=.31,geom_error=""))

    def test_flat(self):
        from shape_gate import scene
        o=scene.optics()
        def flat(flag):
            _,items=scene.generate(3,pilot=True,flat_only=flag,opt=o)
            return {(r["law"],r["turn"],r["world"]):r["image"] for r,_ in items if not r["truth"]}
        a,b=flat(True),flat(False)
        self.assertEqual(len(a),16)
        self.assertEqual(len(set(a.values())),8)
        self.assertEqual(a,b)


if __name__=="__main__":
    unittest.main()
