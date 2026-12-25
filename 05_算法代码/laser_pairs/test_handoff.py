"""Synthetic pressure-free delivery test. No image, RDR, real observation or production grant."""
import tempfile
import unittest
from pathlib import Path
from population import collect,check_reference,relative,layout,encode,require
from test_contrasts import suite
from lunokhod_delivery.test_delivery import BatchTests,fake_height
from one_delivery import reserve
from robust import sensitivity
from contrasts import summaries


def example():
    BatchTests.setUpClass()
    fixture=BatchTests()
    raw=layout()[0]
    cases=suite(missing={raw.spots[54].key},point_only={raw.spots[12].key})[0]
    views,flags,states=collect(cases)
    packet=fixture.inputs(rows=flags)
    delivered=fixture.reader.deliver(**packet)
    results=relative(delivered)
    y=check_reference(flags,results)
    require(delivered.stop is None and not delivered.same_complete,"fixture handling")
    heights={p.key:fake_height(i) for i,p in enumerate(raw.spots)}
    for r in delivered.edges:
        if r.delta_mm is not None:
            a,b=r.edge.a,r.edge.b
            require(r.delta_mm==heights[b]-heights[a]==round(1000*(y[b]-y[a])),"relative gauge")
    t,q=summaries(views,y,states,results)
    s=sensitivity(views,y,q)
    require(q["end_point"]=="incomplete" and len(t)==2579,"partial coverage")
    require(s["channel"]["scope"]=="retained_contribution","wrong bias estimand")
    encode(s)
    return q


class Handoff(unittest.TestCase):
    def test_delivery(self):
        q=example()
        self.assertEqual(q["reference_available"],1265)
        self.assertEqual(q["supports"]["common_disc"],1264)

    def test_reservation(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"toy"
            reserve(path,b"0")
            with self.assertRaises(FileExistsError):
                reserve(path,b"1")
            self.assertEqual(path.read_bytes(),b"0")


if __name__=="__main__":
    unittest.main(defaultTest="Handoff")
