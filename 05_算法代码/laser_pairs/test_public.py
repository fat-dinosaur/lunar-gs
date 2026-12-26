"""Synthetic end-to-end dry run. No live path, position-only inventory plus 219 toy packets."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from population import layout,collect,read,encode,file_digest,sha
from lunokhod_delivery.test_delivery import imitations,synthetic_reader
from test_contrasts import suite
from precheck import exercise
import score_public as score
import one_delivery as delivery
import receipt


class Replay(unittest.TestCase):
    def test_artificial(self):
        raw,sites,pts,edges=layout()
        packets=imitations(raw.plan)
        fake=synthetic_reader(raw.plan,packets)
        def inventory():
            return fake,sites,pts,edges
        views,flags,states=collect(suite(missing={raw.spots[73].key},point_only={raw.spots[17].key})[0])
        history=exercise(views,flags,states)
        a,b,p,j="1"*40,"2"*40,"3"*64,"4"*64
        with TemporaryDirectory() as d, ExitStack() as scope:
            root=Path(d)
            claim,out=root/"toy.json",root/"out"
            pre,lock,witness=root/"precheck.json",root/"lock.json",root/"witness.json"
            receipt.write_new(lock,dict(scoring=dict(dummy="f"*64)))
            receipt.write_new(witness,dict(toy=True))
            sig=file_digest(witness)
            receipt.write_new(pre,dict(study="E008",predictions=p,prediction_revision=a,
                              job=j,witness=sig,checks=list(history),freeze=file_digest(lock)))
            for name,data in packets:
                (root/name).write_bytes(data)
            for module in (delivery,score,receipt):
                scope.enter_context(patch.multiple(module,LOCK=lock,CHECK=root,WITNESS=witness))
            scope.enter_context(patch.object(receipt,"layout",inventory))
            scope.enter_context(patch.multiple(delivery,CLAIM=claim,OUT=out,REHEARSAL=pre,SOURCE=root,
                                layout=inventory,approved=lambda *args:(views,flags,states)))
            delivery.release(p,b,sig)
            self.assertEqual(claim.read_bytes(),(out/"claim.json").read_bytes())
            grant=read(claim)
            score.attest(grant,p,sig,flags,a,j)
            with self.assertRaises(ValueError):
                score.attest(dict(grant,eligible=5),p,sig,flags,a,j)
            sheet=read(out/"relative.json")
            manifest=read(out/"release.json")
            rows,q=score.calculate(views,flags,states,sheet)
            self.assertEqual(manifest["summary_sha256"],sha(encode(q)))
            self.assertEqual(manifest["trials_sha256"],sha(encode(rows)))
            self.assertTrue(len(rows)==2579 and q["end_point"]=="incomplete")
            self.assertLess(len(encode(q)),2_000_000)
            self.assertEqual(q["reference_available"],1265)
            with self.assertRaises(FileExistsError):
                delivery.release(p,b,sig)


if __name__=="__main__":
    unittest.main()
