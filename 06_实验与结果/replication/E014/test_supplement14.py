"""Synthetic exercise only. No reads of held-out samples, no operations on the real markers."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import supplement14 as s


class TestTransport(unittest.TestCase):
    def test_lock(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"consumed"
            s.consume(p,b"one")
            with self.assertRaises(FileExistsError):
                s.consume(p,b"two")
            self.assertEqual(p.read_bytes(),b"one")

    def test_schema(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp).resolve()
            items=[]
            for i in range(436):
                payload=i.to_bytes(256,"big")
                name=f"window-{i}"
                (folder/(name+".bin")).write_bytes(payload)
                items.append(dict(window=name,file=name+".bin",nbytes=256,sha256=s.sha(payload)))
            labels=[p["file"] for p in items]
            with self.assertRaisesRegex(ValueError,"inventory"):
                s.combined_inventory(folder,items)
            journal=b"{}"+b" "*122782+b"\n"
            (folder/s.LOG).write_bytes(journal)
            with self.assertRaisesRegex(ValueError,"inventory"):
                s.inventory(folder,labels)
            with self.assertRaisesRegex(ValueError,"journal bytes"):
                s.combined_inventory(folder,items)
            with patch.object(s,"JOURNAL",s.sha(journal)):
                with patch.object(Path,"read_bytes",autospec=True,
                                  side_effect=lambda p:journal if p.name==s.LOG else
                                  self.fail("non-journal read")):
                    self.assertEqual(s.combined_inventory(folder,items),[{}])
                (folder/"unknown").write_bytes(b"x")
                with self.assertRaisesRegex(ValueError,"inventory"):
                    s.combined_inventory(folder,items)
                with self.assertRaisesRegex(ValueError,"ambiguous"):
                    s.combined_inventory(folder,items[1:]+items[1:2])

    def test_artificial_packets(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp).resolve()
            items=[]
            # 143 triples, 293 doubles -> 1015 frames.
            for i in range(436):
                n=768 if i<143 else 512
                payload=i.to_bytes(n,"big")
                name=f"case-{i}"
                (folder/(name+".bin")).write_bytes(payload)
                items.append(dict(window=name,file=name+".bin",nbytes=n,sha256=s.sha(payload)))
            with patch.object(s,"INPUT",folder):
                self.assertEqual(s.supplemental_read(items,{},lambda d,e:len(d)),436)
                items[-1]["sha256"]="f"*64
                with self.assertRaisesRegex(ValueError,"packet identity"):
                    s.supplemental_read(items,{},lambda d,e:self.fail("accepted corruption"))


if __name__=="__main__":
    unittest.main()
