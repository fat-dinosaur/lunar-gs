"""Failure injection using placeholders only. Does not call preflight or adjudicate."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1]/"reviews/R063"), str(HERE.parents[1]/"reviews")]
import control22 as c


class Controller(unittest.TestCase):
    def test_pin(self):
        self.assertTrue(callable(c.independent()))
        for invalid in (b'{"yes":false,"yes":true}', b'{"ok":Infinity}', b'[NaN]'):
            with self.assertRaises(ValueError):
                c.strict(invalid)

    def test_faults(self):
        bundle = {k: k.encode() for k in c.BUNDLE}
        for bad in [*sorted(c.BUNDLE), "verified.part", None]:
            with self.subTest(bad=bad), TemporaryDirectory() as tmp:
                root = Path(tmp)
                c.store(root/"authority.json", b"artificial")
                original = c.store

                def store(p, raw):
                    if p.name == bad:
                        raise OSError("artificial write failure")
                    return original(p, raw)

                with patch.object(c, "store", store):
                    if bad is not None:
                        with self.assertRaises(OSError):
                            c.finish(root, bundle, c.sha(b"artificial"))
                        self.assertFalse((root/"verified.json").exists())
                    else:
                        pin = c.finish(root, bundle, c.sha(b"artificial"))
                        obj = json.loads(c.pinned(root/"verified.json", pin))
                        self.assertEqual(set(obj["files"]), c.BUNDLE)
                        for k, h in obj["files"].items():
                            self.assertEqual(c.pinned(root/k, h), bundle[k])
                        with self.assertRaises(ValueError):
                            c.finish(root, bundle, c.sha(b"artificial"))


if __name__ == "__main__":
    unittest.main()
