"""CPU-only development checks. All writes stay within a disposable child of this directory."""
from collections import Counter
from hashlib import sha256
import hmac
from itertools import product
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import generate_batch, open_inputs, verify_batch, verify_inputs, reveal
from . import custody as c
from .public import ids, manifest

HERE = Path(__file__).resolve().parent
DEV = bytes(range(32))
PINS = ("c0d986e8d992f069384f5e4e2abc21d0a96576d8da44adc57f8de45b83cd2f84",
        "11d0f463a2137352c4c032ace8067c032149f6abe063adf3578d14d0b64c7158")


class Development(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory(dir=HERE)
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.p,cls.q = cls.root/"truth",cls.root/"inputs"
        pins = generate_batch(DEV,cls.p,cls.q,dev=True,group_count=4)
        if pins!=PINS:
            raise AssertionError("development pins changed")

    def test_layout_replay_and_links(self):
        names = [f"{j:05d}" for j in range(1,1729)]
        self.assertIsNone(verify_batch(self.p,self.q,*PINS,dev=True,group_count=4))
        self.assertEqual(verify_inputs(self.q,PINS[1],dev=True,group_count=4),names)
        events = open_inputs(self.q,PINS[1],group_count=4)
        records = reveal(self.p,PINS[0],dev=True,group_count=4)
        self.assertEqual(list(events),names)
        self.assertEqual(list(records),names)
        self.assertEqual({p.name for p in self.q.iterdir()},{"manifest.json","index.bin","requests.bin"})
        self.assertEqual(set(json.loads((self.q/"manifest.json").read_bytes())),
                         {"version","dev","index.bin","requests.bin"})
        self.assertEqual((self.p/"seed.bin").read_bytes(),DEV)
        tags = json.loads((self.p/"mapping.json").read_bytes())
        worlds = [json.loads(x) for x in (self.p/"worlds.jsonl").read_bytes().splitlines()]
        self.assertEqual(len(worlds),864)
        def rank(k):
            msg = b"E021/psf_affine_worlds/v1/order/dev/4/"+struct.pack(">BBB",*k)
            return hmac.new(DEV,msg,sha256).digest()
        order = sorted(product(range(4),range(216),(4,8)),key=rank)
        index = (self.q/"index.bin").read_bytes()
        payload = (self.q/"requests.bin").read_bytes()
        offset = 0
        counts = Counter()
        by = {}
        for j,(key,(group,case,m)) in enumerate(zip(names,order,strict=True),1):
            r = records[key]
            tag = dict(group=group,case=case,m=m)
            self.assertEqual(tags[key],tag)
            self.assertEqual({k:r[k] for k in tag},tag)
            stored = worlds[group*216+case]
            self.assertEqual(stored,{k:v.tolist() if isinstance(v,np.ndarray) else v
                                     for k,v in r.items() if k!="m"})
            self.assertEqual(divmod(case,3),(r["base_case"],r["arm"]))
            self.assertEqual((r["g"]*1024,r["b"]*1024),(r["g1024"],r["b1024"]))
            self.assertEqual(by.setdefault((group,r["arm"]),(r["g"],r["b"])),(r["g"],r["b"]))
            y,z,eps = events[key]
            counts[len(y),eps,r["arm"]] += 1
            n = 2*m+1
            self.assertEqual(struct.unpack_from("<HB",index,3*(j-1)),(j,n))
            self.assertEqual(struct.unpack_from(f"<{2*n+1}d",payload,offset),(*y,*z,eps))
            offset += (2*n+1)*8
            self.assertEqual(eps,r["eps"])
            for name,obs in (("y",y),("z",z)):
                self.assertEqual(r[name].shape,(17,))
                self.assertEqual(obs.tobytes(),r[name][8-m:9+m].tobytes())
            y[:],z[:] = -42,-42
            self.assertFalse(np.any(events[key][0]==-42) or np.any(events[key][1]==-42))
        self.assertEqual(offset,len(payload))
        self.assertEqual(counts,Counter({k:144 for k in product((9,17),(2**-28,2**-10),range(3))}))
        self.assertEqual(len(by),12)
        for group in range(4):
            entropy = hmac.new(DEV,b"E021/psf_affine_worlds/v1/params/"+bytes([group]),sha256).digest()
            sign = 2*(entropy[0]%2)-1
            u = int.from_bytes(entropy[1:3],"big")%1024
            v = int.from_bytes(entropy[3:5],"big")%512
            self.assertEqual(by[group,0],(1.,0.))
            self.assertEqual(by[group,1],(1+sign/4,sign/8))
            self.assertEqual(by[group,2],((768+(u+1)//2)/1024,(-128+(v+1)//2)/1024))

    def test_enumerate_parameter_marginals(self):
        # Inject deterministic code words only. No additional seed or group.
        signs,gains,biases = Counter(),Counter(),Counter()
        with patch.object(c.hmac,"digest") as words:
            for i in range(1024):
                words.return_value = struct.pack(">BHH",i%2,i,i%512)+bytes(27)
                control,corner,random = c._parameters(DEV,0)
                self.assertEqual(control,(1024,0))
                signs[corner] += 1
                gains[random[0]] += 1
                biases[random[1]] += 1
        self.assertEqual(signs,Counter({(768,-128):512,(1280,128):512}))
        self.assertEqual(gains,Counter({j:1 if j in (768,1280) else 2 for j in range(768,1281)}))
        self.assertEqual(biases,Counter({j:2 if j in (-128,128) else 4 for j in range(-128,129)}))

    def test_formal_sizes_only_and_denial(self):
        for count in (16,32,64):
            self.assertEqual(len(ids(count,False)),432*count)
            with self.assertRaises(PermissionError):
                generate_batch(DEV,self.p,self.q,dev=False,group_count=count)
        for count in (0,True,5,15,17,63,65,4.):
            with self.assertRaises(ValueError):
                ids(count,False)
        for count in (0,False,5,16):
            with self.assertRaises(ValueError):
                ids(count,True)
        for count in (1,2,3,4):
            self.assertEqual(ids(count,True)[-1],f"{432*count:05d}")
        with self.assertRaises(FileExistsError):
            generate_batch(DEV,self.p,self.q,dev=True,group_count=4)
        with self.assertRaises(ValueError):
            generate_batch(DEV,self.root/"nested",self.root/"nested"/"inputs",dev=True,group_count=1)

    def test_negative_corner_unclipped_and_forgery(self):
        q = self.root/"artificial"
        q.mkdir()
        for p in self.q.iterdir():
            (q/p.name).write_bytes(p.read_bytes())
        index = (q/"index.bin").read_bytes()
        data = bytearray((q/"requests.bin").read_bytes())
        n = index[2]
        raw = lambda v: c._prequantized(dict(edges64=[],values262144=[v],modes=[]),0)
        low = c._affine(raw(2**14),768,-128)[0][0]
        high = c._affine(raw(15*2**14),1280,128)[0][0]
        self.assertEqual((low,high),(-5/64,83/64))
        def save():
            (q/"requests.bin").write_bytes(data)
            body = manifest(True,index,data)
            (q/"manifest.json").write_bytes(body)
            return sha256(body).hexdigest()
        struct.pack_into("<dd",data,8*n,low,high)
        pin = save()
        y,z,eps = open_inputs(q,pin,group_count=4)["00001"]
        self.assertEqual(tuple(z[:2]),(low,high))
        with self.assertRaises(ValueError):
            verify_inputs(q,PINS[1],group_count=4)
        with self.assertRaises(ValueError):
            verify_batch(self.p,q,PINS[0],pin,dev=True,group_count=4)
        for bad in (np.nan,2.0,-1/8-2*eps,11/8+2*eps,2**-49):
            struct.pack_into("<d",data,8*n,bad)
            with self.assertRaises(ValueError):
                open_inputs(q,save(),group_count=4)

    def test_hidden_corruption(self):
        q = self.root/"altered"
        q.mkdir()
        for p in self.p.iterdir():
            (q/p.name).write_bytes(p.read_bytes())
        blob = (q/"worlds.jsonl").read_bytes()
        (q/"worlds.jsonl").write_bytes(blob.replace(b'"arm":0',b'"arm":1',1))
        with self.assertRaises(ValueError):
            reveal(q,PINS[0],dev=True,group_count=4)

    def test_rounding_half_towards_positive(self):
        h = c._DEN//(2*c._Q)
        z,d = c._affine([(h,-h),(-3*h,3*h)],1024,0)
        self.assertEqual(tuple(z),(2**-48,-2**-48))
        self.assertEqual(tuple(d),(0.,2*2**-48))


if __name__ == "__main__":
    unittest.main(verbosity=2)
