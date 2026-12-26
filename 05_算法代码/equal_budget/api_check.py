"""Supplemental deterministic API exercise; no truth or scene generator imported."""
import bootstrap
from equal_budget import predict, compare
import numpy as np
import sys


def check_interfaces():
    a=np.zeros((65,65))
    yy,xx=np.indices(a.shape)
    y=3*np.sin(.13*xx+.27*yy)+2*np.cos(.83*xx-.61*yy)
    for mode in ("calibrated","segment"):
        vals=compare(a,noise=mode)
        for (m,v),(out,note) in vals.items():
            if v=="full":
                print(mode,m,note["moved"],note["lb"],len(note["waves"]),np.max(abs(out["update"]-out["plane"])))
            assert not note["waves"] and np.array_equal(out["update"],out["plane"])
            assert note["moved"] == (m in {"det","bellec","aligned","tilted"})
            assert (min(note["lb"])>0 if note["moved"] else note["lb"]==[0.,0.])
    for mode in ("calibrated","segment","stress","nominal"):
        vals=compare(y,noise=mode)
        for method,variant in (("tilted","full"), ("bellec","no_phase")):
            out,note=predict(y,noise=mode,method=method,variant=variant)
            o,n=vals[method,variant]
            assert np.array_equal(out["update"],o["update"]) and n==note
            print(mode,method,variant,note["moved"],len(note["waves"]))
    assert "relief_fission.private" not in sys.modules
    for method,variant,mode in (("det","bad","nominal"),("bad","full","stress"),("det","full","bad")):
        try:
            predict(y,method=method,variant=variant,noise=mode)
            raise AssertionError("accepted bad key")
        except ValueError:
            pass
    print("OK")


if __name__=="__main__":
    if not __debug__:
        raise ValueError("enable assertions")
    check_interfaces()
