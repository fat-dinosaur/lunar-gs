"""Synthetic rehearsal of the E007 sensor and all score inputs. No CDR pixels."""
from model import orbit
from sensor import WIDTH, SCALE
from storage import ROOT, encoded, save
from predict_track import calculate
from strips import artificial

import numpy as np


class FakeRaster:
    """Virtual file. Access is allowed only to the exact artificial window."""
    def __init__(self, strip):
        self.strip = strip

    def __getitem__(self, part):
        top = self.strip.top
        if part != slice(top, top+400):
            raise ValueError("unregistered strip")
        img = self.strip.data
        return np.where(np.isfinite(img),
                        np.clip(np.rint(img/SCALE), -32752, 32767), -32768).astype("<i2")


def rehearse():
    out = []
    with orbit.pair() as cams:
        for i in ("1","2","3","blank"):
            src = i if i.isdigit() else "1"
            lon, lat, strips = artificial(ROOT/"local/lalt_sim/dev"/src/"image.npz")
            if i == "blank":
                for st in strips:
                    st.data[:] = np.nan
            a = [FakeRaster(st) for st in strips]
            r, arrays = calculate(cams, a, {"lon_E":lon, "lat_N":lat})
            encoded(r)
            if i != "blank":
                if not arrays or not r["estimands"]["common"]["gs"]["guard40"]:
                    raise ValueError("failed sensor rehearsal")
            elif r["status"] != "no_overlap" or arrays:
                raise ValueError("missing data acceptance")
            q = dict(case=i,status=r["status"],chosen=r.get("chosen"),
                     after_interpolation=r["interpolated"], texture=r["h0_proxy"]["category"],
                     common=r.get("counts",{}).get("common"), sparse=r["sparse"]["comparison"])
            out.append(q)
            print(q, flush=True)
    save(ROOT/"local/external/E007/rehearsal.json", encoded(out))


if __name__ == "__main__":
    rehearse()
