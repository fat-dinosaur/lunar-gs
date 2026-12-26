"""Standalone E008-calibrated fixture. Artificial trajectory and Sun, no kernel or local cache."""
import argparse
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from next_sim.simulate import Surface, PIDS, FRAME, CFG, np, arrays
from next_sim.recipes import require, fingerprint
from next_sim.checks import inspect, wide_module
from next_sim.handoff import inputs, METHODS
from next_sim.windows import support_intervals
from lunokhod_orbit import runtime as e008


class Right:
    """E008 unbinned right optical constants and pose/project/ray API, constant velocity."""
    pitch, bore, k, f = -.007, 2496., 1.83e-5, 701.57
    span, ns, nl = (24,5024), 5064, 52224

    def __init__(self, pid, pivot, look, line):
        self.pid = pid
        east, south, up = e008.esu(pivot).T
        a = math.radians(look)
        sight = math.sin(a)*east - math.cos(a)*up
        self.rot = np.column_stack([south, np.cross(sight, south), sight])
        require(abs(np.linalg.det(self.rot)-1) < 1e-12, "handedness")
        self.origin = pivot-135000*sight
        self.line = line
        self.speed = 1.39

    def et(self, line):
        return float(line)*.0009008

    def pose(self, line):
        return self.origin+(line-self.line)*self.speed*self.rot[:,0], self.rot

    def project(self, point):
        along, across, depth = self.rot.T @ (point-self.origin)
        require(depth > 0, "behind synthetic camera")
        yu = self.f*across/depth
        yd = 2*yu/(1+math.sqrt(1-4*self.k*yu*yu))
        return float(yd/self.pitch+self.bore-1), float(self.line+along/self.speed)

    def ray(self, sample, line):
        center, rot = self.pose(line)
        yd = self.pitch*(sample+1-self.bore)
        yc = yd/(1+self.k*yd*yd)
        direction = rot @ np.array([0.,yc,self.f])/math.hypot(yc,self.f)
        return SimpleNamespace(center=center, direction=direction)


class Fixture(dict):
    def __init__(self, surface):
        p = e008.world(surface.lon, surface.lat)
        east, south, up = e008.esu(p).T
        self.sun = (p+1.496e11*(.8*east+.6*up))/1000
        self.model = SimpleNamespace(sp=self)
        super().__init__({PIDS[0]:Right(PIDS[0], p, 4.5, 25468.375),
                          PIDS[1]:Right(PIDS[1], p, -20.96, 26327.25)})

    def spkpos(self, target, t, frame, correction, observer):
        require((target,frame,correction,observer) == ("SUN",FRAME,"NONE","MOON"), "solar call")
        return self.sun, 0.


def run():
    case = CFG["development"]
    surface = Surface(case)
    cams = Fixture(surface)
    support = support_intervals(cams, dict(lon=surface.lon,lat=surface.lat))
    require(len(support) == 1 and support[0][0] < -4300 and support[0][1] > 3450, "fixture support")
    image, truth, diag = arrays(cams, case)
    stub = SimpleNamespace(PIDS=PIDS, METHODS=METHODS, N=129, SPACING=1.5,
                           Strip=lambda x, y: SimpleNamespace(data=x, top=y, left=0))
    lon, lat, strips = inputs(image, stub)
    require((lon,lat) == (surface.lon,surface.lat) and
            all(np.shares_memory(s.data,image["if_image"][i]) and
                s.top == image["line0"][i] for i,s in enumerate(strips)), "contract")
    # Test E008's real public build interface with a synthetic camera object per right detector.
    old_keys = dict(zip(e008.PIDS, cams.values(), strict=True))
    views = e008.build(wide_module(), old_keys, surface.lon, surface.lat)
    checks = inspect(surface, image, truth, views)
    hashes = {name:fingerprint(d.tobytes()) for name,d in
              (("if_image", image["if_image"]), ("height_m", truth["height_m"]))}
    return dict(scope="E008 right intrinsics, idealized trajectory and Sun. No Jackson kernels.",
                development=case["site"], support_m=support, science_rays=4000000, closure_rays=300,
                grid_points=16641, hashes=hashes, diagnostics=diag, checks=checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--record", action="store_true", help="write only the small fixture report once")
    args = p.parse_args()
    report = run()
    text = (json.dumps(report, indent=2, allow_nan=False)+"\n").encode()
    path = HERE/"fixture.json"
    if args.record:
        require(report == run(), "fixture or diagnostic drift")
        with path.open("xb") as f:
            f.write(text)
    else:
        require(path.read_bytes() == text, "development replay differs")
    print(text.decode())
