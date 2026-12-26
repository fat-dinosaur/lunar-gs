"""In-memory E020 parity on a fabricated location and moving pinhole fixture."""
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from eimmart_sim import simulate as s
from eimmart_sim.development import Fixture, peak_bytes
from eimmart_sim.handoff import inputs, METHODS, PIDS
from eimmart_sim.recipes import CFG, local, require
from next_sim.release14 import digest, pack, render_native


def run():
    # A made-up scene and laboratory trajectory. No table, kernel or random draw.
    case = dict(CFG["development"], site="lab", base_m=-215., bias_px=-2.375, seed=1432123)
    cfg = dict(CFG, development=case)
    stations = {"lab": dict(lon=59.2, lat=22.5)}

    class Lab(s.Surface):
        __init__ = local(s.legacy.Surface.__init__, candidates=lambda: stations, CFG=cfg)

    mock = NS(Surface=Lab, Albedo=s.Albedo, render=s.render, support=s.support, np=s.np, PIDS=PIDS)
    cams = Fixture(Lab(case))
    image, truth, checks = render_native(cams, case, mock)
    arrays = local(s.legacy.arrays, CFG=cfg, Surface=Lab, PIDS=PIDS, render=s.render, support=s.support)
    a, b, control = arrays(cams, case)
    require((image, truth, checks) == (pack(s.np, a), pack(s.np, b), control), "different outputs")
    jp = NS(PIDS=PIDS, METHODS=METHODS, N=129, SPACING=1.5, Strip=lambda data, top: (data, top))
    with s.np.load(io.BytesIO(image), allow_pickle=False) as fields:
        lon, lat, strips = inputs(fields, jp)
        require((lon, lat) == (59.2, 22.5) and len(strips) == 2, "image contract")
    require("eimmart_orbit.runtime" not in sys.modules and "spiceypy" not in sys.modules, "native access")
    peak = peak_bytes()
    require(peak <= 800_000_000, "memory")
    return dict(image_sha256=digest(image), truth_sha256=digest(truth), equal=True,
                peak_bytes=peak, min_truth_margin_px=checks["min_truth_margin_px"])


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
