"""Artificial test trajectory and Sun only. No access to native kernels or actual pixels."""
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from eimmart_sim import simulate as sim
from eimmart_sim.recipes import CFG, fingerprint, local, require
from eimmart_sim.handoff import PIDS, METHODS, inputs
from eimmart_sim.windows import support_intervals
from next_sim import development as original

# E014's ideal moving trajectory, not actual EIMMARTA geometry. Reuse the optical equations.
class Fixture(original.Fixture):
    __init__ = local(original.Fixture.__init__, PIDS=PIDS)


def run():
    case = CFG["development"]
    surface = sim.Surface(case)
    cams = Fixture(surface)
    spans = support_intervals(cams, dict(lon=surface.lon, lat=surface.lat))
    require(len(spans) == 1 and spans[0][0] < -4300 and spans[0][1] > 3450, "synthetic support")
    image, truth, diag = sim.arrays(cams, case)
    stub = SimpleNamespace(PIDS=PIDS, METHODS=METHODS, N=129, SPACING=1.5,
                           Strip=lambda x, y: SimpleNamespace(data=x, top=y, left=0))
    lon, lat, strips = inputs(image, stub)
    require((lon, lat) == (surface.lon, surface.lat)
            and all(sim.np.shares_memory(s.data, image["if_image"][i])
                    and s.top == image["line0"][i] for i, s in enumerate(strips)), "contract")
    module = sim.wide_module()
    grid = module.Grid(lon, lat)
    views = tuple(module.Lines(grid, cams[pid], half=245) for pid in PIDS)
    checks = sim.inspect(surface, image, truth, views)
    return dict(scope="Synthetic development fixture only, no native EIMMARTA trajectory or Sun.",
                site=case["site"], pids=list(PIDS), support_m=spans,
                science_rays=4000000, closure_rays=300, grid_points=16641,
                hashes={field:fingerprint(d.tobytes()) for field, d in (
                    ("if_image", image["if_image"]), ("height_m", truth["height_m"]))},
                diagnostics=diag, checks=checks)


def peak_bytes():
    if sys.platform != "win32":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform == "darwin" else 1024)
    import ctypes
    from ctypes.wintypes import DWORD, HANDLE
    class Memory(ctypes.Structure):
        _fields_ = [("size", DWORD), ("faults", DWORD), ("peak", ctypes.c_size_t),
                    ("rest", ctypes.c_size_t*7)]
    mem = Memory()
    mem.size = ctypes.sizeof(mem)
    current = ctypes.windll.kernel32.GetCurrentProcess
    current.restype = HANDLE
    info = ctypes.windll.psapi.GetProcessMemoryInfo
    info.argtypes = [HANDLE, ctypes.POINTER(Memory), DWORD]
    require(info(current(), ctypes.byref(mem), mem.size), "peak measurement")
    return mem.peak


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--record", action="store_true")
    args = p.parse_args()
    report = run()
    text = (json.dumps(report, indent=2, allow_nan=False)+"\n").encode()
    path = HERE/"fixture.json"
    if args.record:
        require(report == run(), "nondeterministic synthetic replay")
    peak = peak_bytes()
    require(peak <= 800_000_000, "development fixture memory")
    if args.record:
        with path.open("xb") as f:
            f.write(text)
    else:
        require(path.read_bytes() == text, "development fixture differs")
    print("OK", fingerprint(text), "peak bytes", peak)
