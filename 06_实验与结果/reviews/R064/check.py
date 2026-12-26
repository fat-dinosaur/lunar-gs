"""Read-only R064 reproducibility check. No run directories are used."""
from pathlib import Path
import json
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit
from audit import require
import witness
import published


def compare(key, obj):
    saved = (HERE/(key+".json")).read_text(encoding="utf8")
    require(saved == json.dumps(obj, sort_keys=True, indent=2)+"\n", "record mismatch: "+key)
    print(key, "OK", flush=True)


def main():
    start = perf_counter()
    bank, templates = audit.shapes()
    compare("development", dict(templates=templates, development=audit.development(bank)))
    compare("witness", witness.report())
    review = published.report()
    compare("published", review)
    for r in review["gap"]:
        require(r["overlap_exhausted"] == bool(r["actual"]), "post-hoc registered bound")
    print("seconds", round(perf_counter()-start, 2))
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes as wt

        class Counter(ctypes.Structure):
            _fields_ = [("size", wt.DWORD), ("faults", wt.DWORD), ("peak", ctypes.c_size_t),
                        ("other", ctypes.c_size_t*7)]

        api = ctypes.WinDLL("kernel32")
        api.GetCurrentProcess.restype = wt.HANDLE
        m = Counter()
        m.size = ctypes.sizeof(m)
        read = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        read.argtypes = (wt.HANDLE, ctypes.POINTER(Counter), wt.DWORD)
        require(read(api.GetCurrentProcess(), ctypes.byref(m), m.size), "working set query")
        print("peak working set bytes", m.peak)
        require(m.peak < 800_000_000, "memory limit")


if __name__ == "__main__":
    main()
