"""Run the frozen prediction replay with an explicit denial of EXR member access."""
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import runpy
import sys


def check():
    calls = Counter()
    original = ZipFile.open

    def monitored(z, name, mode="r", pwd=None, *, force_zip64=False):
        label = name if isinstance(name, str) else name.filename
        if mode == "r":
            if label.lower().endswith(".exr"):
                raise RuntimeError("EXR member accessed during prediction")
            calls[Path(label).suffix] += 1
        return original(z, name, mode, pwd, force_zip64=force_zip64)

    script = Path(__file__).with_name("predict.py").resolve()
    args = sys.argv
    try:
        ZipFile.open = monitored
        sys.argv = [str(script), "--verify"]
        runpy.run_path(str(script), run_name="__main__")
    finally:
        ZipFile.open = original
        sys.argv = args
    print(dict(calls))


if __name__ == "__main__":
    check()
