"""Rebuild the proof certificates and replay the author's public arithmetic."""
import io
import json
from contextlib import redirect_stdout
from math import isclose
from pathlib import Path
import runpy
import sys

from bounds import SOURCE, REF, main as upper
from budget import main as radiance
from sharp import main as sharp
from extension import main as extension


def compare(actual, stored):
    if isinstance(stored,dict):
        assert actual.keys() == stored.keys()
        for key,item in stored.items():
            compare(actual[key], item)
    elif isinstance(stored,float):
        assert isclose(actual,stored,rel_tol=1.e-13,abs_tol=2.e-14)
    else:
        assert actual == stored


def replay():
    sys.path.insert(0,str(SOURCE))
    try:
        s = io.StringIO()
        with redirect_stdout(s):
            runpy.run_path(str(SOURCE/"worlds.py"),run_name="__main__")
        compare(json.loads(s.getvalue()),REF)
    finally:
        sys.path.pop(0)
    print("author examples, bounds, joint replayed")


def main():
    replay()
    radiance()
    upper()
    sharp()
    extension()
    print("R049 certificates verified")


if __name__ == "__main__":
    main()
