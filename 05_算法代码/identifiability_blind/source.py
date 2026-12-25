"""Load three fixed public source files for authorized development or post-seal replay."""
from contextlib import contextmanager
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


@contextmanager
def source():
    pins = json.loads((HERE/"sources.json").read_bytes())
    paths = pins["anonymous_sources"]
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        for name, expected in paths.items():
            original = ROOT/name
            if original.is_file():
                raw = original.read_bytes()
            else:
                ref = pins["source_commit"]+":"+name
                raw = subprocess.check_output(["git", "show", ref], cwd=ROOT)
            if hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != expected:
                raise ValueError("changed holdout dependency "+name)
            target = Path(folder)/name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw)
        file = Path(folder)/"04_月球数据/physical_holdout/holdout.py"
        spec = spec_from_file_location("_e010_after_commit", file)
        mod = module_from_spec(spec)
        spec.loader.exec_module(mod)
        yield mod
