"""Load only the fixed numerical kernels, with no orbit or I/O adapters."""
import ast
from dataclasses import dataclass
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, minimum_filter


BASE = Path(__file__).resolve().parent
FROZEN = (
    ("strips.py", "6e28767e5de8648a52b27c9b7013de2ba5d06e73", {"Strip"}),
    ("sweep.py", "7cb128d0e6da8060e5267f8f179c3092cb6244b1",
     {"Peak", "correlation", "cube", "peaks", "quad"}),
    ("directions.py", "504aa04b02d075d9fb4143acd52c2a5f2e99c85b", {"evidence", "reduce"}),
)


def load():
    ns = dict(np=np, dataclass=dataclass, gaussian_filter=gaussian_filter,
              map_coordinates=map_coordinates, minimum_filter=minimum_filter,
              __name__=__name__)
    public = set()
    for filename, blob, names in FROZEN:
        source = subprocess.check_output(["git", "cat-file", "blob", blob], cwd=BASE)
        tree = ast.parse(source, filename=filename)
        tree.body = [node for node in tree.body
                     if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
        if {node.name for node in tree.body} != names:
            raise RuntimeError("unexpected reference source")
        exec(compile(tree, filename, "exec"), ns)
        public.update(names)
    return SimpleNamespace(**{name: ns[name] for name in public})


core = load()
