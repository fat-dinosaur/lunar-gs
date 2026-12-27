"""E035 固定标签与文本格式。只用标准库。"""
from __future__ import annotations

import csv
import io
import math
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parent
N, BLOCK = 2**18, 2048
TOL = 2e-9
HALF = math.sqrt(math.log(4096 / .001) / (2*N))
Z95 = NormalDist().inv_cdf(.95)
CASES = (
    "parallel", "perpendicular", "opposite", "same_projection",
    "invisible", "visible", "pearson", "train_plus", "train_minus",
    "hidden_plus", "oblique_mean", "shared16", "orth16", "orth64",
    "duplicate", "antipodal",
)
CUTS = ("neg", "zero", "naive", "compressed", "all", "bonf")
K_GRID = (4, 16, 64, 256, 1024, 16384, 262144, 4194304)
FAMILIES = ("vanish", "constant", "diverge", "same", "aligned")
HEADERS = {
    "finite.csv": "case cut c p_comp p_all p_comp_alt p_all_alt",
    "limits.csv": "k log_m family cut lambda width p p_alt p_limit mills_lo mills_hi",
    "hits.csv": ("case cut n comp all fixed visible frozen attack noise observed pearson "
                 "a_first a_hit_first p_first p_hit_first changed gain loss"),
    "ranks.csv": "k count",
}


def encode(name, rows):
    f = io.StringIO(newline="")
    out = csv.writer(f, lineterminator="\n")
    fields = HEADERS[name].split()
    out.writerow(fields)
    for row in rows:
        if len(row) != len(fields):
            raise ValueError((name, row))
        out.writerow(format(x, ".16g") if isinstance(x, float) else x for x in row)
    return f.getvalue().encode("ascii")
