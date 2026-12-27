"""Separate author-path check, one serial public development group. No archive writes."""
import argparse
import csv
import io
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
RECORD = ROOT/"06_实验与结果/records/E029"


class Capture:
    """A destination for holdout.job's single CSV, kept entirely in memory."""
    def __init__(self):
        self.stream = io.BytesIO()
        self.name = None

    def __truediv__(self, name):
        if self.name is not None or name != "b00.csv":
            raise ValueError(name)
        self.name = name
        return self

    def open(self, mode):
        if mode != "xb":
            raise ValueError(mode)
        return self

    def __enter__(self):
        return self.stream

    def __exit__(self, *args):
        return False


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--spice", type=Path, help="optional read-only path to SpiceyPy")
    args = p.parse_args()
    if args.spice:
        sys.path.append(str(args.spice.resolve(strict=True)))
    if Path.cwd() != ROOT:
        raise ValueError("wrong working tree")
    sys.path.insert(0, str(ROOT/"05_算法代码"))
    from pit_inverse.holdout import job
    sink = Capture()
    group, digest, _, _ = job(sink, 0)
    got = sink.stream.getvalue()
    header, *lines = (RECORD/"B.csv").read_bytes().splitlines(keepends=True)
    expected = header + b"".join(s for s in lines if s.startswith(b"0,"))
    count = len(list(csv.DictReader(io.StringIO(got.decode("utf8")))))
    print("group", group, "rows", count, "sha256", digest, "exact", expected == got)
    if count != 480 or got != expected or digest != sha256(got).hexdigest():
        raise ValueError("author replay")
