"""Build and pin every 2011 prediction before any target evaluation."""
import argparse
from pathlib import Path

from score_source import HERE, emit, freeze, primary_reader, sha, single_cpu


def lock(local, shared, write=False):
    with single_cpu() as pools, primary_reader(local, shared) as reader:
        records, source = freeze(reader)
        path = HERE/"source_lock.json"
        raw = emit(records).encode()
        if write:
            path.write_bytes(raw)
        elif path.read_bytes() != raw:
            raise ValueError("source mismatch")
        print("2011 only", pools, len(source), "/", len(records), sha(raw))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local", type=Path, default=Path("local"))
    p.add_argument("--shared", type=Path, default=Path("."))
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    lock(args.local, args.shared, args.write)
