"""冻结两臂同源预测。保管人另存此处返回的总摘要，之后须独立验包。"""
from argparse import ArgumentParser
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aperture_blind import seals as s


def seal(split, package, old_commitment=None, new_commitment=None):
    root = s.regular(package)
    s.inventory(root, s.ARMS)
    s.require((old_commitment is None) == (new_commitment is None), "need both arm pins or neither")
    if old_commitment is not None:
        paths = [s.regular(p) for p in (old_commitment, new_commitment)]
        s.separate(root, *paths)
        pins = dict(zip(s.ARMS, map(s.digest_file, paths), strict=True))
    else:
        # Initial packaging only. This never substitutes for an outer commitment in verify().
        pins = {a: s.sha(s.read_bytes(s.regular(root/a/"prediction.json"), 8_000_000))
                for a in s.ARMS}
    code = s.sources()
    s.replay(root, split, code, pins)
    return s.write_new(root/"prediction.json", s.encode(s.header(split, code, pins)))


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("split", choices=s.GROUPS)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--old-commitment", type=Path)
    ap.add_argument("--new-commitment", type=Path)
    print(seal(**vars(ap.parse_args())))
