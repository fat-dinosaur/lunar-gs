"""Post hoc development-only replay of E021 B's inflated baseline, separate from review.py."""
from hashlib import sha256
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

import b_check as verifier
from b_check import need
from generate_dev import B as predictor
from review import encode


def replay(item):
    """Compare the stand-alone prediction with the main record's claimed prefix."""
    args = item["y"], item["z"], item["eps"]
    main = item["cert"]
    need(main["mode"] == "affine", "wrong predictor")
    direct = predictor.certify(*args, mode="inflated")
    got = verifier.verify(*args, direct, expected_mode="inflated")
    need(got["status"] != "conflict", "inconsistent development model")
    prefix = [c for c in main["cuts"] if c["kind"] == "inflated"]
    need(prefix == main["cuts"][:len(prefix)], "unattached prefix")
    need(encode(prefix) == encode(direct["cuts"]), "inflated history mismatch")
    need(encode(main["inflated"]) == encode(direct["interval"]), "inflated hull mismatch")
    return direct


def run(lines):
    pin = verifier.decode(Path(__file__).with_name("evidence.json").read_bytes())["development_sha256"]
    batch, baseline = sha256(), sha256()
    total = narrow = columns = segments = 0
    for raw in lines:
        item = verifier.decode(raw)
        batch.update(encode(item))
        need(total < 1728 and item["id"] == [total//432, total//2 % 216, 4+4*(total % 2)], "order")
        try:
            direct = replay(item)
        except Exception as error:
            raise ValueError(("failed", item["id"], str(error))) from error
        baseline.update(encode([item["id"], direct]))
        total += 1
        narrow += int(direct["status"] == "bounded")
        columns += len(direct["cuts"])
        segments += sum(len(c["ticks"])-1 for c in direct["cuts"])
    need(total == 1728 and batch.hexdigest() == pin, "different development batch")
    return dict(requests=total, narrow=narrow, columns=columns, segments=segments,
                independent_call_sha256=baseline.hexdigest())


if __name__ == "__main__":
    print(encode(run(sys.stdin.buffer)).decode("ascii").rstrip())
