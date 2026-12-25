"""R025. Requires separate authorization for inspection and for acceptance."""
import argparse
from collections import Counter
import os
from pathlib import Path

from identity import (HERE, IDS, NAMES, PUBLIC, RUN, check, decode, encode, exact, expected_binding,
                      manifest, pin, roster, run_git, sensor, sha, specification, unpack)
from discs import observable
from logic import audit_maps, decide

PARTS = ("maps.npz", "pressure.npz", "receipt.json")
FIELDS = ("study", "n", "prediction_sha256", "freeze_sha256", "revision", "job_sha256",
          "status_counts", "phase_counts")
LIMITS = [
    "Only receipt-chain identity, public geometry, saved charts and declared decisions.",
    "No raw or projected images, gate outputs, ranging data, kernels or private job assets read.",
    "Cannot reconstruct photometry, image-based rejection, sparse ties, motion, visibility or optimization.",
    "Common and fixed domains are conditional on the delivered valid/usable/coverage fields.",
    "Freeze, gate and private asset digests are declarations within the external prediction commitment.",
]


def plain(path):
    check(path.is_absolute() and ".." not in path.parts, "absolute path required")
    for p in (path, *path.parents):
        check(not p.is_symlink() and not p.is_junction(), "linked path")
    return path


def read_only(path, limit):
    p = plain(path)
    check(p.is_file() and p.stat().st_nlink == 1 and p.stat().st_size < limit, "unsafe input")
    with p.open("rb") as f:
        result = f.read(limit)
    check(len(result) < limit, "oversized file")
    return result


class Sources:
    """Explicit-only disk reads. Never enters the staged input tree."""
    def __init__(self, stage, published, revision):
        self.revision = pin(revision, 40)
        check(published.is_absolute() and stage.is_absolute() and len(published.parents) >= 3,
              "two absolute paths")
        root = published.parents[2]
        check(published == root/PUBLIC and stage == root/RUN, "unapproved path")
        self.root = plain(root)
        self.out = plain(stage/"out")
        self.published = plain(published)
        check(Path(self.git("rev-parse", "--show-toplevel").decode().strip()) == root, "repository root")
        check(self.git("cat-file", "-t", revision).strip() == b"commit", "revision is not a commit")
        target = PUBLIC+"/prediction.json"
        diff = self.git("diff-tree", "--root", "-m", "-r", "--name-only", "--no-commit-id",
                        "-z", revision, "--", target)
        check(target.encode() in diff.split(b"\0"), "revision did not publish prediction")
        listed = self.git("ls-tree", "-z", revision+":"+PUBLIC).split(b"\0")[:-1]
        check(len(listed) == len(NAMES) and all(line.startswith(b"100644 blob ") for line in listed) and
              {line.split(b"\t", 1)[1].decode() for line in listed} == NAMES, "committed file inventory")
        check({p.name for p in published.iterdir()} == NAMES, "public folder inventory")
        check({p.name for p in self.out.iterdir()} in (set(IDS), set(IDS) | {"sealed"}), "local stations")

    def git(self, *args):
        return run_git(self.root, *args)

    def index(self):
        return roster(self.root, self.revision)

    def public(self, name):
        check(name in NAMES, "unlisted receipt")
        raw = read_only(self.published/name, 2_000_000)
        check(raw == self.git("cat-file", "blob", self.revision+":"+PUBLIC+"/"+name), "publication differs")
        return raw

    def local(self, key, name):
        check(key in IDS and name in PARTS, "not an approved local product")
        directory = plain(self.out/key)
        if name == "receipt.json":
            check({f.name for f in directory.iterdir()} == set(PARTS), "unexpected local contents")
        return read_only(directory/name, 2_000_000 if name == "receipt.json" else 12_000_000)


def station_check(src, station, rec, job, seen):
    pos = station["position"]
    key = pos["key"]
    raw = src.public(key+".json")
    check(sha(raw) == rec["receipt_sha256"] and raw == src.local(key, "receipt.json"), "receipt differs")
    r = decode(raw)
    check(set(r) == {"binding", "signature", "sensor", "result", "projected_images_sha256",
                     "files", "center", "spots", "same_edges"}, "receipt keys")
    b = expected_binding(pos, job)
    exact(r["binding"], b, "evaluation role, spot identity, grid, camera or method order")
    check(sha(encode(b)) == r["signature"], "binding digest")
    sensor(r["sensor"], station, seen)
    result = r["result"]
    check(result["status"] == rec["status"], "ledger status")
    phase = decide(result, station)
    ok = phase == "mapped"
    if ok:
        pin(r["projected_images_sha256"])
        check(min(r["sensor"]["finite"]) > 0, "empty input mapped")
    else:
        check(r["projected_images_sha256"] is None, "image retained after refusal")
    shapes = specification(ok, pos["point_keys"])
    check(set(r["files"]) == set(shapes), "artifact inventory")
    files = {f: unpack(src.local(key, f), r["files"][f], layout) for f, layout in shapes.items()}
    maps = files["maps.npz"]
    details = audit_maps(maps, result) if ok else {}
    stats = observable(station, maps, r, files["pressure.npz"])
    return dict(key=key, site=pos["site"], orbit=pos["orbit"], phase=phase, status=result["status"],
                frames=pos["frames"], spots=len(pos["point_keys"]), edges=pos["same_edges"],
                receipt_sha256=sha(raw), files={f: v["sha256"] for f, v in r["files"].items()},
                sensor=r["sensor"], projected_images_sha256=r["projected_images_sha256"],
                array_count=sum(map(len, files.values())), sparse=result["sparse"]["status"],
                comparison=result["sparse"]["comparison"], chosen=result["chosen"],
                competitor_gap=result.get("competitor_gap"), **details, **stats)


def examine(src, expected, revision):
    check(pin(revision, 40) == src.revision, "revision mismatch")
    stations, hashes = src.index()
    obj = manifest(src.public("prediction.json"), expected, stations)
    reviews, seen = [], {}
    for s, rec in zip(stations, obj["records"], strict=True):
        try:
            reviews.append(station_check(src, s, rec, obj["job_sha256"], seen))
        except Exception as exc:
            raise ValueError(f"station {rec['key']} {rec['site']} failed: {exc}") from exc
    def total(field):
        return sum(row[field] for row in reviews)
    check([total(k) for k in ("frames", "spots", "edges", "total_nodes")] ==
          [612, 1266, 696, 1266*289], "dropped observations")
    coverage = {g: {k: sum(r["support"][g][k] for r in reviews) for k in ("beams", "edges", "weight")}
                for g in reviews[0]["support"]}
    return dict(study="E008", n=len(reviews), revision=revision, prediction_sha256=expected,
                job_sha256=obj["job_sha256"], freeze_sha256=obj["job"]["freeze_sha256"],
                geometry_sha256=hashes, gate=obj["job"]["gate"], environment=obj["job"]["environment"],
                verifier_sha256={k: sha((HERE/k).read_bytes()) for k in
                                 ("identity.py", "logic.py", "discs.py", "witness.py", "pins.json")},
                limits=LIMITS, reviews=reviews, support=coverage,
                failures={r["key"]: r["status"] for r in reviews if r["phase"] != "mapped"},
                mapped_missing_common={r["key"]: r["spots"]-r["support"]["common"]["beams"]
                                       for r in reviews if r["phase"] == "mapped" and
                                       r["support"]["common"]["beams"] != r["spots"]},
                status_counts=dict(Counter(r["status"] for r in reviews)),
                phase_counts=dict(Counter(r["phase"] for r in reviews)),
                sparse_comparison=dict(Counter(r["comparison"] for r in reviews)),
                max_pressure_error_m=max(r["max_pressure_error_m"] for r in reviews),
                totals={k: total(k) for k in ("frames", "spots", "edges", "valid_nodes",
                                              "total_nodes", "array_count")})


def save_once(name, blob):
    check(name in ("review.json", "witness.json"), "output name")
    target = plain(HERE/name)
    if target.exists():
        check(read_only(target, 8_000_000) == blob, "refuse to overwrite prior review")
        return
    with target.open("xb") as out:
        out.write(blob)
        out.flush()
        os.fsync(out.fileno())


def reviewed(previous, fresh, commitment):
    check(pin(commitment) == sha(previous) and previous == fresh, "review mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", required=True, type=Path)
    parser.add_argument("--published", required=True, type=Path)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--revision", required=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--save-review", action="store_true")
    action.add_argument("--sign-reviewed", metavar="SHA256")
    args = parser.parse_args()
    pin(args.expected)
    pin(args.revision, 40)
    if args.sign_reviewed is not None:
        pin(args.sign_reviewed)
        old = read_only(HERE/"review.json", 8_000_000)
        check(sha(old) == args.sign_reviewed, "review must exist and match before rechecking")
    src = Sources(args.stage, args.published, args.revision)
    review = examine(src, args.expected, args.revision)
    data = encode(review)
    print(encode({k: v for k, v in review.items() if k != "reviews"}).decode())
    print("review_sha256", sha(data))
    if args.save_review:
        save_once("review.json", data)
    elif args.sign_reviewed is not None:
        reviewed(old, data, args.sign_reviewed)
        reviewed(read_only(HERE/"review.json", 8_000_000), data, args.sign_reviewed)
        record = {k: review[k] for k in FIELDS}
        record.update(approved=True, review_sha256=sha(data))
        save_once("witness.json", encode(record))


if __name__ == "__main__":
    main()
