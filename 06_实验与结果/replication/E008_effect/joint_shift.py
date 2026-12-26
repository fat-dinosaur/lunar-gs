"""Run frozen SP01 with the 219 committed NPZs and the published relative references."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT/"05_算法代码/laser_pairs"), str(ROOT/"01_基础知识/shared_pointing")]
from receipt import (BASE, WITNESS, PRED, LOCK, RELEASE, open_predictions, review,
                     read, c, sha, encode, require, file_digest, write_new)
from population import check_reference
from score_public import attest

PIN = "6e162137b907053e91e4dad8d4b1df56ec9ef40c3c13faeb97c1b3c5cd1b16f7"
REVISION = "599dc1194a350ab30783f62604551a3e362f438e"
FROZEN = "0f00ea41684a2f8615e1bd8f220e48bccd7a9cedc13026d86e70e2f7ae85b3f3"
EXPECTED = "94ff50fb73bd132f415a212c6f3f6dcae22cb6cabff459782f7182e6dead6b1e"


def sealed_reference(release):
    """Require the public first comparison before enabling secondary analyses."""
    receipt = RELEASE/"release.json"
    require(file_digest(LOCK) == FROZEN and file_digest(receipt) == c.pin(release),
            "wrong E008 release or freeze")
    index = read(receipt)
    require(index["study"] == "E008" and index["prediction_sha256"] == PIN and
            index["freeze_sha256"] == FROZEN and index["n"] == 2579, "public ledger")
    for key, path in (("witness", WITNESS), ("summary", RELEASE/"first_summary.json"),
                      ("claim", RELEASE/"claim.json"), ("derivative", RELEASE/"relative.json")):
        require(file_digest(path) == index[key+"_sha256"], key+" hash")
    job, rows, (views, flags, _) = open_predictions(PIN)
    require(review(PIN, job) == REVISION, "reviewed revision")
    attest(read(RELEASE/"claim.json"), PIN, index["witness_sha256"], flags, REVISION, job)
    sheet = read(RELEASE/"relative.json")
    require(sheet["study"] == "E008" and sheet["doi"] == "10.17189/1520652", "LOLA")
    return rows, views["common_disc"], check_reference(flags, sheet["records"])


def tables(rows):
    from delivery import unpack, PRESSURE
    packs = {}
    for key, r in zip(c.KEYS, rows, strict=True):
        require(key == r["binding"]["position"]["key"], "station")
        path = c.clean(BASE/"image_run/out"/key)
        require(file_digest(path/"receipt.json") == file_digest(PRED/(key+".json")), "disk binding")
        packs[key] = unpack(c.clean(path/"pressure.npz"), r["files"]["pressure.npz"], PRESSURE)
    return packs


def process(release):
    rows, _, y = sealed_reference(release)
    packs = tables(rows)
    import pressure
    require(file_digest(pressure.__file__) == EXPECTED, "SP01 implementation")
    result = pressure.analyze(rows, packs, y)
    return dict(prediction_sha256=PIN, release_sha256=release, source_sha256=EXPECTED,
                result=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("release_sha256")
    cli.add_argument("--out", type=Path, help="fresh JSON, otherwise compare with archived result")
    args = cli.parse_args()
    output = process(args.release_sha256)
    if args.out is None:
        require((HERE/"SP01.json").read_bytes() == encode(output), "SP01 replay differs")
        print("decoded 219 verified local tables, exact match", sha(encode(output)))
    else:
        print("SP01 finished", write_new(args.out, output))
