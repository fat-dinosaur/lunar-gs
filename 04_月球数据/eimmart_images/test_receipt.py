"""E020 offline negative controls on in-memory ledger copies. No IMG access."""
import copy
import json

import receipt as r
from sealed import HERE, HEADER, cache, check, encode, manifest, sha
from eligibility import gate


def test_rejections():
    check(encode(gate()) == (HERE/"eligibility.json").read_bytes(), "latest gate")
    params = (manifest(), sha((HERE/"eligibility.json").read_bytes()), sha((HERE/"products.json").read_bytes()))
    log = [json.loads(row) for row in cache("transfer.jsonl").read_bytes().splitlines()]
    check(encode(r.summarize(cache("transfer.jsonl").read_bytes(), *params)) == (HERE/"transfer.json").read_bytes(),
          "baseline receipt")
    for name, reason in (("gap", "byte continuity"), ("spacing", "request spacing"), ("budget", "reservation"),
                         ("digest", "archive receipt"), ("abort", "run incomplete")):
        x = copy.deepcopy(log)
        if name == "gap":
            next(i for i in x if i["event"] == "reserve" and i["start"] == HEADER)["start"] += 1
        if name == "spacing":
            pos = next(i for i, k in enumerate(x) if k["event"] == "reserve" and k["request"] == 8)
            x[pos]["utc"] = x[pos-1]["utc"]
        if name == "budget":
            next(i for i in x if i["event"] == "reserve")["charge"] = 1
        if name == "digest":
            next(i for i in x if i["event"] == "verified")["sha256"] = "0"*64
        if name == "abort":
            x.pop()
        try:
            r.summarize(b"".join((json.dumps(k)+"\n").encode() for k in x), *params)
        except ValueError as exc:
            check(str(exc) == reason, "unexpected reason "+str(exc))
            print(name, "rejected", str(exc))
        else:
            raise AssertionError(name)


if __name__ == "__main__":
    test_rejections()
