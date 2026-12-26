"""R054. Offline public Git objects only. No controller imports or execution."""
from collections import Counter
from pathlib import Path
import ast
import hashlib
import io
import json
import subprocess

ROOT = Path(__file__).resolve().parents[3]
REV = "dcc03488368a4b15d0b49a590751d392071d3fdd"
BASE = "be375148f99a68680dd283cfc0bcaaeabbdee77b"
EX = "06_实验与结果/"
P = EX + "replication/E014/"
R = EX + "reviews/R041/"
D = "04_月球数据/"
A = "05_算法代码/"
S = A + "jackson_score/"
F = EX + "protocols/E014_sources.json"
B = P + "sealed/"
NEW = ["approval.json", "audit_transport.py", "delivery14.py", "rehearsal.json",
       "rehearsal14.py", "rehearsal_exact.json", "repair.md", "repair_checks.json"]


def need(ok, item):
    if not ok:
        raise ValueError(item)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)+"\n").encode()


def git(*args, data=None):
    return subprocess.check_output(["git", "--no-lazy-fetch", "--no-replace-objects", *args],
                                   input=data, cwd=ROOT)


def objects(names, rev=REV):
    paths = sorted(set(names))
    need(all(n.startswith((A, D, EX)) and ".." not in n and "\n" not in n
             and not n.endswith((".bin", ".npz", ".IMG")) for n in paths), "scope")
    q = "".join(f"{rev}:{n}\n" for n in paths).encode()
    stream = io.BytesIO(git("cat-file", "--batch", data=q))
    out = {}
    for n in paths:
        _, kind, size = stream.readline().split()
        need(kind == b"blob", n)
        out[n] = stream.read(int(size))
        need(stream.read(1) == b"\n", n)
    need(not stream.read(), "unexpected objects")
    return out


def canonical(raw):
    data = json.loads(raw)
    need(encode(data) == raw, "canonical JSON")
    return data


def verify_edit(blobs):
    old, frozen = blobs[S+"one_delivery.py"], blobs[S+"test_score.py"]
    new, practice = blobs[P+"delivery14.py"], blobs[P+"rehearsal14.py"]
    # Reverse the four permitted changes. All controller bytes must then match.
    original = new
    for a, b in [(b"from jackson_score.population", b"from .population"),
                 (b"from jackson_score.lock", b"from .lock"),
                 (b"from rehearsal14 import rehearse\nfrom audit_transport import bind_correction",
                  b"from .test_score import rehearse"),
                 (b"    bind_correction(args, rehearse)\n", b"")]:
        need(original.count(a) == 1, a)
        original = original.replace(a, b)
    need(old == original, "controller changed")
    start = b"def rehearse(rows):"
    body = practice[practice.index(start):].rstrip()
    change = b"index[w]=index.get(w,0)+int(ok)"
    need(body.count(change) == 1 and body.replace(change, b"index[w]+=int(ok)") ==
         frozen[frozen.index(start):frozen.index(b"class TestService")].rstrip(), "counter")
    tree = ast.parse(practice)
    need([type(x) for x in tree.body] == [ast.Expr, ast.ImportFrom, ast.ImportFrom, ast.FunctionDef]
         and tree.body[1].module == "jackson_score.population"
         and tree.body[2].module == "jackson_score.score", "practice dependencies")
    audit = blobs[P+"audit_transport.py"]
    for src in (old, frozen, practice, blobs[P+"rehearsal_exact.json"], blobs[B+"prediction.json"]):
        need(sha(src).encode() in audit, "missing transport pin")
    for path in (P+"delivery14.py", P+"audit_transport.py", P+"rehearsal14.py"):
        ast.parse(blobs[path])
    return {k: sha(blobs[P+k]) for k in NEW}


def check():
    need(git("rev-parse", REV+"^").decode().strip() == BASE, "parent")
    diff = git("diff", "--no-renames", "--name-status", "-z", BASE, REV).decode().split("\0")[:-1]
    need(diff[::2] == ["A"]*9 and set(diff[1::2]) == {P+n for n in NEW} | {R+"review.json"},
         "scope of correction")
    paths = {F, R+"review.json", P+"job.sha256", P+"prediction.sha256", *(P+k for k in NEW)}
    b = objects(paths)
    freeze = canonical(b[F])
    need(sha(encode(freeze["prediction"])) ==
         "0bfc31e1e66dcb683fa44a7a8acc3fb7d12716c9865a778946de532d4f01aea4"
         and freeze["assets_sha256"] ==
         "20428d766f9d9ebfe6fa50f04beb87659e567b50c4031209234b9d8e15087bca", "source pins")
    gate = freeze["gate"]
    need(len(freeze["scoring"]) == 45 and len(freeze["prediction"]) == 72, "freeze size")
    seal = git("ls-tree", "-rz", "--name-only", REV, "--", B).decode().split("\0")[:-1]
    ids = [f"{i:03d}" for i in range(1, 437)]
    need(seal == [B+i+".json" for i in ids]+[B+"prediction.json"], "sealed objects")
    b.update(objects([*freeze["prediction"], *freeze["scoring"], *seal, gate["summary"]]))
    for section in ("prediction", "scoring"):
        for name, digest in freeze[section].items():
            need(sha(b[name]) == digest, name)
    for root in (S, A+"jackson_channel/", A+"jackson_shift/", R, D+"next_delivery/"):
        names = git("ls-tree", "-z", "--name-only", REV+":"+root.rstrip("/")).decode().split("\0")
        need({root+n for n in names if n.endswith(".py")} ==
             {n for n in freeze["scoring"] if n.startswith(root) and n.endswith(".py")}, root)
    report = canonical(b[gate["summary"]])
    need(sha(b[gate["summary"]]) == gate["summary_sha256"] and report["proceed"] is True
         and report["n"] == 5 and report["qualified"] >= 4 and report["dangerous"] == 0
         and report["prediction_sha256"] == gate["prediction_sha256"], "admission")
    home = gate["summary"].rsplit("/", 1)[0]+"/"
    tables = {home+k+".csv": v for k, v in report["artifacts"].items()}
    need({k: sha(raw) for k, raw in objects(tables).items()} == tables, "gate tables")
    need(all(len(b[k]) < 2_000_000 for k in
             (F, P+"approval.json", P+"rehearsal.json", gate["summary"], B+"prediction.json")),
         "checked limits")
    pred_raw = b[B+"prediction.json"]
    pred = canonical(pred_raw)
    job = pred["job"]
    need(pred["schema"] == job["schema"] == "E014.image-only.1" and
         job["prediction"] == freeze["prediction"] and job["freeze_sha256"] == sha(b[F])
         and sha(encode(job["assets"])) == freeze["assets_sha256"]
         and job["gate"] == {k: gate[k] for k in ("summary_sha256", "prediction_sha256")}, "job")
    need(sha(encode(job)) == pred["job_sha256"] == b[P+"job.sha256"].decode().strip()
         and sha(pred_raw) == b[P+"prediction.sha256"].decode().strip(), "commitments")
    review = json.loads(b[R+"review.json"])
    need(len(b[R+"review.json"]) < 8_000_000 and review["study"] == "E014"
         and review["public_mirror"] is True and review["status"] == "unapproved", "review")
    verifiers = "identity.py logic.py discs.py horizontal.py support.py witness.py pins.json PLAN.md".split()
    need({n: sha(b[R+n]) for n in verifiers} == review["verifier_sha256"], "R041 verifier")
    rows = []
    for key, rec, checked in zip(ids, pred["records"], review["reviews"], strict=True):
        raw = b[B+key+".json"]
        need(len(raw) < 2_000_000 and sha(raw) == rec["receipt_sha256"] == checked["receipt_sha256"], key)
        row = canonical(raw)
        bind = row["binding"]
        pos = bind["position"]
        need(sha(encode(bind)) == row["signature"] and bind["job_sha256"] == pred["job_sha256"]
             and pos["key"] == rec["key"] == checked["key"] == key
             and pos["site"] == rec["site"] == checked["site"]
             and row["result"]["status"] == rec["status"] == checked["status"], key)
        rows.append(row)
    need(review["failures"] == {e["key"]: e["status"] for e in pred["records"] if e["status"] != "ok"}
         and review["totals"]["array_count"] == sum(v["array_count"] for v in review["reviews"]) == 11104,
         "failure list or array totals")
    status = dict(Counter(r["result"]["status"] for r in rows))
    phases = dict(Counter(r["phase"] for r in review["reviews"]))
    need(review["status_counts"] == status and review["phase_counts"] == phases
         and review["n"] == len(rows) == 436, "R041 counts")
    pins = dict(freeze_sha256=sha(b[F]), job_sha256=pred["job_sha256"], prediction_sha256=sha(pred_raw))
    need(all(review[k] == v for k, v in pins.items()), "review links")
    fixed = dict(id="E014", **pins, published_at=BASE, review_sha256=sha(b[R+"review.json"]),
                 phase_counts=phases, status_counts=status, n=436, reviewer="R041",
                 authorized="one relative delivery for fixed point support",
                 rehearsal_sha256=sha(b[P+"rehearsal.json"]))
    need(b[P+"approval.json"] == encode(fixed), "approval contents")
    checks = canonical(b[P+"repair_checks.json"])
    need(checks == dict(study="E014", prediction_sha256=sha(pred_raw), all_cases_checked=24,
                        original_KeyError=["876-19-1"]*2, synthetic_sha256=fixed["rehearsal_sha256"],
                        rational_rehearsal_sha256=sha(b[P+"rehearsal_exact.json"])), "checks")
    result = dict(revision=REV, published=BASE, frozen_prediction=72, frozen_scoring=45,
                  hard_gate={k: report[k] for k in ("n", "qualified", "dangerous", "extension_pass")},
                  public_receipts=len(rows), binding=fixed, correction_sha256=verify_edit(b))
    return result, b, rows


if __name__ == "__main__":
    print(encode(check()[0]).decode(), end="")
