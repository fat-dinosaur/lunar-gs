"""Single CLI for the versioned experiment contracts."""
import argparse
import csv
import importlib.util
import math
import os
from pathlib import Path
import platform
import re
import runpy
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "05_算法代码/src"
sys.path.insert(0, str(SRC))
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(var, "2")

from lunargs.records import (RECORDS, EX, close_tree, compare_trials, config, read_json,
                             digest, verify_record as verify_standard_record, write_result)


# E039/E040 predate CLI integration. Their existing manifests and markdown
# protocols must remain byte-identical; neither has a protocols/E0xx.json.
PUBLIC = {
    "E039": ("6ac8e6db4a99dce480250b510cd66840c4eca9bf68388e60910dba333f1c39f6",
             "trials.csv", 930, "fe451688e70785cd9d42a6c5b75f0ad52bb95333"),
    "E040": ("8b1f31d0fef810c1d01406b6fe8e1af7a9d4abee49262be02dbe4b38b564fd4f",
             "windows.csv", 75, "baf7bedd5980e7253ac50ee9e49aa908ba991643"),
}


# A development-only dataset has no evaluation fold. Do not invent one to
# satisfy the legacy contract used by locked population experiments.
DEVELOPMENT = {"E041": "simulation", "E042": "observation", "E043": "simulation", "E044": "observation", "E045": "simulation", "E046": "observation", "E047": "simulation", "E049": "observation", "E050": "simulation", "E051": "observation", "E052": "observation", "E053": "observation", "E054": "observation", "E055": "observation", "E056": "observation", "E057": "observation", "E058": "observation", "E059": "observation", "E060": "observation", "E061": "observation", "E062": "observation", "E063": "observation", "E064": "observation", "E065": "observation", "E066": "observation", "E067": "observation", "E068": "observation", "E069": "observation", "E070": "observation", "E071": "observation", "E072": "observation", "E073": "observation", "E074": "observation", "E075": "observation", "E076": "observation", "E077": "observation", "E080": "observation"}

# The E074 replay depends on both the full source list and the reviewed claim.
# The generic loops alone cannot detect a removed manifest entry or missing claim.
E074_LOCK = {
    "records/E074/manifest.json": "cf80efd6cff30006cad81e81c5bce6cb3b7109dba2237cfc8b434cf8e69c95e8",
    "claims/C079.json": "c6c9392211c8c3e491d363066cfcbf74509f3f03f973fa54d11139d8df53a072",
}
DEVELOPMENT_LOCKS = {
    "E074": E074_LOCK,
    "E075": {
        "records/E075/manifest.json": "38d8fc87464bc55e1d28be18ce101f06d962a34c3a4fe43a58cec73647847525",
        "claims/C080.json": "27607347625c05183aeb523f3ca30e00aa4234dd0bd67c77c9162764683d1fc9",
    },
    "E076": {
        "records/E076/manifest.json": "2eeb9a0a71dc2ff200e2466a499b59c52e53b0a185e148cc1ca3e99277170b1c",
        "claims/C081.json": "8474c19d9b9689ac26abb6040af9a72529881dc32e47e8a1e7ad7eb457dacd6e",
    },
    "E077": {
        "records/E077/manifest.json": "74a7bed53c0f11e255a78e5525925874a48462a954c57fb9597c0e5a09a8d5f8",
        "claims/C082.json": "432f4ef0fc5d932e8bc1c6e18f988fb1dcaca7ba36c511c06fb496d7d13dc64d",
    },
    "E080": {
        "records/E080/manifest.json": "9ff43928eb188315764cc498a5f968afc5af259abb5f391a2c279b9774c6ae01",
        "claims/C083.json": "8f23ce56e96a903521d099dc81a0e398d4c3dc3572f44f2638efb57c6f899a65",
    },
}

# This receipt authenticates the original protocol and code list, not a scored run.
E078_RECEIPT = "f8dacfacb522bc7e9473ac957b7da72b4ce5c433ab031ea714092541d5350b46"


# Pins outside the E079 selector's own code list. Its files[] are only
# fingerprints of local objects, never paths to open in this public check.
E079_RECEIPT = "56ac7b7bc014bdb67964955a22e64805c167d429fe30c6109badee478f2e6b42"
R396_LOCKS = {
    "selection.json": "0851be7d64e277e31f8ca04f1bc6e179005f9c98262a3a7e63a5b8ef85a5102d",
    "failure.json": "05b0ec6a8ec423148cfe7510c2bce6dac39e29706a34546167b0933c89f8d8d2",
    "checkpoint.py": "fa9e49e19bb91ca1b1da56c1a6f330f837ae87bdb5d595c01b29a4b68798f5ff",
    "README.md": "c4f5573caa8bac047173db7929cce1c8988701ca5a3af1adb9f4c17fa27acbb4",
    "RUN.md": "9f1c7dcdeaff33956c6479ffa91b2ec6da7d35cf38ce1e62b2e60f8a9bd87b7e",
    "BRUTE.md": "2df5c27b7fcfdcd8c6cb37a19b2f08d82e7f066918c7eb46a5e0c62ec376d4d8",
    "EQUIV.md": "48e471549eed1a1c20a6e828f163872fc763584a3ba64281c41c566bd3a4136c",
}


def _abort_receipt(project, study, expected):
    tasks = [t for t in project["tasks"] if t["id"] == study]
    if (len(tasks) != 1 or tasks[0].get("state") != "blocked" or tasks[0].get("check") != "verify_abort"
            or tasks[0].get("owner") != "00" or tasks[0].get("scope") != "05_算法代码/ellipsoid_gs"
            or tasks[0].get("depends") != ["E073", "E076"]
            or tasks[0].get("evidence") != f"06_实验与结果/records/{study}/candidates.json"):
        raise ValueError(f"{study}: expected the blocked task and its failure receipt")
    folder = RECORDS/study
    receipt = folder/"candidates.json"
    if (folder.resolve() != folder or not folder.is_dir()
            or set(folder.iterdir()) != {receipt} or receipt.resolve() != receipt
            or not receipt.is_file() or digest(receipt) != expected):
        raise ValueError(f"{study}: missing or changed failure receipt, or extra output")
    return read_json(receipt)


def _abort_files(study, files):
    for name, expected in files.items():
        p = ROOT/name
        if (p.resolve() != p or not p.is_relative_to(ROOT) or p.is_relative_to(ROOT/"local")
                or not p.is_file() or digest(p) != expected):
            raise ValueError(f"{study}: missing or changed {name}")


def _abort_protocol(study):
    if read_json(EX/"protocols"/(study+".json")) != {
            "id": study, "kind": "observation", "split": "development",
            "roles": {"development": ["POLAR-11-A_30"]}}:
        raise ValueError(f"{study}: wrong development protocol")


def verify_e078_abort(project):
    """Only the specific pre-anchor stop is admissible. No results or training."""
    row = _abort_receipt(project, "E078", E078_RECEIPT)
    error = row["error"]
    if (row["id"] != "E078" or row["schema"] != "E078.failure.v1"
            or row["status"] != "aborted_before_anchors" or error["stage"] != "count_old_events"
            or error["event_limit"] != 32_000_000 or error["event_count_lower_bound"] != 32_000_001
            or error["event_count_total"] is not None or error["exit_code"] != 1
            or row["training_allowed"] is not False or row["allow_after_native_check"] is not False
            or row["candidate_lock_created"] is not False or row["selection"] is not None
            or row["roles"] != {} or row["actual_anchor_count"] is not None
            or row["actual_guard_births"] is not None or row["raw_file_count_at_stop"] != 0):
        raise ValueError("E078: not the registered pre-anchor abort")
    _abort_files("E078", row["code"])
    _abort_protocol("E078")
    return ("E078 development aborted_before_anchors: count_old_events > 32000000; "
            "training_allowed=false; no predictions or scores.")


def _e079_evidence(row):
    """Check the public dependency chain before using the two inventories."""
    base = EX/"reviews/R396"
    prefix = base.relative_to(ROOT).as_posix() + "/"
    _abort_files("E079", {prefix+k: v for k, v in R396_LOCKS.items()})
    selected = read_json(base/"selection.json")
    failed = read_json(base/"failure.json")
    cfg = selected["config"]
    code = cfg["code"]
    _abort_files("E079", code)
    _abort_protocol("E079")
    proof = read_json(base/"accept.json")
    _abort_files("E079", {prefix+"PRECHECK.md": proof["report_sha256"]})
    names = set(R396_LOCKS) | {"accept.json", "PRECHECK.md", "brute.py", "equiv.py", "test79.py"}
    if {p.name for p in base.iterdir() if p.name != "__pycache__"} != names:
        raise ValueError("E079: missing or extra R396 evidence")
    prior = read_json(RECORDS/"E078/candidates.json")
    if (proof["accepted"] is not True or proof["protocol"] != row["protocol"]
            or proof["driver"] != row["implementation"]
            or proof["source"]["06_实验与结果/records/E078/candidates.json"] != E078_RECEIPT
            or len(code) != 25 or code != prior["code"] | proof["source"] | {
                prefix+"accept.json": digest(base/"accept.json")}):
        raise ValueError("E079: inconsistent selection prerequisites")
    # Cross-link only published hashes, not the images or scene files.
    origin = read_json(RECORDS/"E073/predictions.json")["files"]
    if (cfg["photo"] != read_json(RECORDS/"E073/starts.json")["source"]
            or cfg["source"] != {"base.npz": origin["zer/adaptive/final.npz"],
                                  "base_right.npz": origin["zer/adaptive/final_right.npz"],
                                  "base_view.npz": origin["zer/adaptive/final_view.npz"],
                                  "camera.json": origin["zer/settings.json"]}):
        raise ValueError("E079: inconsistent source fingerprints")
    return selected, failed


def verify_e079_abort(project):
    """The selection exists. The fourth independent view check did not pass."""
    row = _abort_receipt(project, "E079", E079_RECEIPT)
    selected, failed = _e079_evidence(row)
    cfg = selected["config"]
    arms = ["keep", "guard", "ncc", "joint", "flat", "front", "color", "ncc_raw"]
    if (set(selected) != {"config", "files", "resource", "selection_seconds"}
            or cfg["experiment"] != "E079" or cfg["methods"] != arms
            or set(selected["selection_seconds"]) != set(arms)
            or row["completed_view_files"] != arms[:3] or row["failed_arm"] != arms[3]
            or row["not_reached"] != arms[4:] or row["status"] != "aborted_during_audit"
            or row["roles"] != {} or row["allow_after_native_check"] is not False
            or row["candidate_lock_created"] is not False
            or any(r["id"] != "E079" or r["schema"] != "E079.failure.v1" or r["stage"] != "audit"
                   or r["training_allowed"] is not False for r in (row, failed))):
        raise ValueError("E079: invalid audit stop or training permission")
    if (failed["frames"] != [["birth79.py", 204], ["birth79.py", 139], ["birth78.py", 24]]
            or failed["error"] != "ValueError" or row["error"] != "ValueError: sparse insertion"
            or row["failed_check"] != "array_equal(fast, prediction) AND max_abs_error <= 1e-7"
            or row["sparse_equal"] is not None or row["max_abs_error"] is not None):
        raise ValueError("E079: changed failure or invented diagnostic")

    # Compare keys and values, never unique hashes. Two arms can share bytes.
    original = selected["files"]
    checkpoint = failed["files"]
    expected = ({"source.npz", "anchors.json"} | {f"bank/{i:03d}.npz" for i in range(128)}
                | {f"{m}/{n}" for m in arms for n in ("state.npz", "trace.json", "prediction.npz")})
    extra = {"selection.json"} | {f"{m}/{n}" for m in arms[:3] for n in ("cpu.npz", "counterfactual.json")}
    if (set(original) != expected or set(checkpoint) != expected | extra
            or not original.items() <= checkpoint.items()
            or any(not re.fullmatch("[0-9a-f]{64}", h) for h in checkpoint.values())
            or row["selection"] != R396_LOCKS["selection.json"]
            or failed["selection"] != row["selection"] or checkpoint["selection.json"] != row["selection"]
            or row["failure_sha256"] != R396_LOCKS["failure.json"]
            or row["selection_files"] != len(original) or row["checkpoint_files"] != len(checkpoint)+1):
        raise ValueError("E079: inconsistent selection or failure inventory")
    decisions = row["partial_decisions"]
    accounting = row["accounting"]
    if (cfg["budget"] != 128 or row["anchors"] != cfg["budget"]
            or set(decisions) != set(arms) or decisions["keep"] != {}
            or any(sum(decisions[m].values()) != row["anchors"] for m in arms[1:])
            or sum(row["old_status"].values()) != row["anchors"]
            or sum(row["events_by_eye"]) != row["events"] or row["batches"] != accounting["builds"]
            or cfg["cap_scope"] != "resident" or cfg["cap"] != 32_000_000
            or not 0 < accounting["max_resident"] <= accounting["batch_limit"] <= cfg["cap"]
            or row["selection_resource"] != selected["resource"]
            or row["charged_seconds"] != failed["elapsed_s"]
            or row["peak_bytes"] != max(selected["resource"]["peak_bytes"], failed["peak_bytes"])):
        raise ValueError("E079: inconsistent partial counts or resources")
    return (f"E079 development aborted_during_audit: selection_files={len(original)}, "
            f"checkpoint_files={len(checkpoint)+1}, completed_views=keep,guard,ncc; "
            "joint failed, failing condition unknown; training_allowed=false; "
            "no accepted candidate lock or scores.")


# Only these two evidence contracts can replace a scored record.
ABORT_CHECKS = {"E078": verify_e078_abort, "E079": verify_e079_abort}


def scored_folders(project):
    # Check both stops before enumeration, even if an entire folder was removed.
    if (ABORT_CHECKS.keys() & (DEVELOPMENT.keys() | PUBLIC.keys())
            or any(t.get("check") == "verify_abort" and t["id"] not in ABORT_CHECKS for t in project["tasks"])):
        raise ValueError("unexpected or conflicting abort registration")
    for verify in ABORT_CHECKS.values():
        print(verify(project))
    return sorted(p for p in RECORDS.glob("E[0-9][0-9][0-9]") if p.name not in ABORT_CHECKS)


def development_protocol(study):
    p = EX/"protocols"/(study+".json")
    obj = read_json(p)
    roles = obj.get("roles", {})
    ids = roles.get("development", [])
    if (obj.get("id") != study or obj.get("kind") != DEVELOPMENT[study]
            or obj.get("split") != "development" or set(roles) != {"development"}
            or not isinstance(ids, list) or not ids
            or any(not isinstance(k, str) or not k.strip() or k.strip()!=k for k in ids)
            or len(set(k.casefold() for k in ids)) != len(ids)):
        raise ValueError(f"{study}: invalid development-only contract")
    if obj["kind"] == "simulation" and any(not re.fullmatch(r"texture-(?:0|[1-9][0-9]*)",k) for k in ids):
        raise ValueError("noncanonical synthetic seed")
    return p


EXTRA_TABLES = {"E049": ("coverage.csv", "traces.csv")}


def check_e080_penalty(row):
    """Necessary E080 bounds, in mm, for score and alpha-threshold rows."""
    keys = ("n", "answered", "missing", "gt1_answered", "fail")
    n, answered, missed, bad, fail = (int(str(row[k])) for k in keys)
    if not (0 <= bad <= answered <= n and answered+missed == n and fail == bad+missed):
        raise ValueError("inconsistent counts")

    def mean(key, required):
        value = row.get(key)
        if value in ("", None):
            if required:
                raise ValueError(f"missing {key}")
            return None
        value = float(value)
        if not required or not math.isfinite(value) or value < 0:
            raise ValueError(f"unexpected or invalid {key}")
        return value

    loss = mean("capped_mm", n > 0)
    raw = mean("conditional_mae_mm", answered > 0)
    full = mean("complete_mae_mm", n > 0 and not missed)
    if not n:
        return
    eps = 1e-8
    if full is not None and abs(full-raw) > eps:
        raise ValueError("complete and conditional means disagree")
    # Clipping cannot increase the answered sum. It is unchanged if none exceed 1 m.
    uncapped = (raw or 0.0) * (answered/n) + 1000 * missed/n
    if not 1000 * fail/n - eps <= loss <= min(1000, uncapped) + eps:
        raise ValueError("capped loss outside penalty bounds")
    if not bad and abs(loss-uncapped) > eps:
        raise ValueError("missing penalty mismatch")


def verify_e080_costs():
    base = EX/"reviews/R393"
    for path in (base/"raw_pooled.csv", base/"raw_480.csv", base/"raw_672.csv", RECORDS/"E080/trials.csv"):
        with path.open(encoding="utf8", newline="") as stream:
            for number, row in enumerate(csv.DictReader(stream), 2):
                if row["kind"] in ("score", "half"):
                    try:
                        check_e080_penalty(row)
                    except (ValueError, KeyError, TypeError) as exc:
                        raise ValueError(f"E080: {path.name} line {number}: {exc}") from exc


def verify_development(folder):
    study = folder.name
    if study in DEVELOPMENT_LOCKS:
        for name, expected in DEVELOPMENT_LOCKS[study].items():
            path = EX/name
            if path.resolve() != path or not path.is_file() or digest(path) != expected:
                raise ValueError(f"{study}: missing or changed {name}")
    p = development_protocol(study)
    row = read_json(folder/"manifest.json")
    inputs, outputs = row["inputs"], row["outputs"]
    if (folder != RECORDS/study or row["id"] != study or row["kind"] != DEVELOPMENT[study]
            or row.get("run",{}).get("split") != "development"
            or set(outputs) != {"trials.csv","summary.json",*EXTRA_TABLES.get(study,())}
            or p.relative_to(ROOT).as_posix() not in inputs
            or not any(k.startswith("06_实验与结果/protocols/"+study) and k.endswith(".md") for k in inputs)
            or row["dirty_inputs"] is not False or not re.fullmatch("[0-9a-f]{7,40}",row["revision"])):
        raise ValueError(f"{study}: incomplete or mislabeled development record")
    for base, group in [(ROOT,inputs),(folder,outputs)]:
        for name,h in group.items():
            f = base/name
            if (f.resolve()!=f or not f.is_relative_to(base) or f.is_relative_to(ROOT/"local")
                    or digest(f)!=h):
                raise ValueError(f"{study}: changed {name}")
    with (folder/"trials.csv").open(encoding="utf8",newline="") as f:
        if sum(1 for _ in csv.DictReader(f))!=row["rows"] or row["rows"]<1:
            raise ValueError(f"{study}: unexpected row count")
    if study == "E080":
        verify_e080_costs()
    return row


def replay_development(study,target):
    record = verify_development(RECORDS/study)
    local=ROOT/"local"
    if (not target.is_relative_to(local) or target==local or target.exists() or
            any(target.is_relative_to(local/d) for d in
                ("worktrees","observations","external","thesis","05_私人记录"))):
        raise ValueError("use a fresh directory below local/")
    if study=="E041":
        script=SRC.parent/"stereo_gs"/"archive41.py"
        args=["replay",str(target)]
    elif study=="E042":
        script=SRC.parent/"polar"/"archive.py"
        args=[str(target)]
    elif study=="E043":
        script=SRC.parent/"stereo_gs"/"archive43.py"
        args=["replay",str(target)]
    elif study=="E044":
        script=SRC.parent/"polar_init"/"archive.py"
        args=[str(target)]
    elif study=="E046":
        script=SRC.parent/"polar_pair"/"archive.py"
        args=[str(target)]
    elif study=="E045":
        script=SRC.parent/"stereo_gs"/"archive45.py"
        args=["replay",str(target)]
    elif study=="E047":
        script=SRC.parent/"stereo_gs"/"archive47.py"
        args=["replay",str(target)]
    elif study=="E049":
        script=SRC.parent/"stereo_gs"/"archive49.py"
        args=["replay",str(target)]
    elif study=="E050":
        script=SRC.parent/"local_plane"/"archive50.py"
        args=["replay",str(target)]
    elif study=="E051":
        script=SRC.parent/"local_plane"/"archive51.py"
        args=["replay",str(target)]
    elif study=="E052":
        script=SRC.parent/"local_plane"/"archive52.py"
        args=["replay",str(target)]
    elif study=="E053":
        script=SRC.parent/"local_plane"/"archive53.py"
        args=["replay",str(target)]
    elif study=="E054":
        script=SRC.parent/"local_plane"/"archive54.py"
        args=["replay",str(target)]
    elif study=="E055":
        script=SRC.parent/"local_plane"/"archive55.py"
        args=["replay",str(target)]
    elif study=="E056":
        script=SRC.parent/"ray_search"/"archive56.py"
        args=["replay",str(target)]
    elif study=="E057":
        script=SRC.parent/"cross_view"/"archive57.py"
        args=["replay",str(target)]
    elif study=="E058":
        script=SRC.parent/"cross_view"/"archive58.py"
        args=["replay",str(target)]
    elif study=="E059":
        script=SRC.parent/"paired_light"/"archive59.py"
        args=["replay",str(target)]
    elif study=="E060":
        script=SRC.parent/"paired_light"/"archive60.py"
        args=["replay",str(target)]
    elif study=="E061":
        script=SRC.parent/"paired_light"/"archive61.py"
        args=["replay",str(target)]
    elif study=="E062":
        script=SRC.parent/"ellipsoid_gs"/"archive62.py"
        args=["replay",str(target)]
    elif study=="E063":
        script=SRC.parent/"ellipsoid_gs"/"archive63.py"
        args=["replay",str(target)]
    elif study=="E064":
        script=SRC.parent/"ellipsoid_gs"/"archive64.py"
        args=["replay",str(target)]
    elif study=="E065":
        script=SRC.parent/"ellipsoid_gs"/"archive65.py"
        args=["replay",str(target)]
    elif study=="E066":
        script=SRC.parent/"ellipsoid_gs"/"archive66.py"
        args=["replay",str(target)]
    elif study=="E068":
        script=SRC.parent/"ellipsoid_gs"/"archive68.py"
        args=["replay",str(target)]
    elif study=="E067":
        script=SRC.parent/"ellipsoid_gs"/"archive67.py"
        args=["replay",str(target)]
    elif study=="E069":
        script=SRC.parent/"ellipsoid_gs"/"archive69.py"
        args=["replay",str(target)]
    elif study=="E070":
        script=SRC.parent/"ellipsoid_gs"/"archive70.py"
        args=["replay",str(target)]
    elif study=="E071":
        script=SRC.parent/"ellipsoid_gs"/"archive71.py"
        args=["replay",str(target)]
    elif study=="E072":
        script=SRC.parent/"ellipsoid_gs"/"archive72.py"
        args=["replay",str(target)]
    elif study=="E073":
        script=SRC.parent/"ellipsoid_gs"/"archive73.py"
        args=["replay",str(target)]
    elif study=="E074":
        script=SRC.parent/"ellipsoid_gs"/"archive74.py"
        args=["replay",str(target)]
    elif study=="E075":
        script=SRC.parent/"ellipsoid_gs"/"archive75.py"
        args=["replay",str(target)]
    elif study=="E076":
        script=SRC.parent/"ellipsoid_gs"/"archive76.py"
        args=["replay",str(target)]
    elif study=="E077":
        script=SRC.parent/"ellipsoid_gs"/"archive77.py"
        args=["replay",str(target)]
    elif study=="E080":
        script=SRC.parent/"ellipsoid_gs"/"archive80.py"
        args=["replay",str(target)]
    else:
        raise ValueError(f"{study}: see the record for replay instructions")
    subprocess.run([sys.executable,"-B",str(script),*args],cwd=ROOT,check=True)
    if study in DEVELOPMENT_LOCKS:
        for name, expected in record["outputs"].items():
            if digest(target/name) != expected:
                raise ValueError(f"{study}: replay mismatch in {name}")
    close_tree(read_json(RECORDS/study/"summary.json"),read_json(target/"summary.json"),atol=0,rtol=0)
    compare_trials(RECORDS/study/"trials.csv",target/"trials.csv",atol=0,rtol=0)
    for table in EXTRA_TABLES.get(study,()):
        if digest(RECORDS/study/table) != digest(target/table):
            raise ValueError(f"{study}: replay mismatch in {table}")
    print(study, "development, public table replay only. No retraining or new observations.")
    return 0


def verify_record(folder):
    folder = Path(folder)
    study = folder.name
    if study in ABORT_CHECKS:
        phase = "before anchors" if study == "E078" else "during audit"
        raise ValueError(f"{study}: aborted {phase}, no scored record or claim")
    if study in DEVELOPMENT:
        return verify_development(folder)
    if study not in PUBLIC:
        return verify_standard_record(folder)
    expected, table, count, commit = PUBLIC[study]
    path = folder/"manifest.json"
    if folder != RECORDS/study or digest(path) != expected:
        raise ValueError(f"{study}: unexpected public manifest")
    manifest = read_json(path)
    # E039 also lists its panels as outputs, relative to the repository.
    for base, files in [(ROOT, manifest["inputs"]),
                        (ROOT if study == "E039" else folder, manifest["outputs"])]:
        for name, h in files.items():
            f = base/name
            if f.resolve() != f or digest(f) != h:
                raise ValueError(f"{study}: changed {name}")
    with (folder/table).open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    field = "relation" if study == "E039" else "shift"
    if (len(rows) != count or {int(r["k"]) for r in rows} != set(range(-7, 8))
            or len({(r["k"], r[field]) for r in rows}) != count):
        raise ValueError(f"{study}: unexpected rows")
    return dict(id=study, kind="observation", revision=commit, rows=count)


def replay_public(study, target):
    """Run the pinned public algebra. Never import an acquisition module."""
    record = verify_record(RECORDS/study)
    local = ROOT/"local"
    if (not target.is_relative_to(local) or target == local or
            any(target.is_relative_to(local/d) for d in
                ("worktrees", "observations", "external", "thesis", "05_私人记录"))):
        raise ValueError("use a dedicated local scratch directory")
    here = EX/"replication"/study
    # E039 imports its sibling core by bare name; isolate it across CLI calls.
    previous = sys.modules.pop("core", None)
    sys.path.insert(0, str(here))
    try:
        ns = runpy.run_path(str(here/"replay.py"), run_name="__main__")
        # E039 keeps its rebuilt products, E040 retains the parsed rows.
        built = ns["products"] if study == "E039" else ns["products"](ns["rows"])
    finally:
        sys.path.pop(0)
        sys.modules.pop("core", None)
        if previous is not None:
            sys.modules["core"] = previous
    source = RECORDS/study
    files = {p.name:b for p, b in built.items() if p.parent == source}
    if study == "E040":
        files["trials.csv"] = files["windows.csv"]  # CLI alias in scratch only
    target.mkdir(parents=True, exist_ok=True)
    for p in target.iterdir():
        if (p.name not in files or p.is_symlink() or not p.is_file()
                or p.stat().st_nlink != 1 or p.read_bytes() != files[p.name]):
            raise ValueError("expected empty or identical scratch output")
    for name, body in files.items():
        p = target/name
        if not p.exists():
            with p.open("xb") as f:
                f.write(body)
        if p.read_bytes() != body:
            raise ValueError(f"{study}: output differs")
    close_tree(read_json(source/"summary.json"), read_json(target/"summary.json"), atol=0, rtol=0)
    compare_trials(source/PUBLIC[study][1], target/"trials.csv", atol=0, rtol=0)
    print(study, record["rows"], "records, 15 windows", target)
    print("summary and rows verified")
    return 0


def read_plan():
    import yaml
    return yaml.safe_load((ROOT / "PROJECT.yaml").read_text(encoding="utf8"))


def doctor():
    from importlib.metadata import version
    print(platform.system(), platform.machine(), platform.python_version())
    for name in ["numpy", "scipy", "PyYAML", "pytest", "torch", "rasterio", "spiceypy"]:
        try:
            val = version(name)
        except importlib.metadata.PackageNotFoundError:
            val = "unavailable"
        print(f"{name:14s} {val}")
    if importlib.util.find_spec("torch"):
        import torch
        print("CUDA", torch.version.cuda, "ready", torch.cuda.is_available())
        if torch.cuda.is_available():
            print(torch.cuda.get_device_name(0), "free MiB", torch.cuda.mem_get_info()[0]//2**20)
    return 0


def validate_tasks(project):
    tasks = project["tasks"]
    owners = project.get("owners", [])
    if (not owners or len(set(owners)) != len(owners) or
            not all(isinstance(x, str) and re.fullmatch("[0-9]{2}", x) for x in owners)):
        raise ValueError("a unique list of two-digit owner IDs is required")
    ids = {x["id"] for x in tasks}
    if not tasks or len(ids) != len(tasks):
        raise ValueError("task IDs must be unique and nonempty")
    done = {x["id"] for x in tasks if x["state"] == "verified"}
    graph = {}
    for t in tasks:
        title = t["id"]
        if not re.fullmatch(r"(?:T[0-9]{2,}|E[0-9]{3})", title):
            raise ValueError(f"{title}: unexpected id")
        if t["owner"] not in owners:
            raise ValueError(f"{title}: unknown owner")
        folder = (ROOT/t["scope"]).resolve()
        if not folder.is_relative_to(ROOT) or not folder.is_dir():
            raise ValueError(f"{title}: invalid task scope")
        if t["state"] not in {"planned","active","review","verified","blocked"}:
            raise ValueError(f"{title}: unknown state")
        if not set(t["depends"]) <= ids:
            raise ValueError(f"{title}: unknown dependency")
        if title in done:
            if not set(t["depends"]) <= done:
                raise ValueError(f"{title}: unverified dependencies")
            if not t.get("evidence") or not (ROOT/t["evidence"]).is_file():
                raise ValueError(f"{title}: missing evidence")
            if t["check"] == "reproduce":
                verify_record(RECORDS/title)
        graph[title] = set(t["depends"])
    while graph:
        ready = {k for k,v in graph.items() if not v}
        if not ready:
            raise ValueError(f"task dependency cycle: {sorted(graph)}")
        graph = {k:v-ready for k,v in graph.items() if k not in ready}


def check_claims():
    for p in sorted((EX/"claims").glob("*.json")):
        c = read_json(p)
        if p.stem != c["id"] or not c.get("limitations") or not c.get("checks"):
            raise ValueError(f"incomplete claim {p.stem}")
        for check in c["checks"]:
            path = RECORDS/check["run"]
            rec = verify_record(path)
            if rec["kind"] != c["kind"]:
                raise ValueError(f"{p.stem}: scope mismatch")
            val = read_json(path/"summary.json")
            for part in check["path"]:
                val = val[part]
            close_tree(val, check["value"], atol=check.get("atol", 1e-9), ref=p.stem)


def check(light=False):
    project = read_plan()
    validate_tasks(project)
    folders = scored_folders(project)
    for p in sorted((EX/"protocols").glob("E[0-9][0-9][0-9].json")):
        if p.stem in ABORT_CHECKS:  # Both protocol files checked by the specific verifier.
            continue
        development_protocol(p.stem) if p.stem in DEVELOPMENT else config(p.stem)
    for p in folders:
        verify_record(p)
    check_claims()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    args = [sys.executable, "-m", "pytest", "-q", str(SRC.parent/"tests")]
    if light:
        # The lightweight job must be runnable without PyTorch or CUDA.
        args.extend(["--ignore-glob=*test_splat*.py", "--ignore-glob=*test_pyramid*.py"])
    return subprocess.run(args, cwd=ROOT, env=env).returncode


def experiment(args):
    if args.id in ABORT_CHECKS:
        raise ValueError(ABORT_CHECKS[args.id](read_plan()) + " Use report for the read-only check.")
    if args.id in DEVELOPMENT:
        if args.command!="reproduce" or not args.out:
            raise ValueError("use reproduce with a new --out or see the study-specific training guide")
        return replay_development(args.id, (ROOT/args.out).resolve())
    if args.id in PUBLIC:
        dest = ROOT/args.out if args.out else ROOT/"local/04_训练输出"/args.id
        return replay_public(args.id, dest.resolve())
    cfg = config(args.id)
    target = ((ROOT / args.out) if args.out else (ROOT / "local/04_训练输出"/args.id)).resolve()
    if not target.is_relative_to((ROOT / "local").resolve()) or target in [
            (ROOT/"local").resolve(), (ROOT/"local/thesis").resolve()] or target.is_relative_to(
            (ROOT/"local/worktrees").resolve()) or target.is_relative_to((ROOT/"local/thesis").resolve()):
        raise ValueError("run to local/ first, then review evidence before publication")
    if args.id == "E000":
        from lunargs.oracle import run
        rows, stats = run(cfg)
        write_result(cfg, rows, stats, target, ["oracle.py","scene.py"])
    elif args.id == "E001":
        from lunargs.evaluate import run
        rows, stats = run(cfg, target)
    elif args.id == "E002":
        from lunargs.apollo import run
        rows, stats = run(cfg, target)
    elif args.id == "E003":
        from lunargs.score_challenge import run
        rows, stats = run(cfg, target)
    elif args.id == "E004":
        from lunargs.score_field import run
        rows, stats = run(cfg, target)
    elif args.id == "E005":
        from lunargs.preflight import run
        rows, stats = run(cfg, target)
    elif args.id == "E006":
        from lunargs.score_cohort import run
        rows, stats = run(cfg, target)
    elif args.id == "E007":
        sys.path.insert(0, str(SRC.parent/"external"))
        from score_track import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E008":
        sys.path.insert(0, str(SRC.parent/"laser_pairs"))
        from score_public import replay
        rows, stats = replay(cfg, target)
    elif args.id in ("E009", "E010"):
        sys.path.insert(0, str(EX/"replication"))
        from paired_archive import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E014":
        sys.path.insert(0, str(EX/"replication/E014"))
        from archive14 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E035":
        sys.path.insert(0, str(EX/"replication/E035"))
        from archive35 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E036":
        sys.path.insert(0, str(EX/"replication/E036"))
        from archive36 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E037":
        sys.path.insert(0, str(EX/"replication/E037"))
        from archive37 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E038":
        sys.path.insert(0, str(EX/"replication/E038"))
        from archive38 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E034":
        sys.path.insert(0, str(EX/"replication/E034"))
        from archive34 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E033":
        sys.path.insert(0, str(EX/"replication/E033"))
        from archive33 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E032":
        sys.path.insert(0, str(EX/"replication/E032"))
        from archive32 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E030":
        sys.path.insert(0, str(EX/"replication/E030"))
        from archive30 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E029":
        sys.path.insert(0, str(EX/"replication/E029"))
        from archive29 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E027":
        sys.path.insert(0, str(EX/"replication/E027"))
        from archive27 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E026":
        sys.path.insert(0, str(EX/"replication/E026"))
        from archive26 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E025":
        sys.path.insert(0, str(EX/"replication/E025"))
        from archive25 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E024":
        sys.path.insert(0, str(EX/"replication/E024"))
        from archive24 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E022":
        sys.path.insert(0, str(EX/"replication/E022"))
        from archive22 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E021":
        sys.path.insert(0, str(EX/"replication/E021"))
        from archive21 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E019":
        sys.path.insert(0, str(EX/"replication/E019"))
        from archive19 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E018":
        sys.path.insert(0, str(EX/"replication/E018"))
        from archive18 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E017":
        sys.path.insert(0, str(EX/"replication/E017"))
        from archive17 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E016":
        sys.path.insert(0, str(EX/"replication/E016"))
        from archive16 import replay
        rows, stats = replay(cfg, target)
    elif args.id == "E011":
        sys.path.insert(0, str(EX/"replication/E011"))
        from archive11 import replay
        rows, stats = replay(cfg, target)
    else:
        raise ValueError(f"no runner for {args.id}")
    print(args.id, len(rows), "records", target)
    if args.command == "reproduce":
        source = RECORDS / args.id
        verify_record(source)
        tol = dict(atol=1.e-9,rtol=1.e-7) if args.id=="E000" else dict(atol=2.e-5,rtol=1.e-5)
        close_tree(read_json(source/"summary.json"), stats, **tol)
        compare_trials(source/"trials.csv",target/"trials.csv",**tol)
        print("summary and rows verified")
    return 0


def show_handoff(project):
    """Show the current handoff without treating the historical backlog as orders."""
    management = ROOT / "00_项目管理"
    roles = (management / "会话分工与协作规则.md").read_text(encoding="utf8")
    roster = re.findall(r"^\|[ \t]*(\d{2})[ \t]*\|", roles, re.MULTILINE)
    if sorted(roster) != sorted(project["owners"]):
        raise ValueError("会话分工与 PROJECT.yaml 负责人不一致，请先核对。")
    schedule = (management / "科研任务调度.md").read_text(encoding="utf8")
    sections = re.findall(r"^## 当前调度[ \t]*$(.*?)(?=^## |\Z)", schedule, re.M | re.S)
    if len(sections) != 1 or not sections[0].strip():
        raise ValueError("调度状态缺失，请先核对主工作区授权与实际任务。")
    print("先读主工作区 AGENTS.md，核对授权、时间与额度。此命令只读，不会恢复科研。")
    print(project["question"])
    print(sections[0].strip())
    print("00_项目管理/接续说明.md → 总体研究路线.md → 当前研究进度.md → 科研任务调度.md")
    print("任务表中未验收的历史事项（不代表已派发）")
    for task in project["tasks"]:
        if task["state"] != "verified":
            print(task["id"], task["owner"], task["state"], task["scope"],
                  task.get("next", task["check"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for cmd in ["doctor","resume","report"]:
        commands.add_parser(cmd)
    commands.add_parser("check").add_argument("--light",action="store_true")
    for cmd in ["run","reproduce"]:
        item = commands.add_parser(cmd)
        item.add_argument("id")
        item.add_argument("--out", help="separate output directory")
    args = parser.parse_args()
    if args.command == "doctor":
        return doctor()
    if args.command == "check":
        return check(args.light)
    if args.command == "resume":
        project = read_plan()
        validate_tasks(project)
        show_handoff(project)
        return 0
    if args.command == "report":
        folders = scored_folders(read_plan())
        check_claims()
        for p in folders:
            obj = verify_record(p)
            print(obj["id"], obj["kind"], obj["rows"], obj["revision"][:10])
        for p in sorted((EX/"claims").glob("*.json")):
            claim = read_json(p)
            print(p.stem, claim["statement"], claim["limitations"])
        return 0
    return experiment(args)


if __name__ == "__main__":
    raise SystemExit(main())
