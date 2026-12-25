"""Custodian only. A durable single-use claim must precede any restricted-data decoding."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

from storage import BASE, ROOT, HERE, EX, load, digest, save, encoded, sha
from accept_track import POST, PUBLISHED, WITNESS, LOCK, verify, witness
from fingerprints import DAY_ORDER, roster
from score_track import stats
import lalt_score_io as decoder
from lalt_delivery import flags
from lalt_flags import DAYS

TS = HERE/"ts_identity.json"
OUT = BASE/"measurement_release"
# This address is attached to the population, independent of solver and run name.
CLAIM = ROOT/"local/claims/SELENE_LALT_TS_V2_20080312_20080629_20080326_154.json"


def reserve(file, record):
    file.parent.mkdir(exist_ok=True,parents=True)
    data = encoded(record)
    with file.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if digest(file) != sha(data):
        raise ValueError("persistent claim failed")
    return sha(data)


def committed(args):
    def git(*argv):
        return subprocess.run(["git","-C",str(ROOT),*argv], capture_output=True, check=True).stdout
    public = git("rev-parse","origin/main").decode().strip()
    if (len(args.published) != 40 or public != args.published or git("rev-parse","HEAD").decode().strip() != public):
        raise ValueError("public commit not current")
    if POST.exists() or OUT.exists() or CLAIM.exists():
        raise FileExistsError("release already claimed")
    entries, job = verify(args.commitment)
    w = witness(args.commitment, job)
    if digest(WITNESS) != args.witness or digest(WITNESS.with_name("review.json")) != w["review_sha256"]:
        raise ValueError("need the independent published witness")
    git("merge-base", "--is-ancestor", w["revision"], public)
    if w["revision"] == public:
        raise ValueError("witness must follow independently committed predictions")
    for path, rev in [(LOCK,public), (WITNESS,public), (PUBLISHED/"prediction.json",w["revision"])]:
        if git("show",rev+":"+path.relative_to(ROOT).as_posix()) != path.read_bytes():
            raise ValueError("public object mismatch")
    args_list = ["status","--porcelain","--", "01_基础知识", "04_月球数据", "05_算法代码",
                 "06_实验与结果/protocols", "06_实验与结果/replication/E007_predictions", "06_实验与结果/reviews"]
    if git(*args_list).strip():
        raise ValueError("dirty inputs or evidence")
    return entries


def reference_sources():
    return tuple(decoder.Source(**r["source"]) for r in load(TS))


def bodies():
    """Prior to claim, only lengths, SHA-256 and the agreed non-science headers are checked."""
    packets, ts, rd, labels = [], {}, {}, {}
    for saved,meta in zip(reference_sources(),load(TS),strict=True):
        day = saved.day
        source = ROOT/"local/lalt_raw"/(saved.product_id+".TAB")
        label = (ROOT/"local/lalt_sites"/(day+".lbl")).read_bytes()
        if sha(label) != meta["label_sha256"]:
            raise ValueError("wrong TS label digest")
        n = decoder.validate_label(day, label)
        data = source.read_bytes()
        header = data[:162]
        observed = decoder.Source(day, source.stem, len(data), sha(data), sha(header))
        if observed != saved or len(data) != (n+1)*162:
            raise ValueError("wrong TS body")
        packets.append(decoder.DayPacket(observed, label, header))
        ts[day] = data
        band = ROOT/"local/lalt_flags_raw"
        labels[day] = (band/("LALT_RD_"+day+".lbl")).read_bytes()
        rd[day] = (band/("LALT_RD_"+day+".TAB")).read_bytes()
        if (sha(rd[day]) != DAYS[day].received_sha256 or len(rd[day]) != DAYS[day].received_bytes
                or sha(labels[day]) != DAYS[day].label_sha256):
            raise ValueError("RD receipt mismatch")
        h = rd[day][:162]
        if not h.endswith(b"\r\n") or not all(32 <= b <= 126 for b in h[:-2]):
            raise ValueError("RD header formatting")
    if tuple(ts) != DAY_ORDER:
        raise ValueError("day order")
    return tuple(packets), ts, rd, labels


def allowed_records(keys, ts):
    """TI is handled separately. No platform location, range or range correction passes through."""
    records = []
    for k in keys:
        i = k.row*162
        b = bytearray(162)
        for a, z in ((10,67), (102,138), (160,162)):
            b[a:z] = ts[k.day][i+a:i+z]
        records.append(decoder.Record(k.day, k.row, i, bytes(b)))
    return tuple(records)


def reduced(observations, pulses, pairs):
    it = iter(pairs)
    out = []
    for y,p in zip(observations, pulses, strict=True):
        k = y.key
        if (p["day"],p["row"]) != (k.day,k.row):
            raise ValueError("pulse identity")
        pair = None
        if k.row < DAYS[k.day].last:
            pair = next(it)
            if (pair["day"],pair["row"],pair["next_row"]) != (k.day,k.row,k.row+1):
                raise ValueError("pair identity")
        state = bool(not p["notices"] and p["pps"] == "NON" and p["start_mode"] == "NML"
                     and p["threshold"] in ("LO","HI"))
        out.append(dict(day=k.day, row=k.row, height_m=y.elevation_m, tilt_deg=y.axis_to_radial_deg,
                        issues=list(y.issues), state_verified=state, state_notices=p["notices"],
                        status_next=pair["status_ok"] if pair else None,
                        flags_next=pair["notices"] if pair else []))
    if len(out)!=154 or next(it,None) is not None:
        raise ValueError("group mismatch")
    return out


def release(args):
    entries = committed(args)
    keys = roster()
    packets, ts, rd, labels = bodies()
    claim = dict(id="E007", n=len(keys), plan_sha256=digest(LOCK), keys_sha256=decoder.KEYS_SHA256,
                 predictions_sha256=args.commitment, witness_sha256=args.witness,
                 published=args.published, utc=datetime.now(timezone.utc).isoformat())
    claim_sha = reserve(CLAIM,claim)
    save(OUT/"claim.json",encoded(claim))
    rec = decoder.Release("E007","MOON_ME_DE421",1737400,"m",decoder.KEYS_SHA256,
                          digest(LOCK),args.commitment,args.witness,claim_sha,reference_sources(),
                          tuple((k.day, k.row) for k in keys))
    observations = decoder.decode_batch(rec,keys,packets,allowed_records(keys,ts))
    pulse, pair = flags(ts,rd,labels)
    public = dict(study="E007", origin="ISAS/JAXA", source="KAGUYA (SELENE) LALT TS V2, RD V1, DARTS",
                  changes="154 preselected locations. km to radial m. Unsigned beam angle and status flags derived. No range.",
                  records=reduced(observations,pulse,pair))
    save(OUT/"observations.json",encoded(public))
    # A failed post-claim reduction remains an exposed experiment. Never auto-retry.
    rows, summary = stats(entries,public["records"])
    proof = dict(id="E007", n=154, predictions_sha256=args.commitment, claim_sha256=claim_sha,
                 freeze_sha256=digest(LOCK), witness_sha256=args.witness,
                 reference_sha256=sha(encoded(public)), summary_sha256=sha(encoded(summary)))
    save(OUT/"summary.json",encoded(summary))
    save(OUT/"release.json",encoded(proof))
    print("Score committed",sha(encoded(proof)),len(rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("published","commitment","witness"):
        cli.add_argument("--"+field,required=True)
    release(cli.parse_args())
