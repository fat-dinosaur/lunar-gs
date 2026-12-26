"""Read only sealed E022 derived predictions. This reviewer cannot release data."""
import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from r63base import BASE, HERE, PROTOCOL_REV, SCHEMA, encode, fingerprint, need, pin, reference, sha
from r63gate import check_lock, install, paired_counts
from r63release import inventory


def contract():
    """Deterministic identity to pin before observing the job or the review."""
    files = ["PLAN.md","r63base.py","r63release.py","r63gate.py","review63.py"]
    return dict(reviewer="R063",schema=SCHEMA,trial="E022",source_trial="E020",reference=BASE,
                protocol_commit=PROTOCOL_REV,
                files={k:sha((HERE/k).read_bytes()) for k in files},
                eligibility="fixed_point",order="spots.csv",n=3374,windows=364,
                quantitative_domains=["common6","common"],support_unit="D5",
                declined="retain original denominator",can_approve=False)


def contract_sha256():
    return sha(encode(contract()))


def eligibility_digest(keys,eligible):
    need(type(eligible) is dict and len(keys)==len(set(keys))==3374 and
         set(keys)==eligible.keys() and all(type(k) is str and type(v) is bool
                                           for k,v in eligible.items()),"full boolean eligibility")
    return fingerprint([[k,eligible[k]] for k in keys])


def archive_guard(m):
    """Narrow the R041 container contract to the NPZ dialect of the frozen writer."""
    unpack = m.identity.unpack
    def checked(raw,ledger,spec):
        need(sha(raw)==ledger["sha256"],"unregistered NPZ")
        need(raw.startswith(b"PK\x03\x04" if spec else b"PK\x05\x06") and
             raw[-22:-18]==b"PK\x05\x06" and raw[-2:]==b"\0\0","NPZ envelope")
        with ZipFile(BytesIO(raw)) as z:
            names = [x+".npy" for x in sorted(spec)]
            need(z.namelist()==names and not z.comment,"NPZ order")
            end = 0
            for item in z.infolist():
                pos = item.header_offset
                need(pos==end and not item.flag_bits and item.compress_type==ZIP_DEFLATED and
                     not item.comment and not item.extra and item.orig_filename==item.filename,
                     "unexpected ZIP member")
                size = int.from_bytes(raw[pos+26:pos+28],"little")
                extra = int.from_bytes(raw[pos+28:pos+30],"little")
                end = pos+30+size+extra+item.compress_size
            need(end==z.start_dir,"NPZ member gap")
        return unpack(raw,ledger,spec)
    m.witness.unpack = checked


def coverage(report,stations):
    """Use recomputed point support, never the value of a supplied permission."""
    eligible = {}
    for st,row in zip(stations,report["reviews"],strict=True):
        p = st["position"]
        keys = p["point_keys"]
        need((row["key"],row["site"])==(p["key"],p["site"]),"review order")
        bits = row["bits"]
        for k in ("fixed_point","fixed","common6","common"):
            need(len(bits[k])==len(keys) and not set(bits[k])-set("01"),"support bits")
        for key,point,disk,six,ten in zip(keys,*(bits[k] for k in
                      ("fixed_point","fixed","common6","common")),strict=True):
            need(key not in eligible and ten<=six<=disk<=point and
                 (row["status"]=="ok" or point=="0"),"refusal or support order")
            eligible[key] = point=="1"
        row["point_keys"] = keys
    need(sum(eligible.values())==report["support"]["overall"]["fixed_point"]["beams"],
         "eligibility count")
    return eligible


def verify_batch(ref,pins,release,source,*,job_sha256,prediction_sha256,freeze_sha256,
                 freeze_raw,summary_raw,synthetic=False):
    """Internal worker. A fixture cannot become a production result."""
    expected = check_lock(freeze_raw,freeze_sha256,summary_raw,pins)
    install(ref,pins,expected)
    archive_guard(ref.m)
    report = ref.old.review.examine(ref.files,ref.m,source,ref.stations,pin(job_sha256),
                                    pin(prediction_sha256),synthetic=synthetic)
    eligible = coverage(report,ref.stations)
    need(list(eligible)==ref.keys,"output order")
    eligibility = expected["eligibility"]
    report.update(study="E022",trial="E022",source_trial="E020",engine="aperture_pair",
                  scope="ten" if eligibility["common"] else "six",eligibility=eligibility,
                  eligible_count=sum(eligible.values()),eligible_sha256=eligibility_digest(ref.keys,eligible),
                  eligibility_rule="fixed_point",gate_sha256=sha(summary_raw),release=release,
                  paired_counts=paired_counts(summary_raw),
                  previous_review_sha256=report.pop("verifier_sha256"),review_contract_sha256=contract_sha256(),
                  verifier_sha256=contract()["files"],limits=[
                      "仅核外部承诺和已保存的派生读数。未开原始图像、内核、激光或参照。",
                      "核准入摘要和计数，不复原抽样、配对表或审批来源。",
                      "未保存的搜索、裁剪、光度、有效性、求解过程和环境不能据此证明。",
                      "没有签收、授权、占用或评分。"])
    need(report["schema"]==SCHEMA and report["freeze_sha256"]==freeze_sha256 and
         report["status"]=="unapproved","study binding")
    return report,eligible


def verify(*,out,job_sha256,prediction_sha256,freeze_sha256,freeze_raw,summary_raw,published=None):
    """Caller must already hold the three external commitments. Pass absolute paths."""
    for value in (job_sha256,prediction_sha256,freeze_sha256):
        pin(value)
    with reference() as ref:
        pins,release = inventory(ref)
        need((HERE/"release.json").read_bytes()==encode(release),"unpublished source release")
        check_lock(freeze_raw,freeze_sha256,summary_raw,pins)
        src = ref.m.witness.Sources(Path(out),None if published is None else Path(published))
        return verify_batch(ref,pins,release,src,job_sha256=job_sha256,
                            prediction_sha256=prediction_sha256,freeze_sha256=freeze_sha256,
                            freeze_raw=freeze_raw,summary_raw=summary_raw)


def target_links(report,eligible,target,*,report_sha256,target_sha256):
    """Verify shared identities. Deliberately omit 'accepted', reserved to the controller."""
    need(sha(encode(report))==pin(report_sha256) and report["status"]=="unapproved"
         and report["schema"]==SCHEMA and report["trial"]==report["study"]=="E022"
         and report["synthetic_only"] is False and report["n"]==len(report["reviews"])==364
         and report["review_contract_sha256"]==contract_sha256(),"review pin or status")
    check_target(report,eligible,target,target_sha256)
    return dict(trial="E022",target_sha256=target_sha256,review_contract_sha256=contract_sha256(),
                report_sha256=report_sha256,windows=364)


def check_target(report,eligible,target,target_sha256):
    required = {"trial","source_trial","protocol_commit","engine","scope","freeze_sha256",
                "gate_sha256","prediction_sha256","review_contract_sha256","admission","eligible_sha256",
                "eligible_count","target_sha256","packet_set_sha256","preflight_sha256","engine_files_sha256"}
    need(type(target) is dict and set(target)==required,"target fields")
    for k in required:
        if k.endswith("_sha256"):
            pin(target[k])
    admission = target["admission"]
    need(set(admission)=={"six","ten","strict_increases","decreases","six_passed","ten_passed",
                          "paired_sha256"},"admission projection")
    pin(admission["paired_sha256"])
    for k,v in report["paired_counts"].items():
        need(encode(admission[k])==encode(v),"different admission counts")
    need(target["target_sha256"]==pin(target_sha256)==fingerprint(
         {k:v for k,v in target.items() if k!="target_sha256"}),"target pin")
    for k in ("trial","source_trial","engine","scope","freeze_sha256","gate_sha256","prediction_sha256",
              "review_contract_sha256","eligible_sha256","eligible_count"):
        need(encode(target[k])==encode(report[k]),"target binding "+k)
    need(target["protocol_commit"]==PROTOCOL_REV and target["admission"]["six_passed"] is True and
         target["admission"]["ten_passed"] is report["eligibility"]["common"],"target scope")
    keys = [k for row in report["reviews"] for k in row["point_keys"]]
    need(eligibility_digest(keys,eligible)==target["eligible_sha256"] and
         sum(eligible.values())==target["eligible_count"],"target eligibility")


def write_once(path,raw):
    with path.open("xb") as f:
        need(f.write(raw)==len(raw),"short output")


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for name in ("out","freeze","summary","published","report","eligible"):
        parser.add_argument("--"+name,type=Path,required=name in ("out","freeze","summary"))
    for name in ("job","freeze","prediction"):
        parser.add_argument("--"+name+"-sha256",required=True)
    opt = parser.parse_args()
    with reference() as ref:
        read = ref.m.witness.read_only
        need(opt.freeze.name=="E022_sources.json" and opt.summary.name=="summary.json",
             "explicit E022 release files")
        freeze_raw = read(opt.freeze,8_000_000)
        need(sha(freeze_raw)==pin(opt.freeze_sha256),"freeze pin")
        summary_raw = read(opt.summary,2_000_000)
        for p in (opt.report,opt.eligible):
            if p:
                need(ref.m.witness.plain(p).suffix==".json" and not p.exists(),"new output only")
        need(opt.report is None or opt.report!=opt.eligible,"distinct results")
    report,eligible = verify(out=opt.out,published=opt.published,job_sha256=opt.job_sha256,
                             prediction_sha256=opt.prediction_sha256,freeze_sha256=opt.freeze_sha256,
                             freeze_raw=freeze_raw,summary_raw=summary_raw)
    for path,data in ((opt.report,report),(opt.eligible,eligible)):
        if path:
            write_once(path,encode(data))
    print(encode({k:report[k] for k in ("trial","scope","n","status","totals","phase_counts",
                "eligible_sha256","eligible_count","review_contract_sha256")} |
                dict(report_sha256=sha(encode(report)))).decode())


if __name__=="__main__":
    main()
