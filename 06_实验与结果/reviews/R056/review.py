"""Read-only independent E020 consistency review. No approval, reconstruction or scoring."""
from argparse import ArgumentParser
import ast
from pathlib import Path

from declarations import WINDOW, check_sensor, rows
from frozen import GEO, HERE, IDS, OLD, SCHEMA, encode, portable, require, sha
from layout import roster


def configure(files,m,pins):
    """Keep the public identity logic, replace only the lengths of the two exact inventories."""
    i = m.identity
    i.PINS = m.witness.PINS = m.synthetic.PINS = pins
    i.PINSET = sha(encode(pins))
    fn, = [k for k in ast.parse(files[OLD+"identity.py"]).body
           if isinstance(k,ast.FunctionDef) and k.name=="check_job"]
    replacements = {72:len(pins["files"]),28:len(pins["inputs"])}
    targets = {v:[node for node in ast.walk(fn) if isinstance(node,ast.Constant) and node.value==v]
               for v in replacements}
    for previous,n in replacements.items():
        require(len(targets[previous])==2,"unexpected legacy inventory count")
        for node in targets[previous]:
            node.value = n
    exec(compile(ast.Module([fn],[]),"<R041 check_job with E020 counts>","exec"),vars(i))


def examine(files,m,source,stations,job,prediction,*,synthetic):
    """A station-independent external commitment plus the complete horizontal population."""
    i,w = m.identity,m.witness
    require(type(synthetic) is bool and type(source) is (m.synthetic.Fixture if synthetic else w.Sources),
            "source type for this review")
    require([s["position"]["key"] for s in stations]==IDS,"all E020 stations required")
    report = w.examine(source,stations,i.pin(job),i.pin(prediction))
    require(report["status"]=="unapproved" and report["n"]==364 and
            report["geometry_sha256"]=={k:sha(files[k]) for k in GEO},"unregistered geometry")
    require((report["job_audit"]["environment"]["system"]=="toy")==synthetic,
            "artificial and real declarations must remain separate")
    max_error = 0.
    for entry,window in zip(report["reviews"],rows(files[WINDOW]),strict=True):
        require(entry["site"]==window["site"],"orbit geometry order")
        raw = source.public(entry["key"]+".json")
        require(sha(raw)==entry["receipt_sha256"],"receipt changed during sensor check")
        try:
            discrepancy = check_sensor(window,i.decode(raw)["sensor"])
        except ValueError as exc:
            raise ValueError(f"sensor {entry['key']} {entry['site']}: {exc}") from exc
        entry["max_zero_projection_error_px"] = discrepancy
        max_error = max(max_error,discrepancy)
    t = report["totals"]
    require([t[k] for k in ("frames","spots","same","cross","total_nodes","array_count")]==[
            883,3374,5648,8179,975086,364*4+40*report["phase_counts"].get("mapped",0)],
            "incomplete E020 support")
    report.update(study="E020",schema=SCHEMA,synthetic_only=synthetic,
                  max_zero_projection_error_px=max_error,windows_sha256=sha(files[WINDOW]),
                  legacy_verifier_sha256=report.pop("verifier_sha256"),
                  verifier_sha256={name:sha((HERE/name).read_bytes()) for name in
                     ("PLAN.md","pins.json","release.json","frozen.py","layout.py","declarations.py",
                      "published.py","review.py","preflight.py","gate.py","connections.py","preflight.json")})
    return report


def save(m,report):
    require(report["status"]=="unapproved" and report["synthetic_only"] is False,
            "unapproved review only")
    path = m.witness.plain(HERE/"review.json")
    data = encode(report)
    if path.exists():
        require(data==m.witness.read_only(path,8_000_000),"review already differs")
    else:
        with path.open("xb") as f:
            f.write(data)


def main():
    parser = ArgumentParser(description=__doc__,allow_abbrev=False)
    folder = parser.add_mutually_exclusive_group(required=True)
    folder.add_argument("--out",type=Path)
    folder.add_argument("--stage",type=Path)
    parser.add_argument("--published",type=Path)
    parser.add_argument("--job-sha256","--job",required=True,dest="job")
    parser.add_argument("--prediction-sha256","--prediction","--expected",required=True,dest="prediction")
    parser.add_argument("--save-review",action="store_true")
    args = parser.parse_args()
    from preflight import inventory
    files,pins,audit = inventory()
    require(encode(audit)==(HERE/"preflight.json").read_bytes(),"unregistered release")
    with portable(files) as m:
        configure(files,m,pins)
        m.identity.pin(args.job)
        m.identity.pin(args.prediction)
        stations,geometry = roster(files,m)
        require(encode(geometry)==(HERE/"horizontal.json").read_bytes(),"roster changed")
        source = m.witness.Sources(args.out or args.stage/"out",args.published)
        report = examine(files,m,source,stations,args.job,args.prediction,synthetic=False)
        report["preflight_sha256"] = sha(encode(audit))
        keys = ("n","status","job_sha256","prediction_sha256","totals","status_counts",
                "max_pressure_error_m","max_zero_projection_error_px","maxima")
        print(encode({k:report[k] for k in keys}|{"support":report["support"]["overall"]}).decode())
        print("review_sha256",sha(encode(report)))
        if args.save_review:
            save(m,report)


if __name__=="__main__":
    main()
