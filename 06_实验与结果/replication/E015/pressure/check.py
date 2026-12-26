"""E015 extended phase study. Integrity, reaggregation and analytic checks."""
import csv
import io
import sys
import json
from pathlib import Path
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parents[3]/"05_算法代码"/"positive_splat"
sys.path[:0]=[str(SOURCE),str(HERE.parents[1])]
from tabular import restore,check
from study import write_csv,report,sha
from endpoints import sweep,obstructions
from pressure_grid import group


def run():
    pin=HERE/"receipt.json"
    check(sha(pin)=="3fa8242658ca35b441370042a20b7ca904d5ff93388e860813df98dbd33dcd50","pin")
    info=json.loads(pin.read_bytes())
    for name,expected in info["sources"].items():
        check(sha(SOURCE/name)==expected,name)
    check(sha(HERE/"raw_tables/tables.json")==info["errors_archive"],"table directory")
    hashes=info["outputs"]
    contents=restore(HERE/"raw_tables",{"errors.csv":hashes["errors.csv"]})["errors.csv"]
    rows=list(csv.DictReader(io.StringIO(contents.decode("ascii"))))
    check(len(rows)==info["rows"]==31104 and not any(x["failure"] for x in rows),"failed trials")
    summary,tail=group(rows)
    check(len(summary)==info["counts"] and len(tail)==info["tails"],"wrong summary")
    with TemporaryDirectory() as raw:
        tmp=Path(raw)
        write_csv(tmp/"grid.csv",summary)
        write_csv(tmp/"tail.csv",tail)
        write_csv(tmp/"phase.csv",sweep())
        report(tmp/"limits.json",obstructions())
        for name,h in hashes.items():
            if name!="errors.csv":
                check(sha(HERE/name)==h==sha(tmp/name),name)
    print("verified 31104 rows, all summaries, 22 phases and exact support limits")


if __name__=="__main__":
    run()
