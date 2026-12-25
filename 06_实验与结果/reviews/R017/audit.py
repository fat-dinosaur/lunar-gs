"""复算 R017 全部表格。bootstrap.py 的预测必须已先封存。"""
import argparse
import hashlib
from pathlib import Path

import sources as s
import evaluate
import cases
import motion


def artifacts(root):
    records=evaluate.header(s.init())
    counter=dict(near_periodic=cases.twins(),peak=cases.winners(),mask=cases.masks())
    for k in ("whole_axis","intensity_axis"):
        r=counter["near_periodic"][k]
        s.check(r["gap"]>1.9 and r["status"]=="ok","未重现竞争峰反例")
    files={"examples.json":s.encode(counter),"time.csv":s.table(motion.constructed())}
    info=[]
    tables={k:[] for k in ("scores","spots","motion","worst","fold")}
    with s.cameras(root) as (cams,other):
        for n in (1,2,3):
            views,truth,c,rows,item=evaluate.dev(root,n,cams,records[str(n)])
            info.append(item)
            tables["scores"].extend(rows)
            samples,errors=motion.audit(n,views,other,c,truth)
            tables["spots"].extend(samples)
            tables["motion"].extend(errors)
            tables["worst"].append(motion.direct_at_worst(n,views,other,errors))
            tables["fold"].extend(motion.fold(n,views))
            print("已复查人工包",n,flush=True)
    files["dev.json"]=s.encode(info)
    for name,rows in tables.items():
        files[name+".csv"]=s.table(rows)
    s.check(len(tables["motion"])==1170 and len(tables["spots"])==18,"计数")
    files["seal.json"]=s.encode(dict(
        candidate_sha256=evaluate.SEAL,truth=evaluate.TRUTH,
        source={n:s.digest(s.HERE/n) for n in ("audit.py","motion.py","cases.py","evaluate.py")},
        outputs={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}))
    return files


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--write",action="store_true",help="只在空输出目录初次写入")
    args=parser.parse_args()
    data=artifacts(args.root.resolve())
    if args.write:
        s.check(not any((s.HERE/name).exists() for name in data),"拒绝覆盖")
    for name,b in data.items():
        s.save(name,b,args.write)
    print("R017 复算通过",s.digest(s.HERE/"seal.json"))


if __name__=="__main__":
    main()
