"""只用三组人工影像生成候选和稠密结果摘要，默认只读验证。"""
import argparse
from pathlib import Path
import sources as s


def candidates(root):
    import geometry, sweep, directions, dense
    result={}
    with s.cameras(root) as (cams,_):
        for n in (1,2,3):
            lon,lat,images=s.sample(root,n)
            v=geometry.build(cams,lon,lat)
            print("dev",n,"搜索",flush=True)
            item=result[str(n)]={"intensity":sweep.search(v,images),
                                 "balanced":directions.search(v,images)}
            if item["balanced"]["refined"]:
                q=item["balanced"]["refined"][0]
                try:
                    item["dense"]=s.fields(dense.initial(v,images,q["height_m"],q["bias_px"]))
                except ValueError as e:
                    item["failure"]=str(e)
            print(n,[(k,item[k]["status"],item[k]["refined"][:1]) for k in ("intensity","balanced")],
                  item.get("failure","完成"),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    inputs=dict(revision=s.REV,images=s.IMAGES,modules=s.init(),
                code={n:s.digest(s.HERE/n) for n in ("bootstrap.py","sources.py","design.md")})
    data=s.encode(dict(inputs=inputs,dev=candidates(args.root.resolve())))
    s.save("candidates.json",data,args.write)
    print("候选核对通过",s.digest(s.HERE/"candidates.json"))


if __name__=="__main__":
    main()
