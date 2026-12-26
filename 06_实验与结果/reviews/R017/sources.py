"""限定版本化五个模块，禁用现场地块入口，只给人工影像和 R015 封存相机。"""
import ast
import csv
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType, SimpleNamespace

for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
REV="34017c702be3cf00c471f7778acfb88a093e17c7"
MODS=("geometry","sweep","directions","dense","strips")
R15=HERE.with_name("R015")
IMAGES=("6aefb60be1dca03e63bf70a111ee58c55bba93dee1cd04924570881f85be6483",
        "5ceada377dcf9af946d8930986cd33957203ce1fe6c83f98550c0596a086eb0c",
        "a9b26f656631af7b84c5de1bbb75ca080c0596d48b99a6f8c5f3ed6dfa417b10")


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


check(digest(R15/"camera.py")=="f3a51a7983430f367914c8037d92caf12dff6250136f40737c19956b25686f3f",
      "不符 R015")
sys.path.append(str(R15))
import camera as cam


def encode(d):
    def convert(v):
        if isinstance(v,np.generic):
            return v.item()
        raise TypeError(type(v))
    return (json.dumps(d,ensure_ascii=False,sort_keys=True,allow_nan=False,
                       default=convert,indent=2)+"\n").encode()


def table(rows):
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k:format(v,".12g") if isinstance(v,float) else v for k,v in row.items()})
    return out.getvalue().encode()


def save(name,blob,new):
    p=HERE/name
    if new:
        with p.open("xb") as f:
            f.write(blob)
    check(p.read_bytes()==blob,name+" 复算差异")


def code(path):
    return subprocess.check_output(["git","show",REV+":"+path],cwd=HERE)


def init():
    # 只从已授权 runtime 取纯几何函数，避免加载采集器或枚举站点。
    orbit=SimpleNamespace(R=cam.R,PIDS=cam.PIDS)
    text=code("04_月球数据/lalt_orbit/runtime.py")
    tree=ast.parse(text)
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ("world","esu")]
    env=dict(np=np,R=cam.R,check=check)
    exec(compile(tree,"runtime.py","exec"),env)
    orbit.world,orbit.esu=env["world"],env["esu"]
    data={}
    for key in MODS:
        text=code("05_算法代码/wide_stereo/"+key+".py")
        data[key]=hashlib.sha256(text).hexdigest()
        tree=ast.parse(text)
        if key=="geometry":
            tree.body=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))
                       and n.name in ("Grid","Lines","build")]
        if key=="dense":
            tree.body=[n for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name!="refine_bundle"]
        check(key not in sys.modules,"模块已加载 "+key)
        mod=ModuleType(key)
        sys.modules[key]=mod
        mod.__dict__.update(np=np,orbit=orbit)
        exec(compile(tree,key+".py","exec"),mod.__dict__)
    return data


@contextmanager
def cameras(root):
    _,src,kernels,labels=cam.inventory(root)
    with cam.pool(kernels,"grail"):
        ref=cam.reference(src,labels)
        other=[cam.Model(labels[k]) for k in cam.PIDS]
        yield ref,other


def sample(root,num):
    import strips
    check(num in (1,2,3),"非开发数据")
    p=root/"local/lalt_sim/dev"/str(num)/"image.npz"
    check(digest(p)==IMAGES[num-1],"人工影像变动")
    return strips.artificial(p)


def fields(bundle):
    return {k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
            for k,v in bundle.items()}
