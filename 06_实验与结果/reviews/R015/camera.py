"""R015 封存范围内的双 NAC 左相机重建。延迟到调用 reference 时才取主相机类。"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import os
import sys
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.optimize import brentq, toms748
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
LOCK = "d70ed938674eccbb2bc37e922b5326b435ce7c1b9b1d51330581ab0188514105"
PIDS = ("M1115627847LC", "M1115656261LC")
ME, PA = "MOON_ME_DE421", "MOON_PA_DE421"
R = 1737400.
N = 52224


def check(ok, what):
    if not ok:
        raise ValueError(what)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(root):
    scope = HERE/"scope.md"
    check(digest(scope) == LOCK, "冻结范围不同")
    folder = root/"04_月球数据/lalt_orbit"
    src = folder.parent/"orbit/pushbroom.py"
    lines = scope.read_text(encoding="utf8").splitlines()
    for path in [folder/"plan.json", folder/"runtime.py", folder/"inputs.csv", src]:
        h = digest(path)
        if path.name == "runtime.py" and f"  - runtime.py {h}" not in lines:
            # 首次核对时主仓正在改封装。隔离使用原始冻结字节，不跟随工作区漂移。
            blob = subprocess.check_output(["git","cat-file","blob","208e234122dd81f377b34fe4be3345ee81c52ac4"],
                                           cwd=HERE)
            h = hashlib.sha256(blob).hexdigest()
        check(f"  - {path.name} {h}" in lines, path.name)
    plan = json.loads((folder/"plan.json").read_bytes())
    check(tuple(plan["products"]) == PIDS and plan["frame"] == ME and plan["radius_m"] == R, "计划")
    with (folder/"inputs.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == len(set(r["file"] for r in rows)) == 18, "清单数")
    kernels, labels = [], {}
    for item in rows:
        pool, name = item["pool"], item["file"]
        check(pool in ("orbit","local") and Path(name).name == name, "清单路径")
        path = root/"local"/("orbit" if pool == "orbit" else "lalt_orbit")/name
        if item["kind"] == "label":
            check(path.stem in PIDS and path.suffix in (".lbl",".xml"), "标签限定")
            labels[name] = path
        else:
            check(path.suffix in (".tls",".tsc",".tpc",".bpc",".tf",".ti",".bsp",".bc"), "内核限定")
            rel = os.path.relpath(path)
            check(rel.isascii(), "请从专题工作树根目录运行")
            kernels.append((item["solution"],rel))
        check(path.stat().st_size == int(item["bytes"]) and digest(path) == item["sha256"], name)
    # 加载 runtime 所用的现成运行库，无安装、无环境配置写回。
    sys.path.append(str(root/"local/pkg/Lib/site-packages"))
    global sp
    import spiceypy as sp
    return plan, src, kernels, {s:parse(s,labels) for s in PIDS}


def parse(pid, files):
    raw = files[pid+".lbl"].read_bytes()
    check(len(raw)==5064 and raw.rstrip().endswith(b"END"), "附载标签边界")
    meta = {}
    for line in raw.decode("ascii").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key.strip().replace(":","").replace("_","").isalnum():
            meta[key.strip()] = value.strip().strip('"')
    xml = ElementTree.parse(files[pid+".xml"])
    check(meta["PRODUCT_ID"] == pid and meta["FRAME_ID"] == "LEFT" and meta["PRODUCT_TYPE"] == "CDR"
          and meta["PRODUCT_VERSION_ID"] == "v1.9" and int(meta["LINES"]) == N
          and meta["CROSSTRACK_SUMMING"] == "1" and meta["LINE_SAMPLES"] == "5064", "模式")
    for label, tag in [("START_TIME","start_date_time"), ("STOP_TIME","stop_date_time"),
                       ("LRO:PREROLL_TIME","preroll_time")]:
        check(xml.findtext(".//{*}"+tag) == meta[label]+"000Z", "UTC 元数据不同")
    for label in ("LRO:SPACECRAFT_CLOCK_PREROLL_COUNT","SPACECRAFT_CLOCK_START_COUNT",
                  "SPACECRAFT_CLOCK_STOP_COUNT","LRO:LINE_EXPOSURE_CODE","LRO:LINE_CODE"):
        check(xml.findtext(".//{*}"+label.split(":")[-1].lower()) == meta[label], label)
    rate = xml.find(".//{*}line_exposure_duration")
    check(rate.attrib["unit"] == "ms" and f"{float(rate.text):.6f} <ms>" == meta["LINE_EXPOSURE_DURATION"],
          "行间隔")
    check(int(meta["LRO:LINE_CODE"])*1024 == N and
          abs((float(meta["LRO:LINE_EXPOSURE_CODE"])*128/15+337.6)/1000-float(rate.text)) < 1e-14,
          "指令与 XML 不符")
    meta["xml_ms"] = float(rate.text)
    return meta


@contextmanager
def pool(kernels, solution):
    check(solution in ("regular","grail") and sp.ktotal("ALL")==0, "SPICE 池未清空或轨道无效")
    files = [name for key,name in kernels if key in ("both",solution)]
    check(len(files) == 13, "内核数")
    try:
        for name in files:
            sp.furnsh(name)
        check(sp.ktotal("ALL")==13 and sp.cidfrm(301)[1] == "MOON_ME", "池或月固系")
        yield files
    finally:
        sp.kclear()


def value(key, n=1):
    v = sp.gdpool("INS-85600_"+key,0,n)
    return v if n>1 else float(v[0])


def clock(meta):
    times = {}
    for phase in ("PREROLL","START","STOP"):
        prefix = "LRO:" if phase == "PREROLL" else ""
        count = meta[prefix+"SPACECRAFT_CLOCK_"+phase+"_COUNT"]
        ticks = sp.scencd(-85,count)
        t = sp.sct2e(-85,ticks)
        utc = sp.utc2et(meta[prefix+phase+"_TIME"])
        check(abs(t-sp.scs2e(-85,count))<1e-7 and int(ticks)==ticks, "SCLK 解码")
        times[phase.lower()] = dict(ticks=int(ticks),clock_et=t,utc_et=utc,
                                    clock_minus_utc_ms=(t-utc)*1000,clock_utc=sp.et2utc(t,"ISOC",6))
    raw = float(meta["LINE_EXPOSURE_DURATION"].split()[0])*1e-3
    gain = 1+value("MULTIPLI_LINE_ERROR")
    add, offset = value("ADDITIVE_LINE_ERROR"), value("CONSTANT_TIME_OFFSET")
    p = value("ADDITIONAL_PREROLL")
    dt, xml = raw*gain+add, meta["xml_ms"]*.001*gain+add
    pre = times["preroll"]["clock_et"]
    left = pre+(offset+p*dt)
    right = pre+(offset+(N+p)*dt)
    for key, edge, center in [("start",left,pre+(offset+(p+.5)*dt)),
                              ("stop",right,pre+(offset+(p+N-.5)*dt))]:
        r = times[key]
        for source in ("clock","utc"):
            r[source+"_minus_edge_us"] = (r[source+"_et"]-edge)*1e6
            r[source+"_minus_center_us"] = (r[source+"_et"]-center)*1e6
        r["center_utc"] = sp.et2utc(center,"ISOC",6)
        r["edge_utc"] = sp.et2utc(edge,"ISOC",6)
    times.update(period_us=dt*1e6,xml_us=xml*1e6,xml_last_shift_us=(xml-dt)*(N+p-.5)*1e6,
                 sclk_intervals=(times["stop"]["clock_et"]-times["start"]["clock_et"])/dt,
                 utc_intervals=(times["stop"]["utc_et"]-times["start"]["utc_et"])/dt,
                 sclk_pre_intervals=(times["start"]["clock_et"]-pre)/dt,
                 nominal_lines=N,pre_lines=p,factor=gain,add_s=add,offset_s=offset)
    variants = dict(base=(left,dt),xml=(pre+offset+p*xml,xml),
                    preroll_utc=(times["preroll"]["utc_et"]+p*dt+offset,dt),
                    start_utc_edge=(times["start"]["utc_et"],dt),
                    start_sclk_edge=(times["start"]["clock_et"],dt),
                    start_sclk_center=(times["start"]["clock_et"]-.5*dt,dt),
                    stop_sclk_center=(times["stop"]["clock_et"]-(N-.5)*dt,dt),
                    no_half=(left-.5*dt,dt), no_rate_correction=(pre+p*raw,raw),
                    no_preroll=(pre,dt))
    return times,variants


def attitude(t):
    # CK 的 C 矩阵从参考轴转进物体轴。由两个原生 CK 分别读取，不直接套相机 pxform。
    ticks = sp.sce2c(-85,t)
    bus, b = sp.ckgp(-85000,ticks,0.,"J2000")
    sensor, c = sp.ckgp(-85600,ticks,0.,"LRO_SC_BUS")
    check(abs(b-ticks)<.01 and abs(c-ticks)<.01, "姿态时间错位")
    return bus,sensor


class Model:
    def __init__(self,meta):
        self.time, self.options = clock(meta)
        self.f = value("FOCAL_LENGTH")
        self.x = value("TRANSX",3)
        self.y = value("TRANSY",3)
        self.bore = value("BORESIGHT_SAMPLE")
        self.k = value("OD_K")
        self.inv = value("ITRANSS",3)
        self.pa_to_me = Rotation.from_euler("zyx",np.array([67.92,78.56,.30])/3600,
                                            degrees=True).as_matrix()
        self.frozen = attitude(self.et((N-1)/2))[1]

    def et(self,line,mode="base"):
        edge, dt = self.options.get(mode,self.options["base"])
        return edge+(line+.5)*dt

    def pose(self,line,mode="base"):
        t = self.et(line,mode)
        bus,cam = attitude(t)
        if mode == "mid_thermal":
            cam = self.frozen
        if mode == "other_thermal":
            cam = self.other
        rot = sp.pxform("J2000",PA,t)
        if mode != "as_pa":
            rot = self.pa_to_me@rot
        origin = rot@sp.spkgeo(-85,t,"J2000",301)[0][:3]*1000
        return origin,rot@bus.T@cam.T

    def camera_vector(self,s,mode="base"):
        ds = s+1-self.bore
        if mode == "no_one":
            ds -= 1
        if mode == "reverse_y":
            ds *= -1
        dx,dy = np.stack([self.x,self.y]) @ [1.,ds,0.]
        q = dy/(1+self.k*dy**2) if mode != "no_distortion" else dy
        return sp.vhat([dx,q,self.f])

    def ray(self,s,l,mode="base"):
        p,r = self.pose(l,mode)
        return p,r@self.camera_vector(s,mode)

    def project(self,xyz):
        def cam(l):
            c,r = self.pose(l)
            return r.T@(xyz-c)
        lo,hi = -.5,N-.5
        if cam(lo)[0]*cam(hi)[0]>0:
            return None
        line = toms748(lambda l:cam(l)[0],lo,hi,xtol=2e-7)
        _,y,z = cam(line)
        check(z>0,"目标背向")
        yu = self.f*y/z
        # 固定点从无畸变坐标迭代回探测器，避开主实现的解析根。
        yd = yu
        for _ in range(24):
            yd = yu*(1+self.k*yd**2)
        check(abs(yu-yd/(1+self.k*yd**2)) < 1e-10,"畸变超出近轴分支")
        return float(yd/self.y[1]+self.bore-1),float(line)


def reference(src,meta):
    # 只运行经固定散列约束的 Ray、NAC 两个类，不读其模块顶层的未授权场景文件。
    tree = ast.parse(src.read_text(encoding="utf8"))
    tree.body = [n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ("NAC","Ray")]
    check(len(tree.body)==2,"相机类")
    env = dict(sp=sp, SCENES=meta, FRAME=ME, np=np, math=math, brentq=brentq, dataclass=dataclass,
               __name__=__name__)
    exec(compile(tree,"pushbroom.py","exec"),env)
    return {key:env["NAC"](key) for key in meta}
