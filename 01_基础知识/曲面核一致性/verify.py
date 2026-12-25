"""PT02 人工复核入口。无输入文件、无第三方库。默认逐字节比对两张冻结表。"""
import argparse
import csv
import hashlib
import io
import math
from pathlib import Path

from limits import limits
from smooth import geometry, rational_coefficients, smooth


def require(condition, label):
    if not condition:
        raise ArithmeticError(label)


def check_fields():
    # 以独立复步长对 P 及 DP 作空间微分，核对手写的 DP、D²P。
    for model in ("mixed", "general", "shear"):
        for x, y, t in ((-.37, .18, .06), (.22, -.15, -.12), (0, 0, 0)):
            step = 1e-20
            p, q, a, b, c, d, f, g = geometry(model, x, y, t)
            for state, exact in ((geometry(model, x+step*1j, y, t), (a, c, f[0], f[1], g[0], g[1])),
                                 (geometry(model, x, y+step*1j, t), (b, d, f[1], f[2], g[1], g[2]))):
                for v, s in zip(state[:6], exact, strict=True):
                    require(abs(v.imag/step-s) < 1e-12, (model, "手写空间导数"))
    return rational_coefficients()


def validate(s, l):
    require(len(s) == 96 and len(l) == 62, "表长")
    require(max(r["refinement_gap"] for r in s) < 1e-12, "连续窗和步长敏感性")
    require(max(r["refinement_gap"] for r in l) < 1e-8, "反例求积敏感性")
    for r in s:
        require(math.isfinite(r["error"]), "非有限")
        if r["sigma"] != 1/128:
            continue
        key = r["field"], r["rule"], r["kind"]
        expected = r["prediction"]
        if expected is not None:
            require(abs(r["scaled"]-expected) < 1e-3, (key, "解析系数"))
        if r["order_scale"] == 0:
            require(abs(r["error"]) < 1e-13, (key, "精确消失"))
        else:
            order = 6 if key[:2] == ("square", "B") else r["order_scale"]
            require(abs(r["observed_order"]-order) < .05, (key, "末级阶数"))
    last = {r["case"]: r for r in l}
    require(len(last) == 13, "反例数量")
    for name, r in last.items():
        require(abs(r["gap"]) < (1e-3 if name == "quadratic_B_quarter" else 1e-6), name)


def table(data):
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return output.getvalue().encode()


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--save", action="store_true", help="只用于首次另存两张尚不存在的表")
    opt = args.parse_args()
    root = Path(__file__).resolve().parent
    print("general", *check_fields(), flush=True)
    curves, cases = list(smooth()), list(limits())
    validate(curves, cases)
    results = {"smooth.csv": table(curves), "limits.csv": table(cases)}
    if opt.save:
        require(not any((root/n).exists() for n in results), "拒绝覆盖")
    for name, data in results.items():
        path = root/name
        if opt.save:
            with path.open("xb") as f:
                f.write(data)
        require(data == path.read_bytes(), "字节复算差异 "+name)
        print(name, hashlib.sha256(data).hexdigest())
