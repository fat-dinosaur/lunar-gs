"""Input gate and reconstruction of the four certified graphs."""
from noisy import FILES, S, END, RAW, read, require, certify, F
from branches import Endpoint


def compare(interval, printed):
    require(F(printed[0]) <= F(interval[0]) <= F(interval[1]) <= F(printed[1]), "published interval")


def tables():
    data, digest = {}, {}
    for name in FILES:
        data[name], digest[name] = read(name)
    base = {0: "0", RAW//2**10: "2^-10", RAW//2**28: "2^-28"}
    points = {}
    for key, table in data["envelope"].items():
        m = int(key[0])
        h = int(key.endswith("edge"))
        require(key == str(m)+("/edge" if h else "/frame") and m in (4, 8), "family")
        curve = []
        for row in table["knots"]:
            raw, k, *rest = row
            require(type(k) is int and 0 <= k < m-h and len(rest) == 4, "branch")
            eps = int(raw)
            if eps in base:
                tag = key+"/"+base[eps]
                r = data["roots"].pop(tag)
                claim = data["results"].pop(tag)
                require(k == claim["k"], "branch conflict")
            else:
                kk, r = data["extra"][key].pop(raw)
                require(k == kk, "extra branch")
                claim = None
            require(len(r) == m and all(type(i) is int for i in r), "root dimension")
            node = Endpoint(eps*(S//RAW), tuple(v*(S//RAW) for v in r))
            curve.append((k, node, claim))
        require(curve[0][1].e == 0 and curve[-1][1].e == END and
                all(x[1].e < y[1].e for x, y in zip(curve, curve[1:])), "coverage")
        points[key] = curve
    require(not any(data["extra"].values()) and not data["roots"] and not data["results"]
            and len(points) == 4 and sum(map(len, points.values())) == 52, "incomplete input")
    return points, data["envelope"], digest


def validate(curve, h, table):
    report = []
    for (k, point, main), row in zip(curve, table["knots"], strict=True):
        result = certify(point.c, point.e, h, k)
        compare(result["value"], row[2:4])
        compare(result["slope"], row[4:6])
        if main:
            for field in ("value", "slope"):
                compare(result[field], main[field])
            for field in ("magnitudes", "constraints", "dual"):
                for v, w in zip(result[field], main[field], strict=True):
                    compare(v, w)
        report.append(dict(k=k, units=point.e, **result))
    return report
