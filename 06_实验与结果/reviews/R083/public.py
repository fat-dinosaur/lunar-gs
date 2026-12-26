"""Read only the pinned public protocol, aggregate results and sealed predictions."""
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SETTLE = ROOT / "replication/E022/settlement"
SEALED = ROOT / "replication/E022/sealed"
PINS = {
    "audit": "0dd76138e00379f9960b97473d81f85718c31f5cee3f35647a95cb867026fb31",
    "prediction": "aca14acd41a9745aae7ad39f9a9c6cb2646f9a59c422e6f284812c1cffe8c6e7",
    "protocol": "7efe2ffbcc5785b95712a94ae094f09c54fae246785adfd22ff5f6f7d707a02f",
}
TARGETS = ("gs", "prior", "stereo", "p_gs")
BASE = "traditional"
COUNT = 13


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path, pin):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "different public artifact")
    return json.loads(raw)


def sources():
    spec = read(ROOT / "protocols/E022.json", PINS["protocol"])
    manifest = read(SETTLE / "audit.json", PINS["audit"])
    require(manifest["protocol_sha256"] == PINS["protocol"] and manifest["scope"] == "ten", "protocol")
    summary, channel, horizontal = (read(SETTLE / k, manifest["files"][k]["sha256"])
                                    for k in ("summary.json", "channel.json", "horizontal.json"))
    require(summary["conclusions"] == manifest["conclusions"] and
            summary["conclusions"]["traditional"] is True and
            spec["orbits"] == channel["orbits"] == horizontal["orbits"] == summary["orbits"] and
            len(spec["orbits"]) == COUNT and horizontal["mask"] == "common", "scope")
    require(channel["order"] == ["lower", "upper"] and channel["observable"] == "same D5"
            and channel["cost_m"] == horizontal["cap_m"] == 5, "cost and order")
    return spec, manifest, summary, channel, horizontal


def _blank():
    return dict(support=Q(), count=0, original=Q(), full=0, raw=Q(), capacity=Q(),
                frames=Counter(), slots=Counter(), boxes=Counter(), circles=Counter())


def predictions(spec, manifest, summary, horizontal):
    """Quantities depending only on model differences. Never access a reference value."""
    ledger = read(SEALED / "prediction.json", PINS["prediction"])
    require(ledger["schema"] == "E022.image-only.1" and ledger["job_sha256"] == manifest["job_sha256"]
            and len(ledger["records"]) == 364, "prediction binding")
    ids = [v["receipt_sha256"] for v in ledger["records"]]
    require(sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
            == manifest["receipts_sha256"] == summary["receipts_sha256"], "receipt sequence")
    by = {name: [_blank() for _ in spec["orbits"]] for name in TARGETS}
    methods = spec["methods"]
    seen = set()
    for j, entry in enumerate(ledger["records"], 1):
        key = format(j, "03d")
        require(entry["key"] == key, "receipt index")
        row = read(SEALED / (key + ".json"), entry["receipt_sha256"])
        pos = row["binding"]["position"]
        require(pos["key"] == key and row["binding"]["methods"] == methods and
                row["binding"]["job_sha256"] == ledger["job_sha256"], "station")
        orbit = spec["orbits"].index(pos["orbit"])
        spots = {s["key"]: s for s in row["spots"]}
        for edge in row["same_edges"]:
            x, y = edge["key_a"], edge["key_b"]
            a, b = spots[x], spots[y]
            require((x, y) not in seen and a["record"] == b["record"] and a["spot"] < b["spot"],
                    "directed same-frame pair")
            seen.add((x, y))
            # Throughout this function weights are normalized WITHIN orbit.
            w = Q(COUNT, edge["inv_weight"])
            for name in TARGETS:
                d = by[name][orbit]
                d["original"] += w
                d["count"] += 1
                if not (a["common"]["disc_full"] and b["common"]["disc_full"]):
                    continue
                d["full"] += 1
                d["support"] += w
                u, v = methods.index(name), methods.index(BASE)
                left, right = a["common"]["disc_m"], b["common"]["disc_m"]
                # A broad bound on *model outputs*, for the symbolic rounding lemma.
                require(abs(left[u]) < 10**6 and abs(right[u]) < 10**6, "prediction range")
                diff = abs((Q(right[u])-Q(right[v])) - (Q(left[u])-Q(left[v])))
                d["raw"] += w*diff
                size = w*min(Q(5), diff)
                d["capacity"] += size
                d["frames"][a["record"]] += size
                d["slots"][a["spot"], b["spot"]] += w
                for radius in ("3", "6"):
                    p, q = a["pressure"][radius], b["pressure"][radius]
                    for field, flag in (("boxes", "box_full"), ("circles", "circle_full")):
                        if p[flag] and q[flag]:
                            d[field][radius] += w
    g = summary["groups"]["same_disc"]["common"]
    require(g["predicted"] == g["available"] == 4902 and g["original"] == len(seen) == 5648 and
            g["exact"]["available_mass"] == g["exact"]["prediction_mass"], "support")
    for name, tracks in by.items():
        require(all(d["original"] == 1 for d in tracks) and sum(d["full"] for d in tracks)
                == g["predicted"] and sum(d["support"] for d in tracks)
                == COUNT*Q(g["exact"]["coverage"]), "orbit mass")
        for radius in ("3", "6"):
            row = horizontal["radii"][radius]
            for field, column in (("boxes", "core"), ("circles", "circle_reference")):
                idx = horizontal["weight_fields"].index(column)
                require(sum(d[field][radius] for d in tracks) == COUNT*Q(row["weight_exact"][idx]),
                        "pressure core")
                for d, weights in zip(tracks, row["track_weights"], strict=True):
                    require(abs(float(d[field][radius]/COUNT)-weights[idx]) < 1.e-12, "support by orbit")
    return by
