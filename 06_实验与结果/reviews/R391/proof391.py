"""Read-only pre-reference cross-check. No local reference paths."""
from pathlib import Path
import sys
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit391 import HERE, CROP, GATES, EYES, np, audit, digest, load, read, require, save


def proof(root):
    seal, zsets, layers, direct = audit(root)
    require(seal == read(HERE/"seal.json"), "prediction seal")
    folder = root/"R387"
    ledger = read(folder/"results.json")["pairs"]["nearest_repeat"]
    drift = {}
    for stage in ("initial", "final"):
        a, b = (load(folder/k/(stage+".npz")) for k in ("nearest", "repeat"))
        equal = np.ones(len(a["id"]), bool)
        for key in a:
            equal &= (a[key] == b[key]).reshape(equal.size, -1).all(axis=1)
        require(int(equal.sum()) == ledger[stage]["equal"], "equal fields")
        drift[stage] = {"same_physical": int(equal.sum())}
        for i, eye in enumerate(EYES):
            a, b = (load(folder/k/(stage+"_"+eye+".npz")) for k in ("nearest", "repeat"))
            mask = np.zeros_like(a["alpha"], dtype=bool)
            mask[CROP if not i else np.s_[34:418, 18:1905]] = True
            common = mask & (a["alpha"] >= .5) & (b["alpha"] >= .5)
            dz = abs(a["z"][common].astype(float)-b["z"][common])*1000.
            rec = ledger[stage]["eyes"][i]
            require(len(dz) == rec["both"] and (dz > .1).sum() == rec["above_0_1mm"]
                    and dz.max() == rec["max_mm"] and abs(dz.mean()-rec["mean_mm"]) < 1e-12,
                    "readback shift")
            drift[stage][eye] = dict(n=len(dz), max_mm=float(dz.max()), mean_mm=float(dz.mean()),
                                     arrays_equal={k: bool(np.array_equal(a[k], b[k])) for k in a},
                                     mass_max_gap=float(abs(a["mass"]-b["mass"]).max()))
    a, b = (load(folder/k/"history.npz") for k in ("nearest", "repeat"))
    drift["unequal_history_entries"] = {k: int((a[k] != b[k]).sum()) for k in a}
    require(sum(drift["unequal_history_entries"].values()) > 0, "same history")
    for gate in GATES:
        z = zsets[gate]
        require(np.array_equal(z["nearest0"], z["repeat0"], equal_nan=True), "restart")
        for k in direct:
            require(np.array_equal(np.isfinite(direct[k]), np.isfinite(z[k])), "missing")
    return dict(repeat=drift, direct_native={k: digest(v) for k, v in direct.items()},
                layer_size={k: int(v.sum()) for k, v in layers.items()})


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("proof391.py ROOT NEW_FILE")
    save(Path(sys.argv[2]), proof(Path(sys.argv[1])))
