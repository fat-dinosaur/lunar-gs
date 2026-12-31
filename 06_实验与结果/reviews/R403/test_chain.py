"""在微型人工图上跑 60 步、序列回算与冻结控制，验证检查器能拒绝改写。"""
import synthetic as sx
import refine82_check as checker
from synthetic import io, app, K, np, torch, api, need, sys, Path, TemporaryDirectory


def exercise(folder):
    io.check_free(True)
    cams = io.backend(K)
    src = sx.example(.65)
    mask = np.zeros((2, 33, 33), bool)
    mask[:, 14:20, 14:23] = True
    target, valid = api.observations(K, np.full(mask.shape, .5), mask)
    base = sx.read(K, cams, sx.example(), valid)
    refs = app.algorithm.references(base, mask)
    origin = folder/"group"
    origin.mkdir()
    io.snapshot(api.Model(K, src), origin, "initial", cams, valid)
    first = io.unpack(origin/"initial_params.npz")
    for name in ("group", "gray", "mix"):
        dest = folder/("test_"+name)
        app.run_one(folder, dest, name, K, cams, target, valid, refs, 60)
        final = io.unpack(dest/"final_params.npz")
        checker.recheck(K, cams, valid, dest, "final", first)
        print(name, checker.trace(dest, first, final, app.job(name)[1]))
    sample = np.load(dest/"states.npy", mmap_mode="r+")
    sample[30, 0, 0] += 1
    sample.flush()
    del sample
    try:
        checker.trace(dest, first, final, "mix")
    except ValueError as exc:
        need(str(exc) == "O changed", "wrong failure")
    else:
        raise AssertionError("missed freeze corruption")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    need(root.name == "R403" and not root.exists(), "synthetic only")
    root.mkdir()
    try:
        with TemporaryDirectory(dir=root) as d:
            exercise(Path(d))
    finally:
        root.rmdir()
