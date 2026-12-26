"""按 protocol.md 固定划区。只用 NumPy 与 observations.csv，离线重放校正与外推。"""
import argparse
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parents[2]/"local"/"registration"/"results"
WEST, EAST, BUFFER, NEAR = 2048, 3328, 64, 8


def load(src):
    with src.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = {}
    for row in rows:
        key = (row["cohort"], row["target"])
        groups.setdefault(key, []).append(row)
    return groups


def dump(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: round(float(v), 6) if isinstance(v, (float, np.floating)) else v
                        for k, v in row.items()})


def columns(rows, *keys):
    return np.array([[float(row[k]) for k in keys] for row in rows])


def norm(delta):
    return np.linalg.norm(delta, axis=-1)


def masks(x, fold):
    """返回训练候选、测试索引。训练侧留 64 列缓冲，分区依据只取第一幅源影像原列。"""
    if fold == "WE":
        return (x >= WEST+BUFFER) & (x < EAST-BUFFER), (x < WEST) | (x >= EAST)
    if fold == "W":
        return x >= WEST+BUFFER, x < WEST
    if fold == "E":
        return x < EAST-BUFFER, x >= EAST
    if fold == "M":
        return (x < WEST-BUFFER) | (x >= EAST+BUFFER), (x >= WEST) & (x < EAST)
    raise ValueError(fold)


def rows_for_fit(eligible, test, priority, near):
    """用原坐标判重。目标的测试残差与校正结果不用于选择训练点。"""
    keep = []
    for i in priority:
        if eligible[i] and not near[i, test].any() and not near[i, keep].any():
            keep.append(i)
    train = np.array(sorted(keep), dtype=int)
    if not len(train) or test[train].any() or near[train][:, test].any():
        raise ValueError("训练区为空或与测试区有重复特征")
    return train


def correction(pred_train, obs_train):
    """只在本折训练数据估计参数。不传入任何要评分的观测。"""
    delta = obs_train - pred_train
    translation = np.median(delta, axis=0)
    center, spread = pred_train.mean(axis=0), pred_train.std(axis=0)
    coef, cond = None, None
    if len(delta) >= 9 and min(spread) > 0:
        design = np.column_stack((np.ones(len(delta)), (pred_train-center)/spread))
        cond = np.linalg.cond(design)
        if np.linalg.matrix_rank(design) == 3 and cond <= 15:
            coef = np.linalg.lstsq(design, delta, rcond=None)[0]
            coef[1:] /= spread[:, None]
    return translation, center, coef, cond


def errors(y, shift):
    return norm(y-shift)


def score(series):
    return dict(p50=np.percentile(series, 50), p90=np.percentile(series, 90),
                maximum=max(series), within1=int(np.count_nonzero(series <= 1)))


def overlap(rows, base):
    # 同一目标的源匹配对是否与四视图重合。两组都用 CDR 原图坐标。
    names = ("sample0", "line0", "sample1", "line1", "obs_s", "obs_l")
    xy, ref = (columns(r, *names).reshape(len(r), 3, 2) for r in (rows, base))
    same = norm(xy[:, None]-ref[None, :]).max(axis=2)
    return (same < .01).any(axis=1)


def evaluate(groups):
    metrics, parameters, points, audits = [], [], [], []
    for (cohort, target), rows in groups.items():
        group = dict(cohort=cohort, target=target)
        ids, edges, direct = columns(rows, "track", "edges", "has01").T.astype(int)
        if len(set(ids)) != len(rows):
            raise ValueError("重复轨迹编号")
        gap = columns(rows, "gap_m").ravel()
        xy = columns(rows, "sample0", "line0", "sample1", "line1", "obs_s", "obs_l")
        xy = xy.reshape(len(rows), 3, 2)
        x = xy[:, 0, 0]
        region = np.where(x < WEST, "W", np.where(x < EAST, "M", "E"))
        obs = xy[:, 2, :]
        pred = columns(rows, "pred_s", "pred_l")
        if not np.isfinite(np.column_stack((xy.reshape(len(rows), 6), pred, gap))).all():
            raise ValueError("坐标有缺值")
        delta = obs-pred
        shared = overlap(rows, groups["four", target])
        # 同一景中任一原始位置重合，视作不能横跨训练/测试的同一邻域。
        nearest = norm(xy[:, None]-xy[None, :]).min(axis=2)
        np.fill_diagonal(nearest, np.inf)
        near = nearest < NEAR
        same_pixel = (np.rint(xy[:, None]) == np.rint(xy[None, :])).all(axis=3).any(axis=2)
        repeated = int(np.triu(same_pixel, 1).sum())
        if repeated:
            raise ValueError("同组含相同像元重复观测，先回查上游去重")
        audits.append(dict(**group, n=len(rows), repeated_pixel_pairs=repeated,
                           near_pairs=int(np.triu(near, 1).sum()), shared_four=int(shared.sum()),
                           without01=int((direct == 0).sum()), gap_over1=int((gap > 1).sum()),
                           min_sample=min(x), max_sample=max(x), min_line=xy[:, 0, 1].min(),
                           max_line=xy[:, 0, 1].max()))
        priority = np.lexsort((ids, gap, -edges))
        per_track = {}
        for fold in ("WE", "W", "M", "E"):
            eligible, test = masks(x, fold)
            train = rows_for_fit(eligible, test, priority, near)
            strict = rows_for_fit(eligible & (direct == 1) & (gap <= 1), test, priority, near)
            if len(train) < 3 or len(strict) < 3:
                raise ValueError("训练区有效点不足")
            shift, center, coef, cond = correction(pred[train], obs[train])
            strict_shift = correction(pred[strict], obs[strict])[0]
            leave = np.array([np.median(delta[train[train != k]], axis=0) for k in train])
            loo_errors = norm(delta[None, test, :] - leave[:, None, :])
            p90s = np.percentile(loo_errors, 90, axis=1)
            error = {"raw": norm(delta), "shift": errors(delta, shift), "strict": errors(delta, strict_shift)}
            if coef is not None:
                error["affine"] = errors(delta, coef[0]+(pred-center) @ coef[1:])
            # 每折记录训练编号。W、M、E 的单独估计不用于主检验 WE。
            params = dict(**group, fold=fold, n_train=len(train), n_strict=len(strict),
                          n_guard=int((~eligible & ~test).sum()), n_near=int(eligible.sum()-len(train)),
                          n_test=int(test.sum()), min_train_sample=min(x[train]),
                          max_train_sample=max(x[train]), train_to_test_min_px=nearest[train][:, test].min(),
                          shift_s=shift[0], shift_l=shift[1], strict_s=strict_shift[0], strict_l=strict_shift[1],
                          loo_change_max=norm(leave-shift).max(), loo_p90_min=min(p90s), loo_p90_max=max(p90s),
                          affine_cond=cond, affine_available=int(coef is not None),
                          train_ids="|".join(map(str, ids[train])),
                          strict_ids="|".join(map(str, ids[strict])))
            parameters.append(params)
            for subset in (["WE", "W", "E"] if fold == "WE" else [fold]):
                which = test if subset == fold else test & (region == subset)
                if not which.any():
                    raise ValueError("空白测试区")
                for model, err in error.items():
                    metrics.append(dict(**group, fold=fold, area=subset, model=model,
                                        n=int(which.sum()), **score(err[which])))
            # 后验敏感性检查。保留原有估计，只另列与四景组不重合的三景测试轨迹。
            if fold == "WE" and cohort == "triangle":
                which = test & ~shared
                if which.any():
                    for model in ("raw", "shift"):
                        metrics.append(dict(**group, fold=fold, area="WE_extra", model=model,
                                            n=int(which.sum()), **score(error[model][which])))
            for i in np.flatnonzero(test):
                per_track.setdefault(i, dict(**group, track=ids[i], region=region[i], edges=edges[i],
                                            has01=direct[i], shared_four=int(shared[i]),
                                            near8=int(near[i].any()), gap_m=gap[i], raw=error["raw"][i],
                                            end_shift=None, end_strict=None, end_affine=None,
                                            block_shift=None, block_affine=None))
                key = "end" if fold == "WE" else "block"
                per_track[i][key+"_shift"] = error["shift"][i]
                if coef is not None:
                    per_track[i][key+"_affine"] = error["affine"][i]
                if fold == "WE":
                    per_track[i]["end_strict"] = error["strict"][i]
        if len(per_track) != len(rows):
            raise ValueError("交叉检验漏点")
        points.extend(per_track[i] for i in sorted(per_track))
        for field in ("raw", "block_shift", "block_affine"):
            vals = [p[field] for p in per_track.values()]
            if None not in vals:
                metrics.append(dict(**group, fold="CV", area="WME", model=field.removeprefix("block_"),
                                    n=len(vals), **score(np.array(vals))))
    return {"metrics": metrics, "fits": parameters, "points": points, "audit": audits}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE/"observations.csv")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name, table in evaluate(load(args.input)).items():
        dump(args.out/(name+".csv"), table)


if __name__ == "__main__":
    main()
