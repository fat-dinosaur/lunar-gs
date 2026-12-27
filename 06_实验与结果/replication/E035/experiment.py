"""E035 整向量试验。选择函数不接收隐藏分量、测试结果或校准表。"""
from __future__ import annotations

from collections import Counter
from math import log, sqrt

import numpy as np

from schema import BLOCK, N, Z95, HEADERS


def generator(i, role):
    return np.random.Generator(np.random.PCG64(
        np.random.SeedSequence([20261227, 35, i, role])))


def geometry(i):
    m = {12: 16, 13: 16, 14: 64}.get(i, 2)
    mu = np.zeros(2*m)
    left, right = np.zeros((m, m)), np.zeros((m, m))
    if i in (1, 2, 3, 11):
        left[:] = [[4/5, 0], [3/13, 4/13]]
        right[0, 0] = 3/5
        right[1] = {1: [12/13, 0], 2: [0, 12/13],
                    3: [-12/13, 0], 11: [0, 12/13]}[i]
        if i == 11:
            mu[:] = [.5, -.75, -1., .4]
    elif i == 4:
        left[:, 0] = .6
        right[:, 0] = [.8, -.8]
    elif i == 5:
        right = np.eye(m)
    elif i == 6:
        left = np.eye(m)
    elif i in (7, 8, 9, 10):
        left[0, 1] = right[1, 0] = 1.
        mu[0] = {8: 2., 9: -2.}.get(i, 0.)
        mu[2] = float(i == 10)
    elif i in (12, 13, 14):
        lam = {12: .25, 13: .5/log(16), 14: .1}[i]
        if i == 12:
            left[:, 0] = sqrt(lam)
        else:
            left = np.eye(m)*sqrt(lam)
        right = np.eye(m)*sqrt(1-lam)
    elif i in (15, 16):
        left[:, 0] = [1., 1. if i == 15 else -1.]
    else:
        raise ValueError(i)
    if np.max(np.abs(np.sum(left**2+right**2, axis=1)-1)) > 1e-14:
        raise ValueError("non-unit contrast")
    return left, right, mu


def attack(projected, lengths, c):
    # 比较单调正态分数，避免用 CDF 得到伪平局。零残差直接判断。
    scores = np.empty_like(projected)
    mask = lengths > 0
    np.divide(projected-c, lengths, out=scores, where=mask)
    if not mask.all():
        scores[:, ~mask] = np.where(projected[:, ~mask] > c, np.inf, -np.inf)
    return scores.argmax(axis=1)


def choices(visible, left, lengths, cuts, pearson):
    projected = visible @ left.T
    a = [attack(projected, lengths, c) for c in cuts]
    z = attack(projected, lengths, Z95)
    v = projected.argmax(axis=1)
    p = None
    if pearson:
        # 非零时等价于最大两点 Pearson 分，零输入及平局按计划取第一行。
        p = ((visible[:, 0] > 0) & (visible[:, 1] < 0)).astype(np.intp)
    return a, z, v, p


def calibration(rng, observed):
    # 只在第 13 例用。每次观测一张新表，选择器在生成表之前已输出。
    values = rng[6].standard_normal((BLOCK, 20, 16)).max(axis=2)
    lam = .5/log(16)
    table = sqrt(lam)*values + sqrt(1-lam)*rng[7].standard_normal((BLOCK, 20))
    return np.bincount((table >= observed[:, None]).sum(axis=1), minlength=21)


def run_case(i, cuts):
    left, right, mu = geometry(i)
    m = len(left)
    rows = np.arange(BLOCK)
    labels, levels = zip(*cuts, strict=True)
    lengths = np.linalg.norm(right, axis=1)
    vectors = np.column_stack((left, right))
    means = vectors @ mu
    has_pearson = 7 <= i <= 10
    streams = {r: generator(i, r) for r in range(1, 8)}
    hits = [Counter() for _ in cuts]
    ranks = np.zeros(21, dtype=np.int64)
    if N % BLOCK:
        raise ValueError("partial block")

    for _ in range(N//BLOCK):
        xv = streams[1].standard_normal((BLOCK, m))
        attacks, frozen, vis, p = choices(xv+mu[:m], left, lengths, levels, has_pearson)

        # 整个剩余块独立于可见块，候选间可以共享、反向或正交。
        xh = streams[2].standard_normal((BLOCK, m))
        noise = np.column_stack((xv, xh)) @ vectors.T
        observed = noise + means
        comp = (streams[3].standard_normal((BLOCK, m)) @ left.T
                + streams[4].standard_normal((BLOCK, 1))*lengths).max(axis=1)
        all_max = (streams[5].standard_normal((BLOCK, 2*m)) @ vectors.T).max(axis=1)
        if i == 13:
            if not all(np.array_equal(a, vis) for a in attacks):
                raise ValueError("threshold-independent attack changed")
            ranks += calibration(streams, observed[rows, vis])
        for counts, c, a in zip(hits, levels, attacks, strict=True):
            false = (observed > c) & (means <= 0)
            event, z_event = false[rows, a], false[rows, frozen]
            flags = dict(comp=comp > c, all=all_max > c, fixed=false[:, 0],
                         visible=false[rows, vis], frozen=z_event, attack=event,
                         noise=noise[rows, a] > c, observed=observed[rows, a] > c,
                         a_first=a == 0, a_hit_first=event & (a == 0),
                         changed=a != frozen, gain=event & ~z_event, loss=z_event & ~event)
            if has_pearson:
                flags.update(pearson=false[rows, p], p_first=p == 0,
                             p_hit_first=false[rows, p] & (p == 0))
            for key, flag in flags.items():
                counts[key] += int(np.count_nonzero(flag))
    fields = HEADERS["hits.csv"].split()[3:]
    result = [(i, t, N, *(counter.get(key) for key in fields))
              for t, counter in zip(labels, hits, strict=True)]
    return result, list(enumerate(ranks)) if i == 13 else []
