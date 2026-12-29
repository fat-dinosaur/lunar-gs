"""Follow E062 IDs forward. Associate original grid roots to nearby fine endpoints only."""
from source338 import np, Bag, F, CX, CY, SHAPE, sealed, require

STATE = ("retained", "pruned", "split_intact", "split_partial", "split_extinct")
TURNS = ("no_root", "extinct", "lt5", "5to15", "ge15")


def normalize(q):
    q = q.astype(float)
    n = np.linalg.norm(q, axis=1)
    require(np.allclose(n, 1., rtol=0, atol=1e-5), "quaternion")
    return q/n[:, None]


def trace(seal, arm):
    ids, par, born, xyz, q0 = sealed(seal, arm, "init", "id parent born xyz quat")
    n = len(ids)
    require(np.array_equal(ids, np.arange(n)) and np.all(par == -1) and
            np.all(born == 0) and np.all(xyz[:, 2] > 0), "init IDs")
    uv = xyz[:, :2].astype(float)/xyz[:, 2:].astype(float)*F + [CX, CY]
    dev = abs(uv-np.rint(uv)).max()
    require(dev <= .01, "off grid")
    x, y = np.rint(uv).astype(int).T
    require(np.all((x >= 0) & (x < SHAPE[1]) & (y >= 0) & (y < SHAPE[0])), "bounds")
    grid = np.full(SHAPE, -1, dtype=int)
    grid[y, x] = ids
    require(np.array_equal(grid[y, x], ids), "duplicate centre")
    # A split replaces one live ID with two and is distinct from deletion.
    root = ids.copy()
    generation = born.copy()
    alive = np.ones(n, dtype=bool)
    splits = np.zeros(n, int)
    cuts = np.zeros(n, int)
    for step in (40, 80):
        gone, parent, children = sealed(seal, arm, "change"+str(step), "gone parent children")
        require(len(parent) == len(children) and
                np.array_equal(np.sort(children), np.arange(len(root), len(root)+len(children))),
                "fresh IDs")
        parents, count = np.unique(parent, return_counts=True)
        remove = np.r_[gone, parents]
        require(np.all(count == 2) and np.unique(remove).size == remove.size and
                np.all((remove >= 0) & (remove < len(root))) and np.all(alive[remove]), "event")
        alive[remove] = False
        np.add.at(splits, root[parents], 1)
        np.add.at(cuts, root[gone], 1)
        p = parent[np.argsort(children)]
        root = np.r_[root, root[p]]
        generation = np.r_[generation, generation[p]+1]
        par, born = np.r_[par, p], np.r_[born, np.full(len(p), step, int)]
        alive = np.r_[alive, np.ones(len(p), bool)]
    leaf, p, t, q = sealed(seal, arm, "final", "id parent born quat")
    require(np.array_equal(np.sort(leaf), np.flatnonzero(alive)) and
            np.array_equal(p, par[leaf]) and np.array_equal(t, born[leaf]), "leaf seal")
    r = root[leaf]
    g = generation[leaf]
    num = np.bincount(r, minlength=n)
    require(np.array_equal(num, 1+splits-cuts), "per-root conservation")
    angle = np.rad2deg(2*np.arccos(np.clip(abs((normalize(q0)[r]*normalize(q)).sum(axis=1)), 0., 1.)))
    turn = np.divide(np.bincount(r, weights=angle, minlength=n), num,
                     out=np.full(n, np.nan), where=num > 0)
    typ = np.where(splits == 0, np.where(cuts == 0, 0, 1),
                   np.where(num == 0, 4, np.where(cuts == 0, 2, 3)))
    return Bag(grid=grid, dev=dev, root=r, generation=g, angle=angle, turn=turn, state=typ,
               cuts=cuts, splits=splits, num=num)


def near(grid, fine, n):
    y, x = np.nonzero(fine)
    h, w = grid.shape
    links, roots, square = [], [], []
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            d2 = dx*dx+dy*dy
            if d2 > 9:
                continue
            valid = (x+dx >= 0) & (x+dx < w) & (y+dy >= 0) & (y+dy < h)
            idx = np.flatnonzero(valid)
            r = grid[y[idx]+dy, x[idx]+dx]
            keep = r >= 0
            links.append(idx[keep])
            roots.append(r[keep])
            square.append(np.full(keep.sum(), d2, int))
    link, root, dist = map(np.concatenate, (links, roots, square))
    code = np.full(len(x), 10*n, int)
    np.minimum.at(code, link, dist*n+root)
    closest = np.where(code < 10*n, code % n, -1)
    ix = np.full(fine.shape, -1, int)
    ix[y, x] = np.arange(len(x))
    a, b = ix[:, :-4], ix[:, 4:]
    keep = (a >= 0) & (b >= 0)
    return Bag(x=x, y=y, link=link, root=root, closest=closest,
               pairs=(a[keep], b[keep]), degree=np.bincount(root, minlength=n),
               assigned=np.bincount(closest[closest >= 0], minlength=n))


def distribution(x, prefix):
    if not len(x):
        return {}
    return {prefix+k:v for k, v in zip(("avg", "p50", "p90"), (x.mean(), *np.quantile(x, [.5, .9])))}


def roots(arm, t, assoc):
    for scope, m in (("crop", t.num >= 0), ("near", assoc.degree > 0), ("assigned", assoc.assigned > 0)):
        for label, mask in [("all", m)]+[(k, m & (t.state == i)) for i, k in enumerate(STATE)]:
            leaves = mask[t.root]
            row = dict(arm=arm, scope=scope, state=label, roots=int(mask.sum()),
                       links=int(assoc.degree[mask].sum()), assigned=int(assoc.assigned[mask].sum()),
                       split_roots=int((t.splits[mask] > 0).sum()), events=t.splits[mask].sum(),
                       again=int((t.splits[mask] > 1).sum()), pruned_roots=int((t.cuts[mask] > 0).sum()),
                       prunes=t.cuts[mask].sum(), extinct=int((t.num[mask] == 0).sum()),
                       leaves=leaves.sum(), max_grid_px=t.dev)
            for i in range(3):
                row["gen"+str(i)] = int((t.generation[leaves] == i).sum())
            row.update(distribution(t.angle[leaves], "leaf_"))
            row.update(distribution(t.turn[mask & (t.num > 0)], "root_"))
            yield row


def labels(t, assoc):
    r = assoc.closest
    has = r >= 0
    state = np.where(has, t.state[r], -1)
    rotation = np.select([~has, ~np.isfinite(t.turn[r]), t.turn[r] < 5, t.turn[r] < 15],
                         [0, 1, 2, 3], default=4)
    anysplit, anycut = (np.zeros(len(r), bool) for _ in range(2))
    anysplit[assoc.link[t.splits[assoc.root] > 0]] = True
    anycut[assoc.link[t.cuts[assoc.root] > 0]] = True
    return dict(split=has & (t.splits[r] > 0), cut=has & (t.cuts[r] > 0),
                extinct=has & (t.num[r] == 0), again=has & (t.splits[r] > 1),
                any_split=anysplit, any_cut=anycut, near_event=anysplit | anycut,
                rotation=rotation, state=state)
