"""Streaming (depth,id) sweeps. Uses only the checked geometry/event primitives of tile80."""
from dataclasses import dataclass
import numpy as np
import tile80 as safe
import field
import propose78 as one


@dataclass
class Frame:
    C: np.ndarray
    W: np.ndarray
    M: np.ndarray
    Z: np.ndarray


def compose(k, scene, visibility=None):
    """Complete front-to-back re-read. No early stop, no photometric masks."""
    box = safe.layout(k, scene)
    s = (2, k.height, k.width)
    I, W, M = np.zeros((3, 2*k.width*k.height))
    T = np.ones_like(I)
    if visibility is not None:
        visibility.fill(0.)
    for _, i, p, g in safe.events(k, box):
        h = scene['alpha'][i]*g
        x = T[p]*h
        if visibility is not None and p.size:
            visibility[i,int(p[0]//(k.width*k.height))] = float(x.sum()/g.sum())
        I[p] += x*scene['gray'][i]
        W[p] += x
        M[p] += x*scene['xyz'][i, 2]
        T[p] *= 1.-h
    z = np.divide(M, W, out=np.zeros_like(W), where=W > 1.e-6)
    return Frame(*(v.reshape(s) for v in (I,W,M,z)))


def geo(k, u, v, ds, sizes):
    return one._geometry(k, u, v, np.asarray(ds, float), sizes)


def physical(geometry):
    scale = geometry['scale'].astype(float)
    return (np.isfinite(scale).all(1) & (scale >= np.exp(-11)).all(1)
            & (scale <= np.exp(-1.5)).all(1)
            & (scale.min(1) >= .01*scale.max(1)))


def row(geom, i, a, c):
    return dict(**{key:v[i].copy() for key,v in geom.items()},
                alpha=np.float32(a),gray=np.float32(c))


def append(old, item, step=None, uid=None):
    if uid is None:
        uid = int(old['id'].max())+1
    if step is None:
        step = int(old['born'].max())+1
    if uid <= int(old['id'].max()) or step < int(old['born'].max()):
        raise ValueError("lineage counter")
    if uid > np.iinfo(old['id'].dtype).max or step > np.iinfo(old['born'].dtype).max:
        raise OverflowError('lineage limit')
    add = dict(item, id=uid, parent=-1, born=step)
    result = {k:np.concatenate((old[k], np.asarray([add[k]],dtype=old[k].dtype)))
              for k in field.KEYS}
    field.validate(result)
    return result


@dataclass
class Slot:
    pixel: np.ndarray
    g: np.ndarray
    x: np.ndarray
    back: np.ndarray
    dw: np.ndarray
    dm: np.ndarray


def sweep(k, scene, geom):
    """Allocate only new footprints. Costs O(image + new hits), independent of old hits.

    Each pair of sorted traversals snapshots the running state at each candidate
    depth; candidates never affect other snapshots.
    """
    n = len(geom['xyz'])
    if not n:
        return []
    extra = dict(geom, alpha=np.ones(n),gray=np.zeros(n),id=np.arange(n,dtype='i8'),
                 parent=np.full(n,-1,'i8'),born=np.zeros(n,'i8'))
    if not physical(geom).all():
        raise ValueError('ill-conditioned or unsupported geometry')
    boxes = safe.layout(k,extra)
    parts = [[] for _ in range(n)]
    mask = np.zeros(2*k.height*k.width, bool)
    size = 0
    for _, i, p, g in safe.events(k,boxes):
        size += len(p)
        if size > 2_000_000:
            raise MemoryError('split the geometry batch before fitting')
        parts[i].append((p,g))
        mask[p] = True
    slots = []
    for chunks in parts:
        p = np.concatenate([a for a,_ in chunks]) if chunks else np.empty(0,'i8')
        g = np.concatenate([b for _,b in chunks]) if chunks else np.empty(0)
        if p.dtype != np.int64 or not (p[1:] > p[:-1]).all():
            raise ArithmeticError('unordered rays')
        slots.append(Slot(p,g,None,None,None,None))
    del parts
    old = safe.active(safe.layout(k,scene),mask,k)
    z = geom['xyz'][:,2]
    depth = scene['xyz'][:,2]
    T = np.ones(len(mask))
    events = iter(safe.events(k,old))
    event = next(events,None)
    for i in boxes[-1]:
        while event is not None and depth[event[1]] <= z[i]:
            _,j,p,g = event
            T[p] *= 1.-scene['alpha'][j]*g
            event = next(events,None)
        q = slots[i]
        q.x = T[q.pixel]*q.g
    del events, event
    # Reverse traversal: a candidate has a fresh id, so no same-z old kernel is behind it.
    T.fill(1.)
    C = np.zeros_like(T)
    M = np.zeros_like(T)
    events = iter(safe.events(k,old,True))
    event = next(events,None)
    for i in boxes[-1][::-1]:
        while event is not None and depth[event[1]] > z[i]:
            _,j,p,g = event
            h = scene['alpha'][j]*g
            T[p] *= 1.-h
            C[p] += h*(float(scene['gray'][j])-C[p])
            M[p] += h*(float(depth[j])-M[p])
            event = next(events,None)
        q = slots[i]
        q.back = C[q.pixel]
        q.dw = q.x*T[q.pixel]
        q.dm = q.x*(float(z[i])-M[q.pixel])
    return slots
