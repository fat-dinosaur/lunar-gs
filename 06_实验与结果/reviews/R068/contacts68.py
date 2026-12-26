"""Integer test of exact equality at a soft upper contact. No height grid rounding."""
from fractions import Fraction as F
import numpy as np
from geometry68 import check, graph, support, T, N

# Scale for distances in the image: 512 grid units/m. Allowed per-camera offset 32.
def spans(low, high):
    a = np.concatenate([np.arange(N+1-k) for k in (1, 2, 4, 8)])
    w = np.concatenate([np.full(N+1-k, k) for k in (1, 2, 4, 8)])
    def add(v):
        p = np.r_[0, v.astype(np.int64).cumsum()]
        return p[a+w]-p[a]
    return 512*a-256, 512*(a+w)-256, w, add(high), 4096*w-add(low)


def conflict(photometry, y, x, t):
    """Return a strict forbidden neighborhood of t ticks, with integer evidence."""
    best = None
    left, right = [spans(lo[y], hi[y]) for lo, hi in zip(*photometry)]
    for side, src, dst in ((-1, left, right), (1, right, left)):
        l, r, w, light, dark = src
        a, b, length, white, black = dst
        # E/(4096*7) bounds the common-support length in destination metres.
        E = np.minimum(9*light[:, None]+7*black, 9*dark[:, None]+7*white)
        i, j = np.nonzero((E*9 < 49*4096*w[:, None]) & (E < 7*4096*length))
        if not len(i):
            continue
        u, v = 512*x+side*t, 512*x-side*t
        terms = []
        for p, q in ((7, 9), (9, 7)):
            right_slack = q*(v-a[j])+p*(r[i]-u)-(p+q)*32
            left_slack = q*(b[j]-v)+p*(u-l[i])-(p+q)*32
            terms.extend((56*right_slack-q*E[i, j], 56*left_slack-q*E[i, j]))
        margin = np.minimum.reduce(terms)
        k = margin.argmax()
        if margin[k] > 0:
            src_key = int((l[i[k]]+256)//512), int(w[i[k]])
            dst_key = int((a[j[k]]+256)//512), int(length[j[k]])
            proof = dict(x=int(x), y=int(y), t=int(t), side=side, src=src_key, dst=dst_key,
                         e=int(E[i[k], j[k]]), slacks=[int(v[k]) for v in terms])
            item = F(int(margin[k]), 56*16), proof
            if best is None or item[0] > best[0]:
                best = item
    return best


def contact(b, z, photo):
    # If the denominator reaches sum(C_inner), each inner node is forced to C.
    # A tight path k -> i then forces f[k]=C[k], even if k is not an inner node.
    local, D = support(b.x, b.y)[1], graph()[0]
    pos = np.flatnonzero(np.isin(local, b.inner))
    active = b.c[local, None]+D[:, pos] == b.c[local[pos]]
    best = None
    for j in np.flatnonzero(active.any(axis=1)):
        k = local[j]
        p = conflict(photo, k//N, k%N, int(z[k]+b.s*b.c[k]))
        if p is not None:
            drop, example = p
            example["forced_inner_indices"] = local[pos[active[j]]].tolist()
            decrease = drop*int(active[j].sum())
            check(decrease < b.cap(), "cap impossible")
            if best is None or decrease > best[0]:
                best = decrease, example
    return best
