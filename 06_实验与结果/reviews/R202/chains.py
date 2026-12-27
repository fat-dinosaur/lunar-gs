"""Consequences of exact data, and the alternative requirement of one world material."""
from scene import A1, A2, n, I, dot, norm, minus


def exact(direction):
    q = (n(0), n(0))
    total = n(0)
    start, end = (A1, A2) if direction == 1 else (A2, A1)
    for _ in range(96):
        X, m = start.ray(q, 1)
        z = 2*(-dot(X, X)/2048).exp()
        total += A2.ell(m)-A1.ell(m)
        q = tuple(x-k*z for x, k in zip(X, end.a))
        for t in q:
            t.bound(-64, 64)
    return total, q[0]


def recenter(x):
    center = (x.lo+x.hi)//2
    assert x.hi-x.lo <= 10**8    # at most 1e-22 per component
    return I(center, center)


def same(start, count):
    p = tuple(map(n, start))
    total = n(0)
    pairs = 0
    previous = None
    for i in range(count):
        first = ((i+1)*515306+500000)//1000000 > (i*515306+500000)//1000000
        cam = A1 if first else A2
        pairs += int(previous is A1 and cam is A2)
        previous = cam
        z = 2*(-dot(p, p)/2048).exp()
        total += cam.ell(tuple(x*z/1024 for x in p))
        p = tuple(recenter(x-k*z) for x, k in zip(p, cam.a))
        for x in p:
            x.bound(-57, 57)
    assert pairs == {10500: 5089, 99: 48}[count]
    # Account for every recentering via the two-step stability bound in proof.md.
    return total+I(-10**23, 10**23), norm(minus(p, start))+I(-10**21, 10**21)


def evaluate():
    forward, u = exact(1)
    back, v = exact(-1)
    free = (back-forward)/2
    out = dict(east=u, west=v, forward=forward, backward=back, known_contrast=(-forward).exp(),
               free_contrast=free.exp())
    norm(tuple(x+y for x, y in zip(A1.a, A2.a))).bound(0, ".0252")
    for count, start in ((10500, (-2, 13)), (99, (-14, 37))):
        a, d = same(start, count)
        b, f = same((14, -37) if count == 99 else (2, -56), count)
        label = str(count)
        out["north"+label], out["south"+label] = a, b
        out["chord1_"+label], out["chord2_"+label] = d, f
        if count == 10500:
            out["logrange_same"] = ((a-b)/2-n(".02")*count).bound("90.22", "90.24")
            out["logrange_known"] = (-b-n(".02")*count).bound("96.92", "96.93")
        else:
            out["gradient_same"] = ((a-b-n(".04")*count)/(d+f)).bound("3.349", "3.36")
    return out


if __name__ == "__main__":
    print(evaluate())
