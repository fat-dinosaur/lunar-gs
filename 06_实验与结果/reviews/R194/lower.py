"""Necessary contrast and smoothness for one material, uniform point-ray agreement."""
from scalar import A, OLD, V, dot, number

EPS = number(".01")


def response(s, m):
    i = s[2]+dot(s[:2], m)
    t = V[2]+dot(V[:2], m)
    return i/(i+t)


def change(s, m):
    return (response(s, m)/response(s, (0, 0))).log()


def chain(t, r, first, switch):
    from scalar import AX, AY
    t, r = number(t), number(r)
    total = number(0)
    for j in range(300):
        sq = (t*t+r*r).bound(0, 62**2)
        h = 2*(-sq/2048).exp()
        m = tuple((t*b+r*c)*h/1024 for b, c in zip(AX, AY))
        total += change(OLD[first if j < switch else 1-first], m)
        t -= A*h
    (t*t+r*r).bound(0, 62**2)
    return total, t


def lower():
    plus, t1 = chain(37, 32, 0, 110)
    minus, t2 = chain(52, -32, 1, 190)
    known = -minus-600*EPS
    free = (plus-minus)/2-600*EPS
    known.exp().bound("27.66", "27.67")
    free.exp().bound("20.72", "20.73")
    h = 2*(number(-(29**2+33**2))/2048).exp()
    x = (29*h/1024, -33*h/1024)
    b1, b2 = (change(OLD[1], tuple(k*t for t in x)) for k in (1, -1))
    lk = ((-b1-2*EPS)/(A*h)).bound(".0598", ".060")
    lu = ((b2-b1-4*EPS)/(2*A*h)).bound(".0559", ".056")
    return dict(sum1=plus, end1=t1, sum2=minus, end2=t2, log_known=known, log_free=free,
                ratio_known=known.exp(), ratio_free=free.exp(), gradient_known=lk, gradient_free=lu)


if __name__ == "__main__":
    print(lower())
