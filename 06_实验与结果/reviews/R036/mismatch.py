"""PC01 one-parameter mismatch witnesses in the original observation model."""
from audit import I, MC, N, Q, R, dot, plus, mul, sweep


def flat(eps, tail):
    near = (Q('.719')-eps)/Q('.999')
    assert 0 < near < 1 and Q('.001') <= tail < 1
    assert Q('.999')*near+Q('.001') == Q('.72')-eps
    assert (1-tail)*near/9 == Q('.072')+eps
    print("flat", "mean tolerance", eps, "source tail", tail, "radiance", near)


def shift():
    offsets = ((Q('.35'), Q('.35')), (0, Q('-.25')),
               (Q('-.045'), 0), (Q('-.295'), Q('.20')))
    assert all(max(abs(t) for t in d) <= Q('.35') for d in offsets)
    for i in I:
        diff = plus(offsets[i], mul(-1, offsets[0]))
        rows = []
        for n, lo, hi in ((R[i], Q('-1.25'), Q('3.25')), (N[i], -1, 1)):
            d = dot(n, diff)
            rows.extend([(*n, hi-d), (*mul(-1, n), d-lo)])
        lost, kept = sweep([rows])
        err = Q('.072')-Q('.72')*kept/9
        assert lost == (Q('.1') if i == 1 else Q('.32')**2)
        assert abs(err) <= Q('.001')
        print("translation", i, "lost area", lost, "source error", err)


if __name__ == "__main__":
    flat(Q('.001'), 1-Q('.657')/MC)
    flat(Q('.0071'), Q('.001'))
    shift()
