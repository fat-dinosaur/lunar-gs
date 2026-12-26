"""Independent interval residual and Jacobian for the common and aligned extremizers."""
from decimal import Decimal, localcontext
from bounds import (S, RHO, HALF, QUARTER, ONE, ZERO, I, pt, kernel, require, digits, show)


def grid(n):
    return list(range(-(n//2), n-n//2))


def moment(knots, t, width, sign):
    # Integrate over consecutive intervals with alternating signs.
    vals = [kernel(x-t, width) for x in knots]
    cuts = [ZERO]+[u[2] for u in vals]+[width]
    value = sum((b-a)*((-1)**i*sign) for i, (a, b) in enumerate(zip(cuts, cuts[1:])))
    derivative = [v[0]*(2*sign*(-1)**i) for i, v in enumerate(vals)]
    return value, derivative


def system(box, n, shift, aligned):
    """Use sign + on the left for U if floor(n/2) is even, reverse for displayed V."""
    js = grid(n)
    s = (-1)**(n//2)
    f, jac = [], []
    if not aligned:
        require(len(box) == n, "wrong opposition dimension")
        for j in js:
            x, y = (moment(box, pt(j*S)+off, ONE, s) for off in (ZERO, shift))
            f.append(x[0]+y[0])
            jac.append([a+b for a, b in zip(x[1], y[1], strict=True)])
    else:
        require(shift == HALF and n % 2 and len(box) == 2*n+3, "aligned case")
        p = n+1
        r, w, q = box[:p], box[p:2*p], box[-1]
        nodes = [pt(j*S)-QUARTER for j in js+[js[-1]+1]]
        for t in nodes:
            v, gradient = moment(r, t, HALF, s)
            f.append(v-q)
            jac.append(gradient+[ZERO]*p+[-ONE])
        for i, u in enumerate(r):
            left, right = kernel(u-QUARTER, HALF), kernel(u-QUARTER-1, HALF)
            table = [kernel(u-t, HALF) for t in nodes]
            def err(k):
                return left[k]-right[k]-sum(z*col[k] for z, col in zip(w, table, strict=True))
            f.append(err(0))
            row = [ZERO]*p
            row[i] = err(1)
            jac.append(row+[-cell[0] for cell in table]+[ZERO])
        f.append(sum(w))
        jac.append([ZERO]*p+[ONE]*p+[ZERO])
    return f, jac


def preconditioner(a):
    """Untrusted decimal LU with pivoting. Its rational output is checked independently."""
    with localcontext() as ctx:
        ctx.prec = 55
        n = len(a)
        mat = [[Decimal(v.mid())/S for v in row]+[Decimal(i == j) for j in range(n)]
               for i, row in enumerate(a)]
        for k in range(n):
            p = max(range(k, n), key=lambda j: abs(mat[j][k]))
            mat[k], mat[p] = mat[p], mat[k]
            row = mat[k]
            for i in range(k+1, n):
                alpha = mat[i][k]/row[k]
                for j in range(k, 2*n):
                    mat[i][j] -= alpha*row[j]
        inv = [[Decimal(0)]*n for _ in range(n)]
        for i in reversed(range(n)):
            for j in range(n):
                t = sum(mat[i][k]*inv[k][j] for k in range(i+1, n))
                inv[i][j] = (mat[i][n+j]-t)/mat[i][i]
        return [[int(x*S) for x in row] for row in inv]


def dot(row, col):
    lo, hi = 0, 0
    for b, x in zip(row, col, strict=True):
        lo += b*(x.lo if b >= 0 else x.hi)
        hi += b*(x.hi if b >= 0 else x.lo)
    return I(lo//S, -((-hi)//S))


def solve(n, shift):
    """Fresh opposition candidates without using a published seed or external optimizer."""
    x = [j*S+shift.mid()//2 for j in grid(n)]
    for _ in range(16):
        f, jac = system(list(map(pt, x)), n, shift, False)
        b = preconditioner(jac)
        step = [dot(row, f).mid() for row in b]
        x = [u-d for u, d in zip(x, step, strict=True)]
        if max(map(abs, step)) < S//10**28:
            return x
    raise ArithmeticError("fresh candidate")


def contract(center, n, shift, aligned=False):
    p = n+int(aligned)
    box = [I(t-RHO, t+RHO) for t in center]
    roots = box[:p]
    require(all(x.hi < y.lo for x, y in zip(roots, roots[1:])), "unordered")
    f, a = system(list(map(pt, center)), n, shift, aligned)
    _, jac = system(box, n, shift, aligned)
    b = preconditioner(a)
    columns = list(zip(*jac, strict=True))
    q = max(sum((int(i == j)-dot(row, col)).mag() for j, col in enumerate(columns))
            for i, row in enumerate(b))
    eta = max(dot(row, f).mag() for row in b)
    require(q*2 < S and 2*eta < RHO, "failed contraction")
    js = grid(n)
    # Reflecting the sign pattern is justified in the report independently of the numeric box.
    reflection = shift+js[0]+js[-1]
    require(all((r+u).overlaps(reflection) for r, u in zip(roots, reversed(roots))), "parity")
    s = (-1)**(n//2+int(aligned))
    v = [moment(roots, pt(j*S), ONE, s)[0] for j in js]
    z = [moment(roots, pt(j*S)+shift, ONE, s)[0] for j in js]
    require(all(t.overlaps(u if aligned else -u) for t, u in zip(z, v)), "moment constraint")
    require(all(((-1 if i % 2 else 1)*s0).lo > 0
                for i, s0 in zip(js, (x-y for x, y in zip(v, v[1:])))), "alternating edge")
    if not aligned:
        require(all(((-1 if j % 2 else 1)*val).lo > 0 for j, val in zip(js, v)), "alternating frame")
    require(all(x.overlaps((1 if p % 2 else -1)*y) for x, y in zip(v, reversed(v)))
            if not aligned else all(x.overlaps(y) for x, y in zip(v, reversed(v))), "output parity")
    summary = dict(n=n, shift=show(shift, 12), aligned=aligned, q_upper=digits(q, 28, True),
                   eta_upper=digits(eta, 36, True), ordered_jumps=p, all_moments= [show(t) for t in v])
    return v, summary
