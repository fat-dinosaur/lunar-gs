"""Optional: generate candidate radii. No proof relies on numerical convergence."""
from mpmath import mp

mp.dps = 58
sigma = mp.mpf(3)/4


def cdf(x):
    def base(y):
        return y*mp.erfc(-y/mp.sqrt(2)/sigma)/2 + sigma*mp.exp(-(y/sigma)**2/2)/mp.sqrt(2*mp.pi)
    return base(x+.5)-base(x-.5)


def kernel(x):
    return (mp.erf((x+.5)/mp.sqrt(2)/sigma)-mp.erf((x-.5)/mp.sqrt(2)/sigma))/2


def find(m):
    r = mp.matrix([j+mp.mpf(".3")*(j==m) for j in range(1,m+1)])
    for _ in range(8):
        g = mp.matrix(m, 1)
        J = mp.matrix(m)
        for j in range(1,m+1):
            for x in (mp.mpf(j)-.25, mp.mpf(j)+.25):
                g[j-1] += (-1)**m-2*cdf(x)
                for k in range(1,m+1):
                    a, b = x-r[k-1], x+r[k-1]
                    g[j-1] -= 2*(-1)**k*(cdf(a)+cdf(b))
                    J[j-1,k-1] += 2*(-1)**k*(kernel(a)-kernel(b))
        r -= mp.lu_solve(J,g)
    return [mp.nstr(z,34) for z in r]


if __name__ == "__main__":
    for m in [4,8]:
        print(m, find(m))
