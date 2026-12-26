"""Exact certificates for the finite-window optimum. No external package."""
from rational import Q, ERROR, HALF, cdf, kernel, dot, product, norm, inverse, bracket

R = Q(1,10**24)
T = Q(1,4)
SEED = {
    4: ['1.024806758635830439632706283684377', '2.062715502553512684533376133961026',
        '3.136687762519813394613721752943731', '4.309518683970165334691565487747693'],
    8: ['1.001617856797155576680786031378049', '2.004007340348796365404137871231961',
        '3.008317081728992856394348893554382', '4.016653749428713661215248389893508',
        '5.033227873413561457190136599319292', '6.066980615299227559569685372758556',
        '7.138839845970503879136660117230106', '8.310580706632285749403430612747761']
}


def parity(j):
    return -1 if j%2 else 1


def primal(m):
    n = 2*m+1
    r = [Q(z) for z in SEED[m]]
    nodes = [T-a for a in reversed(r)] + [T] + [T+a for a in r]
    assert all(v-u > 2*R for u,v in zip(nodes,nodes[1:]))
    jump = [-2*parity(i) for i in range(-m,m+1)]
    def signal(x):
        return parity(m) + dot(jump,[cdf(x-a) for a in nodes])
    g = [signal(j)+signal(j+HALF) for j in range(1,m+1)]
    jac = [[2*parity(k)*sum(kernel(x-a)-kernel(x+a) for x in (i-T,i+T))
            for k,a in enumerate(r,1)] for i in range(1,m+1)]
    inv = inverse(jac)
    # Contraction test for x -> x - inv g(x), in the max norm.
    err = max(map(abs, product(inv,g))) + norm(inv) * 4*n*ERROR
    contraction = norm(inv)*8*m*(R+ERROR)
    assert contraction < 1 and err + R*contraction < R
    print(m, "Newton displacement upper", f"{float(err):.6g}", "Lipschitz upper", f"{float(contraction):.6g}")
    edges = [parity(i)*(signal(i)-signal(i+1))/2 for i in range(m)]
    radius = 2*n*(R+ERROR)
    assert all(z > edges[0]+2*radius for z in edges[1:])
    assert edges[0] - radius > Q(".036")
    print("adjacent magnitudes", *(f"{float(v):.12g}" for v in edges))
    return nodes, (edges[0]-radius, edges[0]+radius)


def dual(nodes, m):
    n = 2*m+1
    j = list(range(-m,m+1))
    h = [int(i==0)-int(i==1) for i in j]
    left = [[kernel(x-i) for i in j] for x in nodes]
    right = [[kernel(x-i-HALF) for i in j] for x in nodes]
    a = [[u+v for u,v in zip(l,r)] for l,r in zip(left,right)]
    inv = inverse(a)
    p = product(inv, product(right,h))
    a_err = 2*n*(R+ERROR)
    b_err = 2*(R+ERROR)
    assert norm(inv)*a_err < 1
    dp = norm(inv)*(b_err+a_err*max(map(abs,p)))/(1-norm(inv)*a_err)
    c = [q for z,t in zip(p,h) for q in (z,z-t)]
    # Box heights on the half-unit cells. The two end cells have one atom.
    heights = [u+v for u,v in zip(c+[0],[0]+c,strict=True)]
    assert min(map(abs,heights)) > 2*dp
    changes = sum(u*v < 0 for u,v in zip(heights,heights[1:]))
    assert changes == n

    # One point in each open region certifies the orientation of the sign.
    test = [i+3*T for i in range(-m-1,m+1)]
    assert all(u+R < x < v-R for u,x,v in zip(test,nodes,test[1:]))
    margin = []
    for i,x in enumerate(test):
        val = dot(c,[kernel(x-u) for t in j for u in (t,t+HALF)])
        margin.append(parity(m+i)*val - 2*n*dp - ERROR*sum(map(abs,c)))
    assert min(margin) > 0
    noise = sum(map(abs,c))+2*n*dp
    print(m,"box changes",changes, "p_error upper",f"{float(dp):.6g}",
          "min sign margin",f"{float(min(margin)):.6g}", "noise upper",bracket(noise,True,12))
    return noise


def main():
    for m in (4,8):
        t,(lo,hi) = primal(m)
        dual(t,m)
        print("certified M",m,bracket(lo,False,21),bracket(hi,True,21))


if __name__ == "__main__":
    main()
