"""Integer enclosures at every node, plus a continuum interpolation remainder."""
from functools import lru_cache
from scene import A1, A2, I, norm, n, cosine

# (peak log amplitude, dimensionless angular frequency)
PROFILES = {"pair": (n(".27"), n("1.6")), "triple": (n("1.12"), n("1.25"))}


@lru_cache(None)
def height(sq):
    return 2*(-n(sq)/2048).exp()


def certificate():
    for cam in (A1, A2):
        norm(cam.u).bound(0, "2.3")
        norm(cam.b).bound(0, "1.1")
        norm(cam.c).bound(0, "1.36")
    maxs = {key: 0 for key in PROFILES}
    for x in range(-66, 67):
        for y in range(-66, 67):
            z = height(x*x+y*y)
            m = x*z/1024, y*z/1024
            dlog = A1.ell(m)-A2.ell(m)
            q1, q2 = x-z*A1.a[0], x-z*A2.a[0]
            for key, (k, freq) in PROFILES.items():
                err = k*(cosine(freq*q1/32)-cosine(freq*q2/32))-dlog
                maxs[key] = max(maxs[key], -err.lo, err.hi)
    results = {}
    for key, (k, freq) in PROFILES.items():
        maximum = I(maxs[key], maxs[key])
        # Two 1D interpolation remainders with pure second derivatives <= 1.5.
        upper = maximum+n("1.5")/(4*32**2)
        upper.bound(0, ".0392" if key == "pair" else ".0195")
        osc = 2*k+2*n(".058")
        results[key] = dict(node_max=maximum, residual=upper, per_image=upper/2,
                            range_ratio=osc.exp(), slope=k*freq/32*n("1.016")+n("1.6")/512)
    return results


if __name__ == "__main__":
    print(certificate())
