"""事后推论。仅使用已封存的 R034 区间，不使用作者表。"""
from fractions import Fraction as F
from pathlib import Path
import re


def read(line, key):
    a, b = re.search(r"(?:^| )"+re.escape(key)+r"=\[([^,]+), ([^]]+)\]", line).groups()
    return F(a), F(b)


def check():
    proof = Path(__file__).with_name("bounds.txt").read_text(encoding="utf-8").splitlines()
    j = [read(row, "J") for row in proof[:2]]
    p = [read(row, "-P'") for row in proof[:2]]
    eps = F(".00005")
    a = [(lo-eps, hi+eps) for lo, hi in p]
    dsq = sum((hi-lo)**2 for lo, hi in j)
    norm_min = sum(lo**2 for lo, _ in j)
    norm_max = sum(hi**2 for _, hi in j)
    theta = F(".06")
    assert dsq < theta**2*norm_min
    gamma_min = sum(u[0]*v[0] for u, v in zip(a, j))/norm_max
    gamma_max = sum(u[1]*v[1] for u, v in zip(a, j))/norm_min
    low, high = F(".022"), F(".034")
    assert gamma_min > F(".02450") and gamma_max < F(".03168")
    assert low < gamma_min-theta*high < gamma_max+theta*high < high
    assert high*F(".004") < F(".0002")
    amin, amax = min(u[0] for u in a), max(u[1] for u in a)
    jmin, jmax = min(u[0] for u in j), max(u[1] for u in j)
    assert amin > F(".001392") and amax < F(".001605")
    assert jmin > F(".047854") and jmax < F(".05925")
    assert low*jmax < amin and high*jmin > amax
    lo = low*jmin/amax
    hi = high*jmax/amin
    assert lo > F(".655") and hi < F("1.448")
    assert max((lo-1)**2, (hi-1)**2) < F(".201")
    assert (1+low*amin/amax)**2 > F("1.038")
    print("invariant: -0.034 < delta_n/tau < -0.022, L < 0.201, Q > 1.038, E > 1.022")


if __name__ == "__main__":
    assert __debug__
    check()
