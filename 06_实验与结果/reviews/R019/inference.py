"""Independent inference for the fixed finite population. All threshold tests use integers."""
from functools import lru_cache
from math import comb, prod

N = 90_000_000
n = 40
DEN = prod(range(N-n+1, N+1))
UNIT = 2**60


@lru_cache(maxsize=1024)
def finite_rows(m):
    """Count ordered draws by propagating remaining eligible units, then return right tails."""
    counts = [1]
    for draw in range(n):
        nxt = [0]*(draw+2)
        for good, count in enumerate(counts):
            if count:
                nxt[good] += count*(N-m-draw+good)
                nxt[good+1] += count*(m-good)
        counts = nxt
    if min(counts) < 0 or sum(counts) != DEN:
        raise ArithmeticError("invalid population recursion")
    return tuple(sum(counts[k:]) for k in range(n+1))


def first_pass(limit, accepted):
    l, r = -1, limit
    while r-l > 1:
        mid = (l+r)//2
        if accepted(mid):
            r = mid
        else:
            l = mid
    return r


@lru_cache(maxsize=41)
def lower_count(k):
    return first_pass(N, lambda m: 40*finite_rows(m)[k] >= DEN)


@lru_cache(maxsize=41)
def iid_lower(k):
    # Direct inversion of the binomial tail to within one binary unit.
    def accepted(x):
        mass = sum(comb(n, j)*x**j*(UNIT-x)**(n-j) for j in range(k, n+1))
        return 40*mass >= UNIT**n
    return first_pass(UNIT, accepted)/UNIT


def rates(k):
    if type(k) is not int or not 0 <= k <= n:
        raise ValueError("integer number of successful terrains required")
    finite = finite_rows(N//2)[k]
    iid = sum(comb(n, j) for j in range(k, n+1))
    if (20*finite <= DEN) != (k >= 26) or (20*iid <= 2**n) != (k >= 26):
        raise ArithmeticError("preregistered cutoff disagrees with exact test")
    return dict(finite_p=finite/DEN,
                finite_interval=[lower_count(k)/N, (N-lower_count(n-k))/N],
                iid_reference_p=iid/2**n,
                iid_reference_interval=[iid_lower(k), 1-iid_lower(n-k)],
                reject=k >= 26)


def selftest():
    from scipy.stats import binomtest
    errors = []
    for k in range(n+1):
        result = rates(k)
        lower = lower_count(k)
        assert 40*finite_rows(lower)[k] >= DEN
        assert lower == 0 or 40*finite_rows(lower-1)[k] < DEN
        assert result["reject"] == (k >= 26)
        alt = binomtest(k, n).proportion_ci(.95, method="exact")
        errors.extend(abs(a-b) for a, b in zip(alt, result["iid_reference_interval"], strict=True))
    assert max(errors) < 2.e-12
    assert rates(26)["finite_interval"][0] < .5 < rates(27)["finite_interval"][0]
    return dict(all_k=41, max_iid_ci_disagreement=max(errors),
                boundary={str(k): rates(k) for k in (25, 26, 27)})
