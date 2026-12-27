"""R210, integer proof checker for an ambiguous full row or field at 0.30 m."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from boxes import Geometry, HERE, I, S, attenuation, need


G = Geometry(".3")
U, MASS = 10**4, 10**8
H = 3*U//10
B = U//1000                         # packet half-size in coordinate units
R = 202                             # 405 rows and columns
N = 2*R+1
DZ = 54*S//10**6                    # .038 * sqrt(2) * .001 < .000054 m
MAX = 1_040_750                      # / 10^6, strictly smaller than exp(.04)
KIND = (G.projectors, G.incidence, G.scattering)
COEFF = [[(a.a, a.b, b.a, b.b, a.absmax().b+b.absmax().b) for a, b in field] for field in KIND]
need(2*G.c.absmax().b*U+B*S < S*H//2, "transverse support")
need(all(max(a.absmax().b, b.absmax().b) < 2*S for field in KIND for a, b in field), "gradient factors")
need((R*H+H//2)*sum(a.absmax().b for a in G.axis) < 64*S*U, "field extent")


def factor(coeff, x, y, zl, zu):
    """Enclose 1 + z*(a X + b Y)/1024; coordinates in units 1/U."""
    al, au, bl, bu, rad = coeff
    a0, a1 = al*x, au*x
    b0, b1 = bl*y, bu*y
    low = min(a0, a1)+min(b0, b1)-rad*B
    hi = max(a0, a1)+max(b0, b1)+rad*B
    denom = 1024*S*U
    return S+min(low*zl, low*zu)//denom, S-(-max(hi*zl, hi*zu)//denom)


def packet(x, y):
    """Enclose the projection of a square and the normalized pure-LS area density."""
    r2 = (x*x+y*y)*(S//(U*U))
    z = 2*attenuation(I.raw(r2, r2))
    zl, zu = z.a-DZ, z.b+DZ
    need(zl > 0, "height")
    for j in range(3):
        b = G.b[j]
        products = b.a*zl, b.a*zu, b.b*zl, b.b*zu
        l = (x-B)*S + (-max(products)*U)//S
        r = (x+B)*S - min(products)*U//S
        col = (l+S*(H//2))//(S*H)
        margin = min(l-(col*H-H//2)*S, (col*H+H//2)*S-r)
        need(margin > 0, "packet crosses a vertical edge")
        if not -R <= col <= R:
            continue
        (dl, du), (il, iu), (el, eu) = [factor(w[j], x, y, zl, zu) for w in COEFF]
        need(min(dl, il, el) > 0, "back-facing")
        yield j, col, dl*il//eu, -(-du*iu//el), margin


def verify_row(row, atoms):
    need(type(row) is int and abs(row) <= R and len(atoms) > 0, "row")
    y = row*H
    low, high = [[0]*(3*N) for _ in range(2)]
    margin = S*U
    for x, w in atoms:
        need(type(x) is int and type(w) is int and abs(x) < 63*U and w > 0, "positive integer atom")
        for j, col, a, b, slack in packet(x, y):
            k = j*N+col+R
            low[k] += a*w
            high[k] += b*w
            margin = min(margin, slack)
    worst, smallest = 0, min(low)
    need(smallest > S*MASS//2, "dark or empty")
    for i in range(N):
        lo = min(low[i::N])
        # A constant LS background 10^-5 adds < 10^-5 in a normalized .30 m square.
        hi = max(high[i::N])+S*MASS//10**5
        ceiling = -(-hi*10**9//lo)
        need(ceiling < 1000*MAX, ("radiance spread", row, i-R, ceiling))
        worst = max(worst, ceiling)
    return dict(row=row, atoms=len(atoms), min_edge_um=margin*10**6//(S*U),
                spread_ppb=worst, floor_ppm=smallest*10**6//(S*MASS))


def digest_atoms(atoms):
    return sha256(json.dumps(atoms, separators=(",", ":")).encode("ascii")).hexdigest()


if __name__ == "__main__":
    central = json.loads((HERE/"row0.json").read_bytes())
    check = verify_row(0, central)
    print(check)
    archive = json.loads((HERE/"field.json").read_bytes())
    need(check == archive["central"] and digest_atoms(central) == archive["center_sha"], "center row")
