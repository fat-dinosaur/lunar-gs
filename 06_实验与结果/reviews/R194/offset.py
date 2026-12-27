"""One changed pointing defeats even known exposures in the four-read design."""
from scalar import I, F, B, S, number
from lower import response
from positive import NEW, ray


def sine(x):
    # Taylor through degree 43 with error <= 3^44/44! < 1e-30.
    x.bound(-3, 3)
    r = number(1)
    sq = x*x
    for j in range(43, 1, -2):
        r = 1-r*sq/(j*(j-1))
    return x*r+I(-1, 1)


def luminance(u, w, sun, sign):
    x, y, m = ray(u, w, sign, 5)
    x.bound(-33, 33)
    rho = (number(".075")*sine(3*y)*sine(3*(x*x-1024)/64)).exp()/2
    return rho*response(sun, m)


def trial(n=24):
    # Midpoint enclosure with log-Lipschitz <= .25/m in each world.
    dx = [number(F(2*i+1-n, 2*n)) for i in range(n)]
    offsets = [(B[0][0]*u+B[0][1]*v, B[1][0]*u+B[1][1]*v) for u in dx for v in dx]
    radius = number(".48")/n
    rows = {}
    for j, sun in enumerate((S, NEW)):
        for x in (32, -32):
            y = number(F(j, 2))
            pts, means = [], []
            for sign in (1, 0):
                pts.append(luminance(number(x), y, sun, sign))
                means.append(sum(luminance(x+u, y+v, sun, sign) for u, v in offsets))
            pt = (pts[0]/pts[1]).log().bound("-.016", ".016")
            md = (means[0]/means[1]).log()
            full = (md+I(-radius.hi, radius.hi)/2).bound("-.019", ".019")
            rows[("east" if x > 0 else "west")+str(j+1)] = dict(point=pt, midpoint=md, full=full)
    return rows


if __name__ == "__main__":
    print(trial())
