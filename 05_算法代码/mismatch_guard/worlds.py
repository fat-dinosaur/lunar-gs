"""Exact constructions only. No E011 scenes, labels, predictions or generators."""
from dataclasses import dataclass
from fractions import Fraction as F
from math import floor

N, Q = 33, 4096
NOMINAL = {-1: F(1, 8), 0: F(3, 4), 1: F(1, 8)}
HALF = F(1, 2)


def require(condition, what):
    if not condition:
        raise ValueError(what)


@dataclass(frozen=True)
class Plane:
    height64: int = 56
    shifts128: tuple = (-8, 8)
    edge: F = F(16)
    optics: bool = False
    shade: bool = False
    gray: bool = False
    defects: bool = False

    @property
    def h(self):
        return F(self.height64, 64)

    def kernel(self, v):
        if not self.optics:
            return NOMINAL.copy()
        f = F(1, 128)
        u = f*(1-f)
        b = ((512+F(5, 8))/Q-u)/(1-3*u)
        base = {-1: b, 0: 1-2*b, 1: b}
        k = 1 if v == 0 else -1
        w = {i: (1-f)*base.get(i, 0)+f*base.get(i-k, 0)
             for i in sorted(set(base) | {2*k})}
        require(sum(w.values()) == 1 and min(w.values()) >= 0, "optics")
        return w

    def box(self, v, j, *, common=False):
        """Integrate the true material on the world preimage of a detector bin."""
        z = j-(2*v-1)*self.h/2-F(self.shifts128[v], 128)
        lo, hi = z-HALF, z+HALF

        def length(a, b):
            return max(F(0), min(b, hi)-max(a, lo))

        if self.gray:
            return F(Q, 2)
        white = length(self.edge, hi)
        if self.defects:
            white += length(14, 14+F(5, Q))-length(17, 17+F(5, Q))
        if self.shade and v == 1 and not common:
            white -= length(self.edge, self.edge+F(1, 64))
        require(0 <= white <= 1, "invalid material")
        return white*Q

    def analog(self, v, j):
        return sum(w*self.box(v, j+i) for i, w in self.kernel(v).items())

    def irradiance_error(self):
        return max(abs(self.box(v, j)-self.box(v, j, common=True))
                   for v in (0, 1) for j in range(-2, N+2))

    def tv(self):
        return max(sum(abs(w.get(i, 0)-NOMINAL.get(i, 0)) for i in range(-2, 3))/2
                   for w in map(self.kernel, (0, 1)))


BASE = Plane()
GRAY = Plane(gray=True)
# Each tuple consists of the actual world and a physically nominal explanation.
WORLDS = {
    "shift": (Plane(55, (-9, 8)), Plane(56, (-8, 7))),
    "optics": (Plane(55, optics=True), Plane(defects=True)),
    "shade": (Plane(55, edge=16-F(1, 128), shade=True), BASE),
    "nominal": (BASE, BASE),
    "gray": (GRAY, GRAY),
}


def adc(level):
    return min(Q, max(0, floor(level+HALF)))


def exact_scene(name):
    real, alt = WORLDS[name]
    require(max(map(abs, alt.shifts128)) <= 8 and not (alt.shade or alt.optics),
            "nominal explanation")
    data, noise = [], []
    max_diff = F(0)
    for v in (0, 1):
        row, residuals = [], []
        for j in range(N):
            y, witness = real.analog(v, j), alt.analog(v, j)
            c = adc(y)
            # Produce explicitly feasible pre-quantization noise, including tie cases.
            n = min(HALF, max(-HALF, c-witness))
            require(adc(witness+n) == c and abs(c-witness) <= 1, (name, v, j))
            require(abs(c-y) <= HALF, "actual quantization")
            max_diff = max(max_diff, abs(c-witness))
            row.append(c)
            residuals.append(str(n))
        data.append(row)
        noise.append(residuals)
    return dict(codes=data, nominal_noise=noise, max_nominal_error=str(max_diff),
                actual_kernels=[{str(i): str(x) for i, x in real.kernel(v).items()}
                                for v in (0, 1)],
                total_variation=str(real.tv()),
                irradiation_codes=str(real.irradiance_error()))


def center_bound(codes, D, E):
    """Independent two-stage lower bound. No scan, matrix inverse or interval iterations."""
    # Truncate the Neumann sum after degree 12. Each inner center considered
    # below is at least 13 samples from the boundary. Retain the exact remainder.
    def center(c, i):
        from math import comb
        return F(4, 3)*sum(F(1, (-6)**r)*sum(comb(r, k)*c[i+2*k-r]
                                            for k in range(r+1))
                           for r in range(13))

    error = 2*E+F(Q, 3**13)
    lower = F(-4)
    report = {}
    for w in (4, 1):
        dark = sum(min(Q, center(codes[1], 16-j)+error) for j in range(w))
        deficit = sum(min(Q, Q-center(codes[0], 16+j)+error) for j in range(w))
        length = (F(9, 7)*deficit+dark)/Q
        reach = 2*D+F(9, 8)*length
        if (0 <= length < F(7, 9)*w and lower > 1-2*w+reach):
            lower = max(lower, 1-reach)
        report[f"w{w}"] = str(lower)
    return report


if __name__ == "__main__":
    for key, (world, _) in WORLDS.items():
        d = exact_scene(key)
        print(key, d["total_variation"], d["irradiation_codes"], d["max_nominal_error"],
              [v[12:21] for v in d["codes"]])
        for shift, budget in ((8, 1), (9, 97)):
            print(shift, budget, center_bound(d["codes"], F(shift, 128), budget))
