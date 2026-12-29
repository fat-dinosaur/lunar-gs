"""R298. Independent finite Fourier plane, analytic eye blur and box integration."""
from dataclasses import dataclass
import numpy as np

N = 256
SEED = 29801
WIDTH, HEIGHT, PAD = 11, 9, 3
LAMPS = 2
# amplitude, cycles/left-pixel x, cycles/y, phase in radians
TERMS = (
    ((.112, .073, .017, .41), (.058, .092, -.081, -.6), (.037, .031, .114, 1.73)),
    ((.131, .165, .025, 1.18), (.074, .121, -.103, -.17), (.034, .054, .068, 1.52)),
)
GAIN = (1.25, .78)
BIAS = (-.08, .09)


@dataclass(frozen=True)
class Case:
    name: str
    amp: tuple = (1., 1.)
    slope: tuple = (0., 0.)
    drift: tuple = (0., 0.)
    left_blur: tuple = (.55, .55)
    right_blur: tuple = (.55, .55)
    noise: tuple = (.004, .004)
    hetero: bool = False
    units: tuple = (1., 1.)


CASES = (
    Case("base"),
    Case("units", units=(1., 6.)),
    Case("weak", amp=(.22, 1.)),
    Case("noisy", noise=(.004, .027)),
    Case("hetero", hetero=True),
    Case("slope", slope=(.048, -.037)),
    Case("blur", left_blur=(1., .35), right_blur=(.4, 1.25)),
    Case("relative", drift=(0., .075)),
    Case("common", drift=(.06, .06)),
    Case("joint", slope=(.048, -.037), drift=(0., .075), hetero=True,
         left_blur=(1., .35), right_blur=(.4, 1.25), noise=(.004, .009)),
)


def render(case, lamp, eye, d, x, y):
    """Return noiseless pixel expectations. x, y are sensor positions."""
    right = eye == 1
    s,t = case.slope if right else (0.,0.)
    offset = d + case.drift[lamp] if right else 0.
    blur = (case.right_blur if right else case.left_blur)[lamp]
    signal = np.full_like(x, .5, dtype=float)
    for a,fx,fy,phase in TERMS[lamp]:
        # X=(u+d+drift+t*y)/(1-s). Filtering in the native eye, after projection.
        k = fx/(1-s)
        l = fy + t*k
        mtf = np.exp(-2*np.pi**2*blur**2*(k*k+l*l))*np.sinc(k)*np.sinc(l)
        signal += a*case.amp[lamp]*mtf*np.cos(2*np.pi*(k*(x+offset)+l*y)+phase)
    if right:
        signal = GAIN[lamp]*signal + BIAS[lamp]
    sigma = np.full_like(signal, case.noise[lamp])
    if case.hetero:
        bad = (x+y/2 >= 0) if lamp else (x-y/2 < 0)
        sigma *= np.where(bad, 5. if right else 3., 1.)
    return case.units[lamp]*signal, case.units[lamp]*sigma


def sample(case):
    """One independent realisation per repetition, same noise across conditions."""
    rng = np.random.default_rng(SEED)
    d = np.where(np.arange(N)%2==0, .12, -.12)
    x, y = np.meshgrid(np.arange(WIDTH+2*PAD)-(WIDTH//2+PAD),np.arange(HEIGHT)-HEIGHT//2)
    signal = np.empty((N,LAMPS,2,*x.shape))
    sigma = np.empty(signal.shape[1:])
    for j in range(LAMPS):
        for eye in (0,1):
            for sign in (1,-1):
                a,b = render(case,j,eye,sign*.12,x,y)
                signal[d*sign>0,j,eye] = a
                sigma[j,eye] = b
    return signal+rng.standard_normal(signal.shape)*sigma, sigma, d
