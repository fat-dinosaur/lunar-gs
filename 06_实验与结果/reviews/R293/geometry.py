"""Pure nominal T11 camera and light calculations. No observations."""
import numpy as np

# Selected survey coordinates, POLAR handbook v1.4, Table 4, in metres.
SUN = np.array([[1.422, -3.594, .583], [-4.109, .271, .591]])
BASE = {"A": (.301, .009), "B": (.301, 0.), "C": (.061, -.295)}
S, C = np.sin(np.deg2rad(23)), np.cos(np.deg2rad(23))


def axes(site, yaw=0.):
    r = np.array(BASE[site])
    a = np.arctan2(r[1], r[0])+np.deg2rad(yaw)
    return np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def local(site, xyz=(0., 0., 0.), yaw=0.):
    v = SUN-np.array(xyz)
    t = (v[:, :2]/v[:, 2:]) @ axes(site, yaw).T
    return t, t[1]-t[0]


def ideal(t, slope):
    """Plane-normal part of the ideal log ratio, with common denominator cancelled."""
    d = 1.-np.asarray(slope) @ t.T
    if np.any(d <= 0):
        raise ValueError("nonpositive cosine")
    return np.log(d[..., 0])-np.log(d[..., 1])


def ambiguity():
    t, _ = local("B")
    s = np.array([[.01, 0.], [-.01, 0.]])
    r = np.exp(ideal(t, s))
    p = -s[:, 0]
    a = t[0]-r[:, None]*t[1]
    q = (1.-r-a[:, 0]*p)/a[:, 1]
    return t, s, np.column_stack([p, q])


def flat(xyz):
    """Illustration only: unit isotropic near-field radiant intensities."""
    v = SUN-np.array(xyz)
    return np.log(v[0, 2]/v[1, 2])+3*np.log(np.linalg.norm(v[1])/np.linalg.norm(v[0]))


def ground(x, y, z, k):
    """Return [nominal horizontal right, forward, up] patch coordinates."""
    a = z*((x-k[0, 2])/k[0, 0])
    b = z*((y-k[1, 2])/k[1, 1])
    return np.column_stack([a, C*z-S*b, -C*b-S*z])


def tangent(r, f):
    n = np.cross(r, f)
    p = np.full_like(n[:, :2], np.nan)
    live = np.isfinite(n).all(axis=1) & (n[:, 2] < 0.)
    p[live] = -n[live, :2]/n[live, 2:]
    return p, live, live & (np.sum(p*p, axis=1) <= 1.)


def chords(x, y, z4, k, span):
    h = span//2
    r = ground(x+h, y, z4[1], k)-ground(x-h, y, z4[0], k)
    f = ground(x, y+h, z4[3], k)-ground(x, y-h, z4[2], k)
    return r, f


def plane_z(x, y, p, q, k, height=1.346):
    """Synthetic plane U = p R + q F - height."""
    u = (x-k[0, 2])/k[0, 0]
    v = (y-k[1, 2])/k[1, 1]
    return height/(C*v+S+p*u+q*(C-S*v))


def physical():
    def angle(a, b):
        return np.degrees(np.arccos(a@b/(np.linalg.norm(a)*np.linalg.norm(b))))
    print("horizontal and spatial angle in deg", angle(*SUN[:, :2]), angle(*SUN))
    for site in BASE:
        for yaw in (-10, 0, 10):
            print(site, yaw, "g", local(site, yaw=yaw)[1])
    print("flat reference changes for X=+1,-1 m", [flat((x, 0, 0))-flat((0, 0, 0)) for x in [1, -1]])
    t, a, b = ambiguity()
    print("equal-ratio slopes", a, b, "log ratios", ideal(t, a), ideal(t, b))
    print("smallest D", min((1.-v@t.T).min() for v in (a, b)))
    # A horizontal nominal plane. The true row positions of the two horizontal
    # endpoints can deviate from their assigned integer centres in opposite ways.
    k = np.array([[2073.606492738691, 0, 966.2096481323242],
                  [0, 2073.606492738691, 600.082389831543], [0, 0, 1.]])
    x, y = np.array([966]), np.array([600])
    for span in (4, 16):
        for dy in (0., .49):
            z4 = [plane_z(x+i, y+j, 0., 0., k)
                  for i, j in [(-span//2, dy), (span//2, -dy), (0, -span//2), (0, span//2)]]
            print("span, dy, apparent slope", span, dy, tangent(*chords(x, y, z4, k, span))[0])


if __name__ == "__main__":
    physical()
