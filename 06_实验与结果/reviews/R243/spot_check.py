"""Post-run numerical check, finite rendering and direct joint least squares."""
from audit import image_columns, noise_check, project, take, windows, np

POINTS = ((40, 8), (79, 47), (64, 47), (88, 54), (119, 87))


def forward(seed, a, u, v, h):
    # Native 7x7 patch plus 2 px halo per side. Explicit separable convolution.
    r = np.arange(-16, 17)/3
    x, y = np.meshgrid(u+r, v+r)
    gen = np.random.default_rng(seed)
    angle, phase = gen.uniform(0, 2*np.pi, (2, 16))
    freq = 2*np.pi / gen.uniform(3.5, 15., 16)
    w = np.arange(11)[None, :] - np.arange(7)[:, None]-2
    filt = np.where(abs(w) <= 2, np.exp(-.5*(w/.45)**2), 0.)
    filt /= filt.sum(axis=1, keepdims=True)

    def eye(xx):
        z = np.zeros_like(xx)
        for theta, phi, k in zip(angle, phase+h[5:], freq):
            z += np.cos(k*(xx*np.cos(theta)+y*np.sin(theta))+phi)
        raw = .45+.36*np.tanh(.25*z)
        avg = raw.reshape(11, 3, 11, 3).mean((1, 3))
        return filt@avg@filt.T

    t, sx, sy, g, b = h[:5]
    back = x.copy()
    for _ in range(24):
        dist2 = (back-79.5)**2 + (y-47.5)**2
        d = 960/(30+a*np.maximum(0., 1-dist2/256)**2)
        back = (x-32)+d+t+sx*(back-u)+sy*(y-v)
    return np.stack([eye(x), (1+g)*eye(back)+b]).ravel()


def check():
    win = windows(3)
    picks = [(v-8)*80+u-40 for u, v in POINTS]
    errors = []
    for seed in (47001, 47012):
        for amp in (0., 1.2):
            mu, jac = map(np.stack, zip(*(image_columns(seed, amp, right) for right in (False, True))))
            e = take(noise_check(seed, amp, mu), win, picks)
            m = take(mu, win, picks)
            a = take(jac, win, picks)
            for i, (u, v) in enumerate(POINTS):
                ana = np.delete(a[i], 5, axis=1)
                ana[:, 1] -= (u-79.5)*ana[:, 0]
                ana[:, 2] -= (v-47.5)*ana[:, 0]
                r = project(ana[None, :, 0], ana[None, :, 1:])[0].ravel()
                norm2 = r@r
                delta = (r@e[i])/norm2

                def render(h):
                    return forward(seed, amp, u, v, h)

                step = 1e-5
                fd = np.stack([(render(h)-render(-h))/(2*step) for h in step*np.eye(21)], 1)
                solve, _, rank, _ = np.linalg.lstsq(fd, np.eye(98), rcond=1e-10)
                assert rank == 21
                errors.append([np.max(abs(render(np.zeros(21))-m[i])),
                               np.max(np.linalg.norm(fd-ana, axis=0)/np.linalg.norm(ana, axis=0)),
                               abs(norm2*(solve[0]@solve[0])-1), abs(solve[0]@e[i]-delta)])
    worst = np.max(errors, axis=0)
    print(len(errors), "patches; maxima: mean absolute discrepancy, column relative norm,"
          " relative variance discrepancy, step absolute discrepancy (px)")
    print(*worst)
    assert np.all(worst < [1.e-12, 1.e-5, 1.e-5, 1.e-6])


if __name__ == "__main__":
    check()
