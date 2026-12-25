"""Analytic counterexamples. NumPy-only two-layer row calculation, no project imports."""
import numpy as np


def tap(sigma):
    a = np.exp(-.5*(np.arange(-2, 3)/sigma)**2)
    return a/a.sum()


def blur(data, kernel, axis=0, edge="constant"):
    pad = [(0, 0)]*data.ndim
    pad[axis] = (2, 2)
    array = np.pad(data, pad, mode=edge)
    return sum(w*np.take(array, np.arange(data.shape[axis])+j, axis=axis)
               for j, w in enumerate(kernel))


def detector(data):
    for axis in (0, 1):
        data = blur(data, tap(.65), axis=axis, edge="edge")
    return data


def column_masses(z, angle):
    # Pixel and height coordinates are both in grid spacings (0.5 m each).
    x = np.arange(64)-31.5
    theta = np.deg2rad(angle)
    c = np.cos(theta)
    u = x[None, :]*c-z[:, None]*np.sin(theta)
    d = x[None, :, None]-u[:, None, :]
    nearest = np.rint(u+31.5)-31.5
    visible = abs(x[None, :, None]-nearest[:, None, :]) <= 2
    return np.sum(visible*np.exp(-.5*(d/(.5*c))**2), axis=2)


def image(z, gray, angle):
    # With |z|<.5, all samples occupy just the same two optical layers.
    assert max(abs(z)) < .5
    mass = column_masses(z, angle)
    coeff = tap(.5)
    total = blur(mass, coeff)
    incident = blur(mass*gray[:, None], coeff)
    upper = mass*(.5+z[:, None])
    tau = blur(upper, coeff)
    energy = blur(upper*gray[:, None], coeff)
    # Evaluate both alpha layers with the small-tau series of the frozen code.
    def ratio(t):
        return np.where(t < 1.e-4, 1-.5*t, -np.expm1(-t)/np.maximum(t, 1.e-4))
    brightness = ratio(tau)*energy+np.exp(-tau)*ratio(total-tau)*(incident-energy)
    return detector(brightness/np.maximum(-np.expm1(-total), 1.e-8))


def render_check(angle):
    y = np.arange(64)
    d = np.cos((2*np.pi/4)*y+.21)
    g = .4+.2*d
    K = tap(.5)
    # Pull samples along x only. Every material row is constant along x.
    base = blur(g, K)/blur(np.ones_like(g), K)
    pull = detector(np.repeat(base[:, None], 64, axis=1))
    window = np.s_[8:56, 8:56]

    def pair(t):
        return .5*(image(t*d, g, -angle)+image(t*d, g, angle))[window]

    W = column_masses(np.zeros_like(g), angle)
    cov = blur(d*g, K)-blur(d, K)*blur(g, K)
    # Inside the window the vertical kernel sums to 1, including its detector halo.
    derivative = detector(2*np.tanh(W/4)*cov[:, None])[window]
    h = 1.e-5
    numeric = (pair(h)-pair(-h))/(2*h)
    flat = np.max(abs(pair(0)-pull[window]))
    peak = np.max(abs(derivative-numeric))
    finite = pair(.125)-pair(0)
    assert flat < 1e-12 and peak < 1e-9 and derivative.min() > 0 and finite.min() > 0
    theta = np.deg2rad(angle)
    displacement = .125*np.sin(theta)
    return dict(flat_max_abs_gray=flat, first_order_min_gray_per_grid=derivative.min(),
                first_order_mean_gray_per_grid=derivative.mean(),
                first_order_mean_gray_per_m=derivative.mean()/.5,
                finite_difference_max_error=peak, amplitude_m=.0625,
                mean_absorption_change_gray=finite.mean(),
                detector_shift_per_view_max_bound_px=displacement,
                detector_shift_per_pair_max_bound_px=2*displacement,
                z_1m_per_view_px=2*np.sin(theta), z_1m_disparity_px=4*np.sin(theta),
                z_1m_inverse_grid_per_view=2*np.tan(theta))


def tests():
    # Seven gains and one large degradation, replicated at all eight switch settings.
    gain = (7*.15-.8)/8
    assert gain >= .02 and gain/3 >= .01 and 7 >= 6
    return {str(a): render_check(a) for a in (4, 16)} | {
        "averaged_adverse_cell": dict(delta_L=gain, delta_J=gain/3, wins=7,
                                      worst_single_world_delta_m=-.8)}


def domain():
    """Conservative bounds from the frozen amplitudes, not empirical generator draws."""
    wave = .18
    rock = 6*.12/np.sqrt(5)*(.8**2)
    crater_inner = .22*(1.5/.86*(1+.12*1.6)+.12*.6)
    crater_outer = .22*(.12*(1+.6*1.48)*1.5/.28+.12*.6)
    background = wave+rock
    slope = background+max(crater_inner, crater_outer)
    z_max = .18/(2*np.pi/26)+.12*.8+.1*12
    ray = np.deg2rad(16)
    sun = np.deg2rad(52)
    jmin = np.cos(ray)-np.sin(ray)*slope
    mu_min = (np.sin(sun)-np.cos(sun)*slope)/np.sqrt(1+slope*slope)
    bg_min = (np.sin(sun)-np.cos(sun)*background)/np.sqrt(1+background**2)
    albedo_max = (.335+.105)/bg_min
    reach = 1.6+1.1*6.
    assert slope < .87 and z_max < 3 and jmin > 0 and mu_min > 0 and albedo_max < 1
    assert reach < 23.5*.5 and .5/np.sqrt(2) < min(.12*4, .25*4)
    return dict(wave_gradient=wave, rock_gradient=rock, crater_inner_gradient=crater_inner,
                crater_outer_gradient=crater_outer, combined_gradient=slope,
                absolute_elevation_cap_m=z_max, minimum_projection_derivative=jmin,
                minimum_sun_cosine=mu_min, maximum_painted_albedo=albedo_max,
                ring_extent_m=reach, scoring_window_half_m=23.5*.5)
