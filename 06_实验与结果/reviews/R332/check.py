"""R332. Pure scalar probes with synthetic parameters, no image or model I/O."""

from math import exp, isclose, log1p, pi, sqrt


def ray_amplitude(z, axial_std):
    """One isolated white ellipsoid at (0,0,z), right eye at (b,0,0)."""
    f, b, w = 100.0, 0.12, 0.30
    projected_center = -f*b/z
    variance = w**2 + (f*b*axial_std/z**2)**2
    return 0.8 * exp(-0.5*(-2.48-projected_center)**2 / variance)


def ray_check():
    near0, near1, far = (ray_amplitude(4, 0.04), ray_amplitude(4, 0.4),
                         ray_amplitude(6, 0.04))
    losses = [(a-0.36)**2 for a in (near0, near1, far)]
    assert losses[1] < losses[2] < losses[0]
    print("right amplitudes (near thin, near thick, far)", *map("{:.9f}".format, (near0, near1, far)))
    print("squared errors", *map("{:.9f}".format, losses))


def gradient_check():
    # Independent squared losses in screen coordinates. Different anchors
    # describe the SAME current centers, but different update directions.
    def partials(anchor, target_r):
        h = 1e-5

        def losses(delta):
            return ((1 + anchor*delta)**2/2,
                    (-1 - (1-anchor)*delta - target_r)**2/2)

        return tuple((p-m)/(2*h) for p, m in zip(losses(h), losses(-h)))

    pinned, agree, conflict = partials(0, 0), partials(0.5, 0), partials(0.5, -2)
    for pair, want in zip((pinned, agree, conflict), ((0, 1), (0.5, 0.5), (0.5, -0.5))):
        assert all(isclose(g, v, abs_tol=1e-10) for g, v in zip(pair, want))
    print("finite differences (pinned, agree, conflict)",
          *[tuple(round(v, 8) for v in g) for g in (pinned, agree, conflict)])


def signed_direction_check():
    # Two screen contributions per eye: (x,0) and (0,2).
    r = 0.25
    rows = []
    for x in (1, -1):
        # The left screen sum is always (1,2). Reflect only the right x.
        dot = x + 4 - r*r*x
        projected_product = -r*r*x
        dcc_norm = sqrt(x*x + 1)/2
        abs_norm = sqrt(x*x+4)
        gcr = abs_norm/(abs(x)+2)  # unregularized for this diagnostic
        rows.append((dot, projected_product, dcc_norm, abs_norm, gcr))
        print(f"world_dot={dot:.4f} axial_product={projected_product:.4f}")
    assert all(row[0] > 0 for row in rows)
    assert rows[0][1] < 0 < rows[1][1]
    assert rows[0][2:] == rows[1][2:]


def split_check():
    # 1D axial marginal of a unit Gaussian. Other axes are untouched.
    for t in (sqrt(2/pi), sqrt(3/4), 0.95):
        var = 1-t*t
        m1 = sum(m/2 for m in (-t, t))
        m2 = sum((m*m+var)/2 for m in (-t, t))
        peak_mass = 0.75/(2*sqrt(var))
        transverse = exp(-t*t/(2*var))/sqrt(var)
        assert var > 0 and m1 == 0 and isclose(m2, 1)
        assert 0 < transverse < 1
        print(f"t={t:.9f} m1={m1:g} m2={m2:g} child_peak={peak_mass:.9f} transverse={transverse:.9f}")
    assert peak_mass > 1

    a = 0.75
    child = 1-sqrt(1-a)
    g = 0.5
    delta = 1-(1-child*g)**2-a*g
    tau = -log1p(-a)
    assert isclose(delta, 0.0625)
    assert isclose(exp(-tau*g), exp(-tau*g/2)**2)
    print(f"peak composite error at g=0.5 {delta:.9f}, coincident Beer T={exp(-tau*g):.9f}")


def covariance_check():
    # Equal in both rectified projections despite different axial variances.
    r = 0.25
    base = (1.0, 1.0, 1.0)
    altered = (1-r*r/2, 1.0, 1.5)

    def projected(diagonal, slope):
        x, y, z = diagonal
        return x+slope*slope*z, y  # both off-diagonal entries are zero

    assert min(altered) > 0
    for slope in (-r, r):
        assert projected(base, slope) == projected(altered, slope) == (1.0625, 1)
    assert projected(base, 0) != projected(altered, 0)
    print("matched dual-eye variances", projected(altered, r),
          "central third eye", projected(base, 0), projected(altered, 0))


def literature_check():
    # Isolated, coincident, unfiltered N=2 relocation, old width 1.
    a = 0.75
    b = 1-sqrt(1-a)
    ratio = a/(2*b-b*b/sqrt(2))
    mass1 = ratio*(2*b-b*b/sqrt(2))/a
    mass2 = ratio**2*(2*b-b*b/2)/a
    assert isclose(mass1, 1) and not isclose(mass2, 1)
    print(f"MCMC width={ratio:.9f} integrated 1D={mass1:.9f} 2D={mass2:.9f}")
    # Independent scalar implication of the pinned Vol3DGS conversion
    # pair, with positive scales, identity activation roundtrip, no clips.
    factor = 0.99
    adjusted = 1-sqrt(1-factor*a)/factor
    assert 0 < adjusted < 0.99999
    child_fraction = log1p(-factor*adjusted)/log1p(-factor*a)
    assert 0 < child_fraction < 0.5 < 1.6*child_fraction
    print(f"Vol3DGS scalar child/original density for same size={child_fraction:.9f}"
          f" or shrunk={1.6*child_fraction:.9f}")


if __name__ == "__main__":
    ray_check()
    gradient_check()
    signed_direction_check()
    split_check()
    covariance_check()
    literature_check()
