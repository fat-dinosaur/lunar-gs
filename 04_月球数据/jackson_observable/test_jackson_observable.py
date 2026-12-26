"""Independent numerical checks. No access to imagery, heights or model outputs."""
from layout import (HERE, REV, PLAN, ALLOWED, SPECS, load, public, sha, np, csv, lattice,
                    footprints, rank_graph, local, principal)
import json
from unittest import TestCase
from scipy.integrate import quad
from threadpoolctl import threadpool_info
import waves
from continuous import capability

TOL = 1.e-8


def read(name, study=None):
    with (HERE/name).open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if study is None or r["study"] == study]


def close(a, b):
    np.testing.assert_allclose(a, b, atol=TOL, rtol=0.)


def residual(g, data, mode="joint", keep=None):
    """Direct WLS solve with no basis reuse from the scan, supports several wave columns."""
    if mode == "raw":
        return data
    keep = np.ones(len(data), bool) if keep is None else keep
    x = {"joint": np.column_stack([g.channel, g.d]), "orbit_tilt": g.d}.get(mode, g.channel)
    result = np.zeros_like(data)
    group = (g.gs.values() if mode == "site_free" else
             [np.arange(len(data))] if mode == "beam" else g.gt.values())
    for rows in group:
        pick = rows[keep[rows]]
        if not len(pick):
            continue
        a = x[pick]*np.sqrt(g.w[pick, None])
        result[pick] = data[pick]-a@np.linalg.lstsq(a, data[pick], rcond=1.e-10)[0]
    return result


def phase_data(g, fp, wl, az, phi):
    e, n = lattice.T
    x, y = np.sin(np.radians(az)), np.cos(np.radians(az))
    t = (e[:, None]*x+n[:, None]*y)*2*np.pi/wl+np.radians(phi)
    endpoints = fp@np.cos(t)
    return (endpoints[g.b]-endpoints[g.a])*np.sqrt(g.w[:, None])


class PublicDesign(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = [(g, footprints(g.xy)) for g in map(load, SPECS)]

    def test_lock_and_count(self):
        self.assertTrue(all(t["num_threads"] == 1 for t in threadpool_info()))
        meta = json.loads((HERE/"geometry.json").read_bytes())
        self.assertEqual(meta["snapshot"], REV)
        self.assertEqual(meta["plan_sha256"], PLAN)
        self.assertEqual(meta["inputs"], {k: sha(public(k)) for k in ALLOWED})
        with self.assertRaises(ValueError):
            public("unlisted")
        for g, fp in self.cases:
            close(g.w.sum(), 1.)
            for ix in g.gt.values():
                close(g.w[ix].sum(), 1/len(g.gt))
            self.assertEqual(len(g.used), {"E008": 1266, "E014": 3133}[g.name])
            rank = rank_graph(g.a, g.b)
            self.assertEqual(rank, len(g.used)-len(g.gf))
            self.assertEqual(rank, sum(np.linalg.matrix_rank(g.channel[ix]) for ix in g.gf.values()))
            close(g.channel.sum(axis=1), 0.)
            np.testing.assert_array_equal(g.point_orbit[g.a], g.point_orbit[g.b])
            close(g.max_reprojection_m, meta["geometry"][g.name]["max_reprojection_m"])

    def test_direction_toy_and_groups(self):
        self.assertEqual(principal(np.array([[0., 1.], [0., 2.]]))[0], 1)
        close(principal(np.eye(2))[2], 1.)
        self.assertEqual(rank_graph([1, 2, 1], [2, 3, 3]), 2)
        close(local([179.999, 0], [-179.999, 0])[0], 1737400*np.radians(.002))
        for g, _ in self.cases:
            rows = read("directions.csv", g.name)
            for level in ("site", "frame", "orbit", "channel"):
                part = [r for r in rows if r["level"] == level]
                close(sum(float(r["mass"]) for r in part), 1.)
                total = sum(float(r["mass"])*(float(r["s1_m"])**2+float(r["s2_m"])**2) for r in part)
                close(total, g.w@np.sum(g.d**2, axis=1))
            for row in rows:
                close(float(row["s2_m"])*np.sqrt(float(row["mass"])), float(row["s2_zero_filled_m"]))
                if row["level"] == "frame":
                    self.assertEqual(int(row["independent_after_channel"]), 0)

    def test_geodesic(self):
        meta = json.loads((HERE/"geometry.json").read_bytes())["geometry"]
        for g, _ in self.cases:
            # Direct haversine on each pair from distinct orbits.
            best = np.inf
            n100 = 0
            for t in g.gt:
                p = np.radians(g.sky[g.used[g.point_orbit[g.used] == t]])
                q = np.radians(g.sky[g.used[g.point_orbit[g.used] > t]])
                if not len(q):
                    continue
                dl, dp = (p[:, None]-q).T
                z = np.sin(dp/2)**2+np.cos(p[:, 1])*np.cos(q[:, 1, None])*np.sin(dl/2)**2
                dist = 3474800*np.arcsin(np.sqrt(z))
                best = min(best, dist.min())
                n100 += (dist <= 100).sum()
            close(best, meta[g.name]["same_spots"]["min_m"])
            self.assertEqual(n100, meta[g.name]["same_spots"]["pairs_100m"])
            self.assertTrue(all(int(r["multitrack"]) == 0 for r in read("neighborhoods.csv", g.name)))

    def test_kernel_and_point_zeros(self):
        for wl in (2., 4., 12., 24., 64.):
            # Integrate slices of the disk for a pure cosine, no Bessel identities.
            f = lambda t: 2*np.cos(t)**2*np.cos(5*np.pi*np.sin(t)/wl)/np.pi
            close(quad(f, -np.pi/2, np.pi/2, epsabs=1.e-12)[0], waves.disk(wl))
        k = waves.vectors(12., [0., 90.])
        close(np.exp(1j*(np.array([[12., 0.], [0., 24.]])@k)), 1.)
        close(np.exp(1j*(np.array([[6., 0.]])@k)), [[1., -1.]])
        for g, fp in self.cases:
            self.assertGreaterEqual(fp.data.min(), 0.)
            close(fp@(4.+lattice@[2., -3.]), 4.+g.xy@[2., -3.])

    def test_phases_and_nuisance(self):
        rng = np.random.default_rng(14163)
        for g, fp in self.cases:
            az = rng.uniform(0, 180, 5)
            wl = 27.5
            x, y = waves.weighted(g, fp, waves.vectors(wl, az), False)
            close(x, phase_data(g, fp, wl, az, 0.))
            close(y, phase_data(g, fp, wl, az, 90.))
            ops, _ = waves.operators(g, fp)
            scores, local_low, _ = waves.gains(g, ops, x, y)
            for mode in waves.MODES:
                phase_groups = dict(orbit_phase=g.gt, site_phase=g.gs, site_free=g.gs).get(mode)
                nuisance = mode if mode in ops else "raw"
                a, b = np.split(residual(g, np.column_stack([x, y]), nuisance), 2, axis=1)
                lo, hi, phi = scores[mode]
                if phase_groups:
                    grouped = []
                    for ix in phase_groups.values():
                        mat = np.stack([a[ix].T, b[ix].T], axis=2)
                        s = np.linalg.svd(mat, compute_uv=False)
                        grouped.append(np.pad(s, ((0, 0), (0, 2-s.shape[1]))))
                    close(np.linalg.norm(grouped, axis=0), np.column_stack([hi, lo]))
                    if mode == "site_phase":
                        close(local_low, np.array(grouped)[:, :, 1])
                else:
                    close(np.linalg.svd(np.stack([a.T, b.T], axis=2), compute_uv=False), np.column_stack([hi, lo]))
                    trial = phase_data(g, fp, wl, az, phi)
                    close(np.linalg.norm(residual(g, trial, mode), axis=0), lo)
            close(residual(g, np.sqrt(g.w[:, None])*np.column_stack([g.d, g.channel])), 0.)

    def test_mass_and_weakest(self):
        for g, _ in self.cases:
            loc = read("local.csv", g.name)
            for r in read("mass.csv", g.name):
                cur = [i for i in loc if i["wavelength_m"] == r["wavelength_m"]]
                if not cur:
                    continue
                self.assertEqual(len(cur), len(g.gs))
                for tag in ("", "free_"):
                    w = np.array([float(i["mass"]) for i in cur])
                    c = np.array([float(i[tag+"conditional"]) for i in cur])
                    z = np.array([float(i[tag+"zero_filled"]) for i in cur])
                    close(c*np.sqrt(w), z)
                    close(np.linalg.norm(z), float(r["local_min_"+tag+"combined"]))
                    close(w[c < .1].sum(), float(r["weak_"+tag+"mass"]))

    def test_cover_independent_samples(self):
        rng = np.random.default_rng(14163)
        for g, fp in self.cases:
            rows = read("cover.csv", g.name)
            self.assertEqual(len(rows), 38)
            def vec(key):
                return np.array([float(r[key]) for r in rows])
            wl, az, phase = map(vec, ("sampled_m", "sampled_deg", "sampled_phase"))
            self.assertTrue(np.all((wl >= vec("short_m")-TOL) & (wl <= vec("long_m")+TOL)))
            trial = residual(g, phase_data(g, fp, wl, az, phase))
            close(np.linalg.norm(trial, axis=0), vec("sample_upper"))
            a = residual(g, phase_data(g, fp, wl, az, 0.))
            b = residual(g, phase_data(g, fp, wl, az, 90.))
            close(np.linalg.svd(np.stack([a.T, b.T], axis=2), compute_uv=False)[:, 1], vec("sample_upper"))
            ev, lip = capability(g, fp)
            f = rng.uniform(-1/24, 1/24, (50, 2))
            delta = rng.normal(0., .0001, size=f.shape)
            self.assertTrue(np.all(abs(ev(f)[:, 0]-ev(f+delta)[:, 0]) <= lip*np.linalg.norm(delta, axis=1)+TOL))
            for r in rows:
                if r["decision"] == "weak_witness":
                    self.assertLess(float(r["sample_upper"]), .1)
                elif r["decision"] == "strong":
                    self.assertGreater(float(r["proved_lower"]), .1)
                    self.assertLessEqual(float(r["proved_lower"]), float(r["sample_upper"]))
                else:
                    self.fail("unresolved cover")

    def test_control_reprojection(self):
        # E008 historical planar design uses the published EN coordinates. Replay the same weak
        # witnesses using lon/lat reprojected as in the image-stage grid, without reoptimizing.
        g = load("E008")
        xy = np.array([local(g.centers[j], p) for j, p in zip(g.point_site, g.sky, strict=True)])
        g.d = xy[g.b]-xy[g.a]
        row = read("cover.csv", g.name)
        def col(k):
            return np.array([float(t[k]) for t in row])
        z = phase_data(g, footprints(xy), col("sampled_m"), col("sampled_deg"), col("sampled_phase"))
        rms = np.linalg.norm(residual(g, z), axis=0)
        self.assertLess(max(rms), .1)
        close(max(abs(rms-col("sample_upper"))), 2.1892209711264765e-05)

    def test_spectral_report(self):
        for g, fp in self.cases:
            rows = read("spectra.csv", g.name)
            self.assertEqual(len(rows), 80*8*3)
            az = np.arange(360)*.5
            for wl in [4., 24., 64.]:
                z = np.hstack([phase_data(g, fp, wl, a, phase) for phase in (0., 90.)
                               for a in np.split(az, 6)])
                for mode in ("raw", "joint"):
                    a, b = np.split(residual(g, z, mode), 2, axis=1)
                    hi, lo = np.linalg.svd(np.stack([a.T, b.T], axis=2), compute_uv=False).T
                    record, = [r for r in rows if r["nuisance"] == mode and r["kernel"] == "p1d5"
                               and float(r["wavelength_m"]) == wl]
                    close(lo.min(), float(record["min_gain"]))
                    close(hi.max(), float(record["max_high"]))
                    polar = [float(r[mode]) for r in read("polar.csv", g.name) if float(r["wavelength_m"]) == wl]
                    close(lo[::2], polar)

    def test_deleted_rows(self):
        for g, fp in self.cases:
            for r in read("drop.csv", g.name):
                if r["mode"] != "joint" or r["wavelength_m"] != "24":
                    continue
                if r["deletion"] == "orbit":
                    keep = g.track != int(r["key"])
                elif r["deletion"] == "channel":
                    keep = g.channel[:, int(r["key"])-1] == 0
                else:
                    keep = (g.cat == "3-4") == (r["deletion"] == "keep_pair")
                trial = phase_data(g, fp, 24., float(r["weak_deg"]), float(r["phase"]))
                z = np.linalg.norm(residual(g, trial, keep=keep))
                close(z, float(r["zero_filled"]))
                close(z/np.sqrt(g.w[keep].sum()), float(r["conditional"]))

    def test_saved_null_replay(self):
        # Inverse discrete Fourier transform from saved coefficients; independent of packet.basis().
        demo = json.loads((HERE/"witness.json").read_bytes())
        for g, fp in self.cases:
            for prefix in ("", "shared_", "interior_"):
                shared = bool(prefix)
                rows = read(prefix+"coefficients.csv", g.name)
                spec = np.zeros((128, 128), complex)
                for r in rows:
                    e, n = int(r["k_e"]), int(r["k_n"])
                    self.assertTrue(9 <= e**2+n**2 <= 256)
                    c = (float(r["cosine"])-1j*float(r["sine"]))/np.sqrt(2.)
                    spec[-n, e] = c
                    spec[n, -e] = c.conjugate()
                self.assertEqual(len(rows)*2, 772)
                arr = np.fft.fftshift(np.fft.ifft2(spec, norm="forward")).real
                sheet = np.pad(arr, ((0, 1), (0, 1)), mode="wrap").ravel()
                pts = np.arange(len(g.xy)) if shared else np.flatnonzero(g.point_site == g.ids.index(rows[0]["window"]))
                self.assertLess(np.max(abs(fp[pts]@sheet)), TOL)
                if shared:
                    close(abs(arr).max(), 1.)
                    info = read(prefix[:-1]+".csv", g.name)[0]
                    close(np.mean(arr**2)**.5, float(info["rms_grid"]))
                    if prefix == "interior_":
                        pos = [float(info["east_m"]), float(info["north_m"])]
                        self.assertLessEqual(np.linalg.norm(pos), 48.)
                        close((footprints([pos])@sheet)[0], float(info["d5_peak1"]))
                        close(abs(fp@sheet).max(), float(info["max_spot"]))
                        inside = np.linalg.norm(lattice, axis=1).reshape(129, 129)[:-1, :-1] <= 48.
                        close(np.sum(arr[inside]**2)/np.sum(arr**2), float(info["energy_r48"]))
                else:
                    close(np.mean(arr**2), 1.)
                    close((footprints([[0., 0.]])@sheet)[0]/abs(arr).max(), demo[g.name]["demo"]["center_peak1"])
            records = read("packet.csv", g.name)
            self.assertEqual(len(records), len(g.gs))
            self.assertEqual(sum(int(i["null_dim"]) for i in records), demo[g.name]["independent_null_numeric"])
            self.assertLess(max(float(i["max_abs_spot"]) for i in records), TOL)
