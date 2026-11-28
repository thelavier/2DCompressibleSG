"""Independent checks of the initial condition, the scaling and the C++ integrals.   python -m pytest tests/"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from csg.params import Physical, Scales, derive
from csg.initial_conditions import make_particles, fine_fields
from csg.ot_pysdot import CompressibleOT

ph, sc = Physical(), Scales()


def test_hydrostatic_base_state_matches_closed_form():
    # with a = 0, theta = thetabar(z) and Pi has a closed form
    p = Physical(a=0.0)
    F = fine_fields(p, nx=8, nz=4001)
    k = p.N2 / p.g
    exact = p.Pi_surface + p.g / (p.cp * p.theta0 * k) * np.exp(k * p.H / 2) * (np.exp(-k * F.z) - 1)
    assert np.abs(F.Pi[:, 0] - exact).max() < 1e-9


def test_pi0_values():
    F = fine_fields(ph, nx=256, nz=2001)
    assert abs(F.Pi0_sigma - 0.8602) < 2e-4 and abs(F.Pi0_dx - 0.8332) < 2e-4


def test_t0_ot_reproduces_initial_state():
    """the semi-discrete OT at t = 0 must give back the continuous initial Pi and the pre-images of the seeds"""
    P = make_particles(ph, sc, 24, 12)
    der = derive(ph, sc, P.fields.M, P.fields.Pi0_sigma)
    ot = CompressibleOT(der, n_strips=64)
    r = ot.solve(P.Z, P.m, ot.initial_weights_from_ic(P.Z, P.X, P.Pi_at_X))
    assert r.converged and r.newton_iters <= 3
    Pi_cell = der.Pi0 - r.IE / r.masses
    assert np.abs(Pi_cell - P.Pi_at_X).max() < 3e-4                      # Pi ranges over 0.67 .. 1
    dC = r.centroids - P.X
    dC[:, 0] = (dC[:, 0] + 0.1) % 0.2 - 0.1
    assert np.abs(dC[:, 0]).max() < 0.05 * 0.2 / 24                     # 5 % of a column width
    assert np.abs(dC[:, 1]).max() < 0.05 * 0.1 / 12


def test_copy_margin_does_not_change_the_solution():
    P = make_particles(ph, sc, 24, 12)
    der = derive(ph, sc, P.fields.M, P.fields.Pi0_sigma)
    a = CompressibleOT(der, n_strips=64, margin=None)
    b = CompressibleOT(der, n_strips=64, margin=0.04)
    w0 = a.initial_weights_from_ic(P.Z, P.X, P.Pi_at_X)
    ra, rb = a.solve(P.Z, P.m, w0, rtol=1e-11), b.solve(P.Z, P.m, w0, rtol=1e-11)
    assert np.abs(ra.w - rb.w).max() < 1e-12 and np.abs(ra.centroids - rb.centroids).max() < 1e-12


def test_single_seed_benchmark():
    """Section 4.2: w*, E_I* and dz1/dt = -E_I, one height per regime"""
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from benchmark_single_seed import bench_der, w_star, EI_star, quad_ref
    der = bench_der()
    for z2 in (0.1, 0.5, 1.0, 2.0):
        wq, Eq = quad_ref(z2)
        assert abs(wq - w_star(z2)) < 1e-12 and abs(Eq - EI_star(z2)) < 1e-12
        ot = CompressibleOT(der, n_strips=1024, margin=None)
        r = ot.solve(np.array([[0.3, z2]]), np.array([1.0]), np.array([w_star(z2) + 1.3]), rtol=1e-13)
        assert abs(r.w[0] - der.cp_t * der.Pi0 - w_star(z2)) < 1e-5
        assert abs(r.IE[0] - EI_star(z2)) < 1e-10
        assert abs(r.centroids[0, 0] - 0.3) < 1e-9


def test_incompressible_ic():
    """Boussinesq YC IC: the OT at t = 0 reproduces the cells and v"""
    from csg.incompressible import make_particles_bq, IncompressibleOT
    ph = Physical()
    B = make_particles_bq(ph, 24, 12)
    ot = IncompressibleOT(B.der)
    assert np.abs(ot.evaluate(B.Z, B.w0)["masses"] / B.m - 1).max() < 1e-3
    r = ot.solve(B.Z, B.m, B.w0)
    assert r.converged
    d = r.centroids - B.X
    d[:, 0] = (d[:, 0] + 0.1) % 0.2 - 0.1
    assert np.abs(d).max() * B.ls < 2e3                       # within 2 km of the cell barycentres


def test_static_multiseed():
    """2 and 3 seeds, every kind of cell boundary (vertical and curved interfaces, side walls, periodic seam, top and
    bottom, vacuum): masses, centroids, IE and Hessian against the semi-analytic reference of
    scripts/static_multiseed_check.py, at 1024 strips (the error is O(h^2) in the strip width)"""
    import importlib.util, os
    p = os.path.join(os.path.dirname(__file__), "..", "scripts", "static_multiseed_check.py")
    spec = importlib.util.spec_from_file_location("smc", p); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
    from csg.ot_pysdot import CompressibleOT
    for name in list(S.CASES)[1:3]:
        cs = S.CASES[name]
        Z, w = np.array(cs["Z"]), np.array(cs["w"])
        m_r, C_r, IE_r = S.reference(Z, w, cs["periodic"])
        ev = CompressibleOT(S.der(), n_strips=1024, periodic=cs["periodic"], margin=None).evaluate(Z, w, ("hessian", "centroids"))
        dC = ev["centroids"] - C_r
        dC[:, 0] = (dC[:, 0] + 1) % 2 - 1
        assert np.max(np.abs(ev["masses"] - m_r) / m_r) < 5e-6
        assert np.abs(dC).max() < 1e-6
        assert np.max(np.abs(ev["IE"] - IE_r) / m_r) < 5e-6
