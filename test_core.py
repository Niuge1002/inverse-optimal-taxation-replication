"""Unit tests (run: python3 tests/test_core.py).  Checks analytic partial moments against
numerical quadrature and that the inverse estimator recovers a known elasticity."""
import os, sys
import numpy as np
from scipy import integrate
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from iot2_core import *

def test_moments():
    worst = 0.0
    for kind in ("sm", "dagum", "ln"):
        for d51, d95 in ((1.6, 1.7), (1.9, 2.1), (2.4, 2.3)):
            D, err, bd = make_dist(kind, d51, d95)
            for m in (-1.0, -0.5, 1.0):
                if not D.moment_exists(m):
                    continue
                for z0 in (0.2, 1.0, 3.0):
                    num = integrate.quad(lambda t: t ** m * D.pdf(t), z0, np.inf, limit=500)[0]
                    worst = max(worst, abs(D.upper_moment(m, z0)[0] / num - 1))
    assert worst < 1e-6, worst
    return worst

def test_recovery():
    D, _, _ = make_dist("sm", 1.8, 1.9)
    z = np.arange(50, 251) / 100 * D.mean()
    e_true = 0.3
    x = (1 - Gbar_rg(D, z)) / (e_true * D.alpha(z))
    tau = x / (1 + x)
    r, _ = fit_all(D, z, tau, D.pdf(z))
    assert abs(r["e_RG"] - e_true) < 1e-8 and r["lossX_RG"] < 1e-12
    assert abs(r["nu_POW"] - 1.0) < 1e-9, r["nu_POW"]
    assert r["lam_MIXMPM"] == 0.0 and r["lam_MIXSRC"] == 0.0
    return r["e_RG"], r["nu_POW"]

def test_sm_exact():
    for d51, d95 in ((1.6, 1.7), (2.0, 2.2)):
        D, err, bd = make_dist("sm", d51, d95)
        q = D.quantile([0.1, 0.5, 0.9])
        assert abs(q[1] - 1) < 1e-9 and abs(q[1] / q[0] - d51) < 1e-8 and abs(q[2] / q[1] - d95) < 1e-8
    return True

if __name__ == "__main__":
    print("moments max rel. error", test_moments())
    print("recovery (e, nu)", test_recovery())
    print("SM exact fit", test_sm_exact())
    print("ALL TESTS PASSED")
