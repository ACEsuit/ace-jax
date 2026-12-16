import jax
import numpy as np
import pytest
import scipy.linalg as sla

jax.config.update("jax_enable_x64", True)


def _problem(seed=0, n=40, sizes=(3, 5, 60, 2, 80, 4), n_var=12, spread=(-8, 16)):
    """Weighted fixed rows in clusters, prior rows diag(sqrt(lambda)) with prior variances 1/lambda spanning
    10^spread (an ARD prior), and variable rows with cluster labels (-1: none)."""
    rng = np.random.default_rng(seed)
    scale = np.logspace(0, 3, n)                         # badly scaled columns, as basis functions are
    P = [rng.normal(size=(m, n)) * scale for m in sizes]
    y = [rng.normal(size=m) for m in sizes]
    lam = 10.0 ** -rng.uniform(*spread, size=n)
    U = rng.normal(size=(n_var, n)) * scale
    t = rng.normal(size=n_var)
    cl = rng.integers(-1, len(sizes) + 1, size=n_var)   # also a cluster (len(sizes)) with variable rows only
    return P, y, lam, U, t, cl


def _explicit(P, y, lam, U, t, cl, drop=None, swap=None):
    """theta of the stacked system [diag sqrt(lam); fixed rows; variable rows] by one QR (no Gram): the reference."""
    n = len(lam)
    keep = [k for k in range(len(P)) if k != drop]
    vm = (cl != drop) if drop is not None else np.ones(len(t), bool)
    A = [np.diag(np.sqrt(lam))] + [P[k] for k in keep] + [U[vm]]
    b = [np.zeros(n)] + [y[k] for k in keep] + [t[vm]]
    if swap is not None:
        idx, Un, tn = swap
        vm2 = vm.copy()
        vm2[idx] = False
        A[-1], b[-1] = U[vm2], t[vm2]
        A.append(Un); b.append(tn)
    Q, R = np.linalg.qr(np.concatenate(A))
    return sla.solve_triangular(R, Q.T @ np.concatenate(b))


def _lco(P, y, lam, big=(2, 4), check=2, **kw):
    from ace_jax.fit.linear.refit import Factor, LeaveClusterOut
    n = len(lam)
    base = Factor.empty(n).add(np.diag(np.sqrt(lam)), np.zeros(n))
    leaves = {k: Factor.empty(n).add(P[k], y[k]) for k in big}
    small = {k: (P[k], y[k]) for k in range(len(P)) if k not in big}
    return LeaveClusterOut(base, leaves, small, check=check, log=lambda *a: None, **kw)


def test_solve_and_every_leave_out_match_explicit_refits():
    P, y, lam, U, t, cl = _problem()
    lco = _lco(P, y, lam)
    th, f = lco.solve(U, t)
    np.testing.assert_allclose(th, _explicit(P, y, lam, U, t, cl), rtol=1e-9)
    assert [lco.route(k) for k in range(7)] == ["woodbury", "woodbury", "complement", "woodbury", "complement",
                                                 "woodbury", "woodbury"]
    for k in range(len(P) + 1):
        ref = _explicit(P, y, lam, U, t, cl, drop=k)
        got = lco.without(k, U, t, cl, fit=(th, f))
        assert np.linalg.norm(got - ref) <= 1e-8 * np.linalg.norm(ref - th), k
    for k in lco.checks:                                 # both routes on the checked clusters
        ref = _explicit(P, y, lam, U, t, cl, drop=k)
        got = lco.without(k, U, t, cl, route="complement")
        assert np.linalg.norm(got - ref) <= 1e-8 * np.linalg.norm(ref - th)


def test_no_variable_rows_and_swap():
    P, y, lam, U, t, cl = _problem(1)
    lco = _lco(P, y, lam)
    th, _ = lco.solve()
    np.testing.assert_allclose(th, _explicit(P, y, lam, U[:0], t[:0], cl[:0]), rtol=1e-9)
    # a variable row of no cluster replaced for the refit without cluster 0 (an intercept row rebuilt without it)
    i = int(np.flatnonzero(cl == -1)[0])
    swap = ([i], U[i:i + 1] * 0.5 + 1.0, t[i:i + 1] - 0.3)
    th, f = lco.solve(U, t)
    for k, route in ((0, "woodbury"), (0, "complement"), (2, "complement")):
        ref = _explicit(P, y, lam, U, t, cl, drop=k, swap=swap)
        got = lco.without(k, U, t, cl, swap=swap, fit=(th, f), route=route)
        assert np.linalg.norm(got - ref) <= 1e-8 * np.linalg.norm(ref - th), (k, route)


def _decimal_solve(rows, rhs, lam, digits=50):
    """theta of (diag(lam) + X^T X) theta = X^T y in `digits`-digit decimal arithmetic: the exact solution of
    the float64 data (cond(A) ~ 1e22 here loses nothing at 50 digits)."""
    from decimal import Decimal as D, localcontext
    with localcontext() as ctx:
        ctx.prec = digits
        n = len(lam)
        X = [[D(float(v)) for v in r] for r in rows]
        A = [[D(0)] * n for _ in range(n)]
        b = [D(0)] * n
        for i in range(n):
            A[i][i] = D(float(lam[i]))
        for r, yv in zip(X, [D(float(v)) for v in rhs]):
            for i in range(n):
                b[i] += r[i] * yv
                for j in range(i, n):
                    A[i][j] += r[i] * r[j]
        for i in range(n):
            for j in range(i):
                A[i][j] = A[j][i]
        for c in range(n):                               # Gaussian elimination, partial pivoting
            p = max(range(c, n), key=lambda q: abs(A[q][c]))
            A[c], A[p], b[c], b[p] = A[p], A[c], b[p], b[c]
            for q in range(c + 1, n):
                m = A[q][c] / A[c][c]
                for j in range(c, n):
                    A[q][j] -= m * A[c][j]
                b[q] -= m * b[c]
        x = [D(0)] * n
        for i in range(n - 1, -1, -1):
            x[i] = (b[i] - sum(A[i][j] * x[j] for j in range(i + 1, n))) / A[i][i]
        return np.array([float(v) for v in x])


def test_ard_conditioning_where_gram_subtraction_fails():
    """Prior variances over 1e-8 .. 1e16 and nearly rank-deficient rows, cond(R) ~ 2e11: both routes keep the
    digits of an explicit QR refit against a 50-digit reference; subtracting the cluster's Gram from A
    (A - X_k^T X_k, the route this replaces) loses ~1e4 times more."""
    rng = np.random.default_rng(1)
    n, sizes, r = 40, (3, 5, 60, 2, 80, 4), 25
    B = rng.normal(size=(r, n)) * np.logspace(0, 5, n)
    P = [rng.normal(size=(m, r)) @ B + 1e-7 * rng.normal(size=(m, n)) for m in sizes]
    y = [rng.normal(size=m) for m in sizes]
    lam = 10.0 ** -rng.uniform(-8, 16, size=n)
    U, t, cl = rng.normal(size=(12, r)) @ B, rng.normal(size=12), rng.integers(-1, 7, size=12)
    lco = _lco(P, y, lam, big=(2, 4))
    th, f = lco.solve(U, t)
    assert np.linalg.cond(f.R) > 1e11
    th_ref = _decimal_solve(np.concatenate(P + [U]), np.concatenate(y + [t]), lam)
    A = np.diag(lam) + sum(p.T @ p for p in P) + U.T @ U
    b = sum(p.T @ q for p, q in zip(P, y)) + U.T @ t
    ours, gram = [], []
    for k in (2, 4, 0):                                  # complement, complement, Woodbury
        m, keep = cl == k, [j for j in range(len(P)) if j != k]
        ref = _decimal_solve(np.concatenate([P[j] for j in keep] + [U[~m]]),
                             np.concatenate([y[j] for j in keep] + [t[~m]]), lam)
        d = np.linalg.norm(ref - th_ref)
        ours.append(np.linalg.norm(lco.without(k, U, t, cl, fit=(th, f)) - ref) / d)
        g = np.linalg.solve(A - P[k].T @ P[k] - U[m].T @ U[m], b - P[k].T @ y[k] - U[m].T @ t[m])
        gram.append(np.linalg.norm(g - ref) / d)
    assert max(ours) < 1e-6                              # measured 2.4e-7 (explicit QR refits: 1-2e-8)
    assert min(gram) > 1e3 * max(ours)                   # measured 1.5e-3 .. 6.9e-2


def test_disk_store_and_memory_limit(tmp_path):
    from ace_jax.fit.linear.refit import memory_gib
    P, y, lam, U, t, cl = _problem(3)
    a = _lco(P, y, lam)
    b = _lco(P, y, lam, directory=str(tmp_path / "lco"))
    assert (tmp_path / "lco" / "complement_R.npy").exists()
    fit_a, fit_b = a.solve(U, t), b.solve(U, t)
    for k in range(len(P)):
        np.testing.assert_array_equal(a.without(k, U, t, cl, fit=fit_a), b.without(k, U, t, cl, fit=fit_b))
    n_rows = sum(len(q) for k, q in enumerate(y) if k not in (2, 4))
    assert a.gib == pytest.approx(memory_gib(4, len(lam), n_rows))
    with pytest.raises(MemoryError, match="max_gib"):
        _lco(P, y, lam, max_gib=1e-9)


def test_check_routes():
    P, y, lam, U, t, cl = _problem(4)
    lco = _lco(P, y, lam, check=3)
    rel = lco.check_routes(U, t, cl)
    assert sorted(rel) == lco.checks == [0, 1, 3]
    assert max(rel.values()) < 1e-8
    with pytest.raises(RuntimeError, match="inaccurate"):
        lco.check_routes(U, t, cl, tol=-1.0)


def test_complements_match_direct_factors():
    from ace_jax.fit.linear.refit import Factor, complements
    rng = np.random.default_rng(5)
    n = 12
    base = Factor.empty(n).add(np.eye(n), np.zeros(n))
    rows = [(rng.normal(size=(m, n)), rng.normal(size=m)) for m in (3, 20, 1, 7)]
    leaves = [Factor.empty(n).add(*r) for r in rows]
    comp, full = complements(base, leaves)
    for i in range(len(rows)):
        direct = base
        for j, r in enumerate(rows):
            if j != i:
                direct = direct.add(*r)
        np.testing.assert_allclose(comp[i].solve(), direct.solve(), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(comp[i].R.T @ comp[i].R, direct.R.T @ direct.R, rtol=1e-10, atol=1e-10)
    allr = base
    for r in rows:
        allr = allr.add(*r)
    np.testing.assert_allclose(full.solve(), allr.solve(), rtol=1e-10, atol=1e-12)
