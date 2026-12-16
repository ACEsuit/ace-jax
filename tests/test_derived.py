"""Derived rows (ace_jax.fit.derived): file checks, the helpers, the QR statistics and the PRESS clusters."""
import json

import jax
import numpy as np
import pytest
import scipy.sparse as sp
from conftest import FIXTURE_DIR, _orders

XYZ = FIXTURE_DIR / "si_tiny_train.xyz"


def _configs(n=6):
    from ace_jax.fit.data import load_configs
    if not XYZ.exists():
        pytest.skip("missing fixture")
    return load_configs(XYZ, "dft_energy", "dft_force", "dft_virial")[:n]


def _sizes(cs):
    return np.array([len(c.numbers) for c in cs])


def _pair(cs, same_size):
    """(i, j) of two configurations of equal (or different) atom counts."""
    n = _sizes(cs)
    for i in range(len(cs)):
        for j in range(len(cs)):
            if i != j and (n[i] == n[j]) == same_size:
                return i, j
    pytest.skip("fixture has no such pair")


def _write(path, rows, **kw):
    path.write_text(json.dumps({"id_key": None, "rows": rows, **kw}))
    return path


def test_read_rows_one_body_cancellation(tmp_path):
    from ace_jax.fit.derived import read_rows
    cs = _configs()
    n = _sizes(cs)
    i, j = _pair(cs, same_size=False)
    ok = {"group": "d", "of": i, "terms": [[i, 1.0], [j, -n[i] / n[j]]]}
    dr = read_rows(_write(tmp_path / "a.json", [ok]), cs)
    assert dr.C.shape == (1, len(cs)) and dr.cluster_cfg.tolist() == [i]
    assert dr.weight[0] == pytest.approx(cs[i].w_E)            # default: the "of" configuration's w_E
    bad = {"group": "d", "of": i, "terms": [[i, 1.0], [j, -1.0]]}
    with pytest.raises(ValueError, match="do not cancel"):
        read_rows(_write(tmp_path / "b.json", [bad]), cs)
    assert len(read_rows(_write(tmp_path / "c.json", [{**bad, "allow_e0": True, "weight": 2.0}]), cs)) == 1
    with pytest.raises(ValueError, match="not an index"):
        read_rows(_write(tmp_path / "d.json", [{**ok, "of": len(cs)}]), cs)


def test_write_read_round_trip_with_ids(tmp_path):
    """write_rows with an id_key and the training file's sha256; read_rows resolves the ids and checks it."""
    from ace_jax.fit.data import load_configs
    from ace_jax.fit.derived import read_rows, write_rows
    from ase.io import read, write
    frames = read(XYZ, ":6")
    for k, at in enumerate(frames):
        at.info["cid"] = f"c{k}"
    train = tmp_path / "train.xyz"
    write(train, frames, format="extxyz")
    cs = load_configs(train, "dft_energy", "dft_force", "dft_virial")
    i, j = _pair(cs, same_size=True)
    C = sp.csr_matrix(([1.0, -1.0], ([0, 0], [i, j])), shape=(1, len(cs)))
    write_rows(tmp_path / "r.json", C, ["g"], [i], weight=[0.5], ids=[f"c{k}" for k in range(len(cs))],
               id_key="cid", train=train)
    spec = json.loads((tmp_path / "r.json").read_text())
    assert spec["rows"][0]["of"] == f"c{i}" and spec["id_key"] == "cid"
    dr = read_rows(tmp_path / "r.json", cs, train=train)
    np.testing.assert_array_equal(dr.C.toarray(), C.toarray())
    assert dr.weight.tolist() == [0.5]
    spec["rows"][0]["terms"][0][0] = "nope"
    (tmp_path / "x.json").write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="no training configuration"):
        read_rows(tmp_path / "x.json", cs, train=train)
    write(train, frames[::-1], format="extxyz")                       # the file changed under the rows
    with pytest.raises(ValueError, match="sha256"):
        read_rows(tmp_path / "r.json", cs, train=train)


def test_knn_reference_difference_and_intercept_rows():
    from ace_jax.fit.derived import difference_rows, intercept_rows, knn_reference
    rng = np.random.default_rng(0)
    pool_idx = np.arange(2, 12)
    pn = np.full(10, 64.0)
    pv = 20.0 * pn + rng.normal(0, 3, 10)
    pf = rng.uniform(0.1, 0.5, 10)
    q = (np.array([63.0, 65.0]), np.array([20.0 * 64, 20.1 * 64]), np.array([0.2, 0.4]))
    C = knn_reference(q, (pool_idx, pn, pv, pf), k=3, v_scale=0.3, site_offset=[1, -1], n_cfg=12)
    assert C.shape == (2, 12) and np.all(np.diff(C.indptr) == 3)
    np.testing.assert_allclose(C @ np.r_[0, 0, pn], q[0])                       # sum_j c_ij N_j = N_i
    vq = q[1][0] / (q[0][0] + 1)
    d = np.abs(pv / pn - vq) / 0.3 + np.abs(pf - q[2][0]) / q[2][0]
    assert set(C[0].indices) == set(pool_idx[np.argsort(d, kind="stable")[:3]])
    D = difference_rows([0, 1], C)
    np.testing.assert_allclose(D @ np.r_[63, 65, pn], 0, atol=1e-12)           # one-body terms cancel
    x = np.array([0.1, 0.3, 0.2, 0.5])
    Cr = sp.random(4, 12, density=0.5, random_state=1, format="csr")
    Ci, names, wz = intercept_rows(Cr, x, ["a", "a", "a", "b"][:3] + ["a"], weight=np.ones(4))
    assert names == ["a"] and wz.tolist() == [2.0]
    e = rng.normal(size=12)
    r = Cr @ e
    A = np.stack([np.ones(4), x], 1)
    np.testing.assert_allclose(Ci @ e, np.linalg.lstsq(A, r, rcond=None)[0][0])


def _derived(prob, ds, w=(1.3, 0.7)):
    """Two derived rows on the tiny problem: config 0 minus 4 (different batches at 3 per batch) and
    5 minus 1, with config sizes making the one-body terms cancel."""
    from ace_jax.fit.derived import DerivedRows, derived_design
    cs = _configs()
    n = _sizes(cs)
    C = sp.csr_matrix(([1.0, -n[0] / n[4], 1.0, -n[5] / n[1]], ([0, 0, 1, 1], [0, 4, 5, 1])), shape=(2, 6))
    dr = DerivedRows(C, np.asarray(w, float), np.array(["a", "b"], dtype=object), np.array([0, 5]))
    return dr, derived_design(prob.model, prob.cfg, ds, dr, log=lambda *a: None)


def _dense_E(prob, ds):
    from ace_jax.fit.rows import linear_rows
    E, y = [], []
    for i in range(ds.n_batches):
        b = jax.tree.map(lambda a, i=i: a[i], ds)
        r = linear_rows(prob.model, prob.cfg, b)[0]
        for c in np.flatnonzero(np.asarray(b.cfg_mask)):
            E.append(np.asarray(r.E[c])); y.append(float(b.y_E[c]))
    return np.array(E), np.array(y)


def test_derived_rows_enter_the_energy_factor(tiny_linear_problem):
    """The streamed statistics with derived rows equal the dense ones with the rows appended to the energy
    block; a row of weight 0 changes nothing."""
    from ace_jax.fit.stats import linear_qr_statistics
    prob, ds = tiny_linear_problem
    dr, des = _derived(prob, ds)
    E, y = _dense_E(prob, ds)
    np.testing.assert_allclose(des.P, dr.C @ E, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(des.y, dr.C @ y, rtol=1e-12)
    q0 = linear_qr_statistics(prob.model, prob.cfg, ds)
    q1 = linear_qr_statistics(prob.model, prob.cfg, ds, derived=des)
    Pw, yw = des.P * des.w[:, None], des.y * des.w
    G0, G1 = np.asarray(q0.G_E), np.asarray(q1.G_E)
    np.testing.assert_allclose(G1, G0 + Pw.T @ Pw, rtol=1e-9, atol=1e-9 * np.abs(G1).max())
    np.testing.assert_allclose(np.asarray(q1.b_E), np.asarray(q0.b_E) + Pw.T @ yw, rtol=1e-9,
                               atol=1e-9 * np.abs(q1.b_E).max())
    assert float(q1.yy_E) == pytest.approx(float(q0.yy_E) + yw @ yw, rel=1e-12)
    assert float(q1.n_E) == float(q0.n_E) + 2
    assert float(q1.logw_E) == pytest.approx(float(q0.logw_E) + 2 * np.log(des.w).sum(), rel=1e-12)
    for q in "FV":
        np.testing.assert_array_equal(np.asarray(getattr(q1, f"R_{q}")), np.asarray(getattr(q0, f"R_{q}")))
    _, z = _derived(prob, ds, w=(0.0, 0.0))
    qz = linear_qr_statistics(prob.model, prob.cfg, ds, derived=z)
    for f in ("R_E", "c_E", "yy_E", "n_E", "logw_E"):
        np.testing.assert_array_equal(np.asarray(getattr(qz, f)), np.asarray(getattr(q0, f)))


def test_derived_design_subset():
    from ace_jax.fit.derived import DerivedDesign
    d = DerivedDesign(np.eye(3), np.arange(3.0), np.ones(3), np.array(list("abc"), dtype=object),
                      np.array([4, 1, 2]))
    s = d.subset([2, 4])
    assert s.cluster_cfg.tolist() == [1, 0] and s.group.tolist() == ["a", "c"]
    np.testing.assert_array_equal(s.P, np.eye(3)[[0, 2]])


def test_press_with_derived_rows_equals_exact_deletion(tiny_linear_problem):
    """A derived row joins its configuration's cluster: c - c_(-k) = A^-1 g~_k for every cluster of the QR
    ARD posterior with derived rows, deleting each configuration with its derived rows."""
    from ace_jax.eval import highest_precision
    from ace_jax.fit.ard import ARDEvidence, ard_posterior, ard_statistics, body_order_columns
    from ace_jax.fit.hypers import default_prior
    from ace_jax.fit.jackknife import press_scores
    from ace_jax.uq.clusters import row_clusters
    from test_jackknife import _A, _REFIT_ATOL, _rows
    prob, ds = tiny_linear_problem
    dr, des = _derived(prob, ds)
    pd = prob._replace(derived=des)
    theta = default_prior(2.35).mu
    meta = {"nnll": [[None] * o for o in _orders(prob)], "n_B": prob.cfg.n_B, "n_pair": prob.cfg.n_pair,
            "NZ": prob.cfg.NZ, "rcut": prob.cfg.rcut, "elements": [14]}
    with highest_precision():
        ev = ARDEvidence(ard_statistics(theta, pd, ds, "joint", solver="qr"), np.asarray(prob.gamma),
                         body_order_columns(meta, prob.cfg))
        h = ev.h0(theta)
        post = ard_posterior(ev, h, 2.0, meta)
    sig = ev.sigmas(h)
    rc, K = row_clusters(ds, None, float("inf"))
    Psi, y, kid = _rows(prob, ds, sig, rc=rc)
    eid = {}                                           # live position -> its energy cluster id
    g = 0
    for i in range(ds.n_batches):
        for c in np.flatnonzero(np.asarray(ds.cfg_mask[i])):
            eid[g] = int(rc[i]["E"][c]); g += 1
    w = des.w / sig[0]
    Psi = np.concatenate([Psi, des.P * w[:, None]])
    y = np.concatenate([y, des.y * w])
    kid = np.concatenate([kid, [eid[int(c)] for c in des.cluster_cfg]])
    A = _A(post)
    c = np.linalg.solve(A, Psi.T @ y)
    np.testing.assert_allclose(c, post.mean, rtol=1e-7, atol=_REFIT_ATOL * np.abs(c).max())
    G, _ = press_scores(post, prob, ds, rc, K, sig, derived=des)
    for k in range(K):
        m = kid == k
        ck = np.linalg.solve(A - Psi[m].T @ Psi[m], Psi[~m].T @ y[~m])
        np.testing.assert_allclose(c - ck, np.linalg.solve(A, G[:, k]), rtol=1e-6, atol=_REFIT_ATOL * np.abs(c).max())
    with pytest.raises(ValueError, match="QR solver only"):
        ard_statistics(theta, pd, ds, "joint")


def test_fit_derived_end_to_end(tmp_path, capsys):
    """aj fit --train ... --derived rows.json (uq ard, run clusters): the rows reach the fit, derived.json
    reports them per group, and the incompatible combinations are refused."""
    from ace_jax.cli import main
    from ace_jax.fit.derived import write_rows
    cs = _configs(53)
    n = _sizes(cs)
    i, j = _pair(cs, same_size=False)
    C = sp.csr_matrix(([1.0, -n[i] / n[j]], ([0, 0], [i, j])), shape=(1, len(cs)))
    write_rows(tmp_path / "rows.json", C, ["E_diff"], [i], train=XYZ)
    out = tmp_path / "r"
    common = ["fit", "--model", str(FIXTURE_DIR / "si_fitted.npz"), "--train", str(XYZ),
              "--energy-key", "dft_energy", "--force-key", "dft_force", "--virial-key", "dft_virial",
              "--m-per-species", "0", "--opt", "lbfgs", "--map-steps", "5", "--configs-per-batch", "4",
              "--r0", "2.35", "--derived", str(tmp_path / "rows.json")]
    assert main([*common, "--uq", "ard", "--ard-cluster-by", "runs", "--out", str(out)]) == 0
    log = capsys.readouterr().out
    assert "derived rows: 1 rows in groups ['E_diff']" in log and "derived rows (ard mean): E_diff n 1" in log
    rep = json.loads((out / "derived.json").read_text())
    assert rep["n_rows"] == 1 and rep["residuals"]["ard"]["E_diff"]["n"] == 1
    with pytest.raises((ValueError, SystemExit)):
        main([*common, "--uq", "pops", "--out", str(tmp_path / "p")])


def test_heavy_derived_row_pulls_the_fit(tmp_path):
    """A derived row weighted 1e3 x its configuration's w_E is fitted far more closely than without it
    (residual from the predictions: C (E - E_mean), the no-test-file "test" split being the training set)."""
    jax.config.update("jax_enable_x64", True)
    from ace_jax.cli import _fit_config, _parse
    from ace_jax.fit.derived import write_rows
    from ace_jax.fit.pipeline import fit, load_fit_data
    cs = _configs(53)
    n = _sizes(cs)
    i, j = _pair(cs, same_size=False)
    C = sp.csr_matrix(([1.0, -n[i] / n[j]], ([0, 0], [i, j])), shape=(1, len(cs)))
    write_rows(tmp_path / "rows.json", C, ["E_diff"], [i], weight=[1e3 * cs[i].w_E])
    base = ["fit", "--model", str(FIXTURE_DIR / "si_fitted.npz"), "--train", str(XYZ), "--energy-key",
            "dft_energy", "--force-key", "dft_force", "--virial-key", "dft_virial", "--m-per-species", "0",
            "--opt", "lbfgs", "--map-steps", "5", "--configs-per-batch", "4", "--r0", "2.35", "--out", str(tmp_path)]
    r = {}
    for k, extra in (("off", []), ("on", ["--derived", str(tmp_path / "rows.json")])):
        a = _parse([*base, *extra])
        cfg = _fit_config(a)
        res = fit(cfg, load_fit_data(cfg, train=a.train, log=lambda *x: None), log=lambda *x: None)
        arr = res.preds.arrays["test/map"]
        r[k] = abs(float((C @ (arr["E"] - arr["E_mean"]))[0]))
    assert r["on"] < 0.1 * r["off"], r


def test_leave_cluster_out_with_derived_rows_fixed_or_variable(tiny_linear_problem):
    """Derived rows as fixed rows (`leave_cluster_out(derived=)`) give press_scores(derived=)'s refits; the
    same rows given as variable rows to the refits of the fit without them give the same refits (how a
    reweighting driver passes them), on both routes."""
    import jax.numpy as jnp
    from jax.scipy.linalg import cho_solve
    from ace_jax.eval import highest_precision
    from ace_jax.fit.ard import ARDEvidence, ard_posterior, ard_statistics, body_order_columns
    from ace_jax.fit.hypers import default_prior
    from ace_jax.fit.jackknife import leave_cluster_out, press_scores
    from ace_jax.uq.clusters import row_clusters
    prob, ds = tiny_linear_problem
    dr, des = _derived(prob, ds)
    pd = prob._replace(derived=des)
    theta = default_prior(2.35).mu
    meta = {"nnll": [[None] * o for o in _orders(prob)], "n_B": prob.cfg.n_B, "n_pair": prob.cfg.n_pair,
            "NZ": prob.cfg.NZ, "rcut": prob.cfg.rcut, "elements": [14]}
    with highest_precision():
        ev = ARDEvidence(ard_statistics(theta, pd, ds, "joint", solver="qr"), np.asarray(prob.gamma),
                         body_order_columns(meta, prob.cfg))
        h = ev.h0(theta)
        post = ard_posterior(ev, h, 2.0, meta)
    sig = ev.sigmas(h)
    rc, K = row_clusters(ds, None, float("inf"))
    G, _ = press_scores(post, prob, ds, rc, K, sig, derived=des)
    dinv = np.asarray(post.dinv)[:, None]
    AinvG = dinv * np.asarray(cho_solve((jnp.asarray(post.chol), True), jnp.asarray(dinv * G)))
    c = np.asarray(post.mean)
    tol = 1e-10 * np.abs(c).max()
    eid = np.concatenate([np.asarray(rc[i]["E"])[np.flatnonzero(np.asarray(ds.cfg_mask[i]))]
                          for i in range(ds.n_batches)])
    w = des.w / sig[0]
    U, t, cl = des.P * w[:, None], des.y * w, eid[des.cluster_cfg]
    quiet = lambda *a: None
    for below in (10 ** 9, 0):
        fixed = leave_cluster_out(post, prob, ds, rc, sig, complement_below=below, derived=des, check=0, log=quiet)
        var = leave_cluster_out(post, prob, ds, rc, sig, complement_below=below, check=0, log=quiet)
        ff, fv = fixed.solve(), var.solve(U, t)
        np.testing.assert_allclose(ff[0], c, rtol=0, atol=tol)
        np.testing.assert_allclose(fv[0], c, rtol=0, atol=tol)
        for k in range(K):
            a = fixed.without(k, fit=ff)
            np.testing.assert_allclose(c - a, AinvG[:, k], rtol=0, atol=tol)
            np.testing.assert_allclose(var.without(k, U, t, cl, fit=fv), a, rtol=0, atol=tol)
    assert set(cl.tolist()) <= set(range(K)) and len(set(cl.tolist())) == 2
