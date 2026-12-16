import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg
from ase.build import bulk
from conftest import _orders


def _cfg(at):
    from ace_jax.fit.data import Config
    return Config(at.get_positions(), at.get_atomic_numbers(), at.get_cell().array, at.get_pbc(),
                  0.0, np.zeros((len(at), 3)), np.zeros((3, 3)), 1.0, 1.0, 1.0)


def test_config_blocks_small_and_large():
    from ace_jax.uq.clusters import config_blocks
    ell = 3 * 6.25
    assert config_blocks(_cfg(bulk("Ni", "fcc", a=3.65, cubic=True).repeat(4)), ell) is None   # 14.6 A
    big = bulk("Ni", "fcc", a=3.65, cubic=True).repeat((12, 4, 4))                              # 43.8 A in x
    b = config_blocks(_cfg(big), ell)
    frac = big.get_scaled_positions(wrap=True)[:, 0]
    assert len(np.unique(b)) == 2                                                               # floor(43.8/18.75)
    assert len({(int(fx * 2), int(bi)) for fx, bi in zip(frac, b)}) == 2                        # id = f(floor(2 fx))


def test_config_blocks_nonperiodic_uses_bounding_box():
    from ace_jax.uq.clusters import config_blocks
    at = bulk("Ni", "fcc", a=3.65, cubic=True).repeat((16, 16, 2))                              # 58.4 A in x, y
    at.pbc = (False, False, True)
    at.center(vacuum=10.0, axis=(0, 1))
    assert len(np.unique(config_blocks(_cfg(at), 3 * 6.25))) == 9                               # 3 x 3 x 1


def test_row_clusters_ids():
    from ace_jax.uq.clusters import row_clusters
    from ace_jax.fit.data import build_dataset
    small = _cfg(bulk("Ni", "fcc", a=3.65, cubic=True).repeat(2))
    large = _cfg(bulk("Ni", "fcc", a=3.65, cubic=True).repeat((12, 4, 4)))
    ds = build_dataset([small, large], {"elements": [28], "rcut": 6.25}, np.zeros(1), 2)
    rc, K = row_clusters(ds, [small, large], 3 * 6.25)
    b, ns, nl = rc[0], len(small.numbers), len(large.numbers)
    assert b["E"][0] == b["V"][0] == 0 and np.all(b["F"][:ns] == 0)                            # small: one id
    fl = b["F"][ns:ns + nl]
    assert set(fl.tolist()) == {1, 2} and b["E"][1] == b["V"][1] == 3 and K == 4               # blocks, then E/V
    assert np.all(b["F"][ns + nl:] == -1)
    rc_inf, K_inf = row_clusters(ds, None, float("inf"))
    assert K_inf == 2 and np.all(rc_inf[0]["F"][ns:ns + nl] == 1)


def test_config_blocks_degenerate_cell_uses_cartesian_bounding_box():
    from ace_jax.uq.clusters import config_blocks
    for pbc in (False, True):
        at = bulk("Ni", "fcc", a=3.65, cubic=True).repeat((12, 4, 4))
        at.set_cell(np.zeros((3, 3)))
        at.pbc = pbc
        b = config_blocks(_cfg(at), 3 * 6.25)
        assert b is not None and len(np.unique(b)) == 2
        x = at.get_positions()[:, 0]
        assert len({(int(xi > x.min() + (x.max() - x.min()) / 2), int(bi)) for xi, bi in zip(x, b)}) == 2


def test_row_clusters_validates_configs():
    import pytest
    from ace_jax.uq.clusters import row_clusters
    from ace_jax.fit.data import build_dataset
    small = _cfg(bulk("Ni", "fcc", a=3.65, cubic=True).repeat(2))
    ds = build_dataset([small], {"elements": [28], "rcut": 6.25}, np.zeros(1), 1)
    with pytest.raises(ValueError):
        row_clusters(ds, None, 18.75)
    with pytest.raises(ValueError):
        row_clusters(ds, [small, small], 18.75)


def _rows(prob, ds, sig, rc=None):
    """Dense whitened rows Psi (n, L) and targets y~ (n,), with each row's label: the global live-config
    index, or (rc given) the row's cluster id from row_clusters."""
    from ace_jax.fit.rows import linear_rows
    P, Y, cf = [], [], []
    g = 0
    for i in range(ds.n_batches):
        b = jax.tree.map(lambda a, i=i: a[i], ds)
        r = linear_rows(prob.model, prob.cfg, b)[0]
        for c in np.flatnonzero(np.asarray(b.cfg_mask)):
            lab = (lambda kind, j, i=i: rc[i][kind][j]) if rc is not None else (lambda kind, j, g=g: g)
            w = float(b.w_E[c]) / sig[0]
            P.append(np.asarray(r.E[c]) * w); Y.append(float(b.y_E[c]) * w); cf.append(lab("E", c))
            for n in np.flatnonzero(np.asarray(b.node_cfg) == c):
                w = float(b.w_F[n]) / sig[1]
                for a in range(3):
                    P.append(np.asarray(r.F[n, a]) * w); Y.append(float(b.y_F[n, a]) * w); cf.append(lab("F", n))
            w = float(b.w_V[c]) / sig[2]
            for v in range(6):
                P.append(np.asarray(r.V[c, v]) * w); Y.append(float(b.y_V[c, v]) * w); cf.append(lab("V", c))
            g += 1
    return np.array(P), np.array(Y), np.array(cf)


# Reference-solve noise floor, as a fraction of max|c|.  The tiny fixture's A has cond ~ 7e11 (S: 1e10;
# 75 rows for L = 120 columns, so the prior sets the small end), and a float64 dense refit c - c_(-k)
# carries ~1e-8 max|c| of solve noise (checked against a 40-digit mpmath refit: dense f64 refit 1.1e-8,
# press_scores 2.7e-9).  An algebra error would show at |c - c_(-k)| / max|c| ~ 1e-2.
_REFIT_ATOL = 1e-7


def _A(post):
    D = 1.0 / np.asarray(post.dinv)
    S = np.asarray(post.chol) @ np.asarray(post.chol).T
    return S * D[:, None] * D[None, :]


def test_press_equals_exact_deletion(ard_setup):
    """c - c_(-k) = A^-1 g~_k for every whole-configuration cluster, h fixed."""
    from ace_jax.uq.clusters import row_clusters
    from ace_jax.fit.jackknife import press_scores
    prob, ds, ev, h, post = ard_setup
    sig = ev.sigmas(h)
    Psi, y, cf = _rows(prob, ds, sig)
    A = _A(post)
    c = np.linalg.solve(A, Psi.T @ y)
    np.testing.assert_allclose(c, post.mean, rtol=1e-7, atol=_REFIT_ATOL * np.abs(c).max())
    rc, K = row_clusters(ds, None, float("inf"))
    G, _ = press_scores(post, prob, ds, rc, K, sig)
    assert K == cf.max() + 1
    for k in range(K):
        m = cf == k
        ck = np.linalg.solve(A - Psi[m].T @ Psi[m], Psi[~m].T @ y[~m])
        np.testing.assert_allclose(c - ck, np.linalg.solve(A, G[:, k]), rtol=1e-6, atol=_REFIT_ATOL * np.abs(c).max())


def test_push_through_matches_exact(ard_setup):
    from ace_jax.uq.clusters import row_clusters
    from ace_jax.fit.jackknife import press_scores
    prob, ds, ev, h, post = ard_setup
    rc, K = row_clusters(ds, None, float("inf"))
    Ge, _ = press_scores(post, prob, ds, rc, K, ev.sigmas(h), mode="exact")
    Gp, _ = press_scores(post, prob, ds, rc, K, ev.sigmas(h), mode="pushthrough")
    np.testing.assert_allclose(Gp, Ge, rtol=1e-7, atol=1e-10 * np.abs(Ge).max())


def test_press_high_leverage_cluster(ard_setup):
    """Prior precision > 0 keeps every lambda_max(H_kk) < 1; a near-1 cluster stays finite and exact."""
    from ace_jax.uq.clusters import row_clusters
    from ace_jax.fit.jackknife import press_scores
    prob, ds, ev, h, post = ard_setup
    rc, K = row_clusters(ds, None, float("inf"))
    G, lev = press_scores(post, prob, ds, rc, K, ev.sigmas(h))
    assert np.all(lev >= 0) and np.all(lev < 1) and np.isfinite(G).all()
    hh = np.array(h, float)
    hh[1] -= 3.0                                                                # sigma_F / e^3: data dominate
    post2 = post._replace(**_posterior_at(ev, hh, post))
    G2, lev2 = press_scores(post2, prob, ds, rc, K, ev.sigmas(hh))
    assert lev2.max() > lev.max() and np.all(lev2 < 1) and np.isfinite(G2).all()
    Psi, y, cf = _rows(prob, ds, ev.sigmas(hh))                                  # exact at high leverage too
    A = _A(post2)
    c = np.linalg.solve(A, Psi.T @ y)
    for k in range(K):
        m = cf == k
        ck = np.linalg.solve(A - Psi[m].T @ Psi[m], Psi[~m].T @ y[~m])
        np.testing.assert_allclose(c - ck, np.linalg.solve(A, G2[:, k]), rtol=1e-6, atol=_REFIT_ATOL * np.abs(c).max())


def _posterior_at(ev, h, post):
    from ace_jax.fit.ard import ard_posterior
    p = ard_posterior(ev, h, 2.0, post.meta)
    return {"mean": p.mean, "chol": p.chol, "dinv": p.dinv}


def test_press_spatial_and_ev_clusters(tiny_linear_problem):
    from ace_jax.fit.ard import ARDEvidence, ard_posterior, ard_statistics, body_order_columns
    from ace_jax.uq.clusters import row_clusters
    from ace_jax.fit.data import Config, build_dataset
    from ace_jax.fit.hypers import default_prior
    from ace_jax.fit.jackknife import press_scores
    prob, _ = tiny_linear_problem
    rcut = float(prob.cfg.rcut)
    ell = 1.2 * rcut
    n = int(np.ceil(2 * ell / 5.43))                   # width in [2 ell, 2 ell + a): exactly 2 blocks
    at = bulk("Si", "diamond", a=5.43, cubic=True).repeat((n, 1, 1))
    at.rattle(0.05, seed=0)
    rng = np.random.default_rng(0)
    cfg = Config(at.get_positions(), at.get_atomic_numbers(), at.get_cell().array, at.get_pbc(),
                 float(rng.normal()), rng.normal(size=(len(at), 3)), rng.normal(size=(3, 3)), 1e-3, 1.0, 1e-3)
    # w_E = w_V = 1e-3: at unit weights this lone config's energy row is the only energy information, so
    # the E/V cluster has 1 - lambda_max(H_kk) = 1.4e-10 and deleting it is ill-posed at the 1e-5 level in
    # float64 (both the dense refit and PRESS, vs a 40-digit refit).  At 1e-3 it is still the high-leverage
    # cluster (lambda_max = 0.9999) but both sides agree with the 40-digit refit to 1e-11 max|c|.
    ds = build_dataset([cfg], {"elements": [14], "rcut": rcut}, np.zeros(1), 1)
    meta = {"nnll": [[None] * o for o in _orders(prob)], "n_B": prob.cfg.n_B, "n_pair": prob.cfg.n_pair,
            "NZ": prob.cfg.NZ, "rcut": rcut, "elements": [14]}
    theta = default_prior(2.35).mu
    ev = ARDEvidence(ard_statistics(theta, prob, ds, "joint"), np.asarray(prob.gamma),
                     body_order_columns(meta, prob.cfg))
    h = ev.h0(theta)
    post = ard_posterior(ev, h, 2.0, meta)
    rc, K = row_clusters(ds, [cfg], ell)
    assert K == 3
    Psi, y, kid = _rows(prob, ds, ev.sigmas(h), rc=rc)
    A = _A(post)
    c = np.linalg.solve(A, Psi.T @ y)
    G, _ = press_scores(post, prob, ds, rc, K, ev.sigmas(h))
    for k in range(K):
        m = kid == k
        ck = np.linalg.solve(A - Psi[m].T @ Psi[m], Psi[~m].T @ y[~m])
        np.testing.assert_allclose(c - ck, np.linalg.solve(A, G[:, k]), rtol=1e-6, atol=1e-9 * np.abs(c).max())


def test_centring_and_factor(ard_setup):
    from ace_jax.uq.clusters import row_clusters
    from ace_jax.fit.jackknife import atom_shape, press_scores, shape_factor
    from ace_jax.fit.rows import linear_rows
    prob, ds, ev, h, post = ard_setup
    rc, K = row_clusters(ds, None, float("inf"))
    G, _ = press_scores(post, prob, ds, rc, K, ev.sigmas(h))
    R = np.asarray(shape_factor(post, G))
    # S is defined by its factor: solve with it (LAPACK potrs).  Re-factorising S = L L^T (cond 1e10), by
    # LU or Cholesky, alone moves Qt by 4e-7 -- far above the 1e-8 target.
    Qt = scipy.linalg.cho_solve((np.asarray(post.chol), True),
                                (G - G.mean(1, keepdims=True)) * np.asarray(post.dinv)[:, None])
    M = Qt @ Qt.T
    np.testing.assert_allclose(R @ R.T, M, rtol=1e-8, atol=1e-12 * np.abs(M).max())
    Rt = np.asarray(shape_factor(post, G, tau=0.9))
    assert Rt.shape[1] <= min(K, len(post.mean)) and np.trace(Rt @ Rt.T) >= 0.9 * np.trace(M) * (1 - 1e-12)
    Fr = np.asarray(linear_rows(prob.model, prob.cfg, jax.tree.map(lambda a: a[0], ds))[0].F)
    V = atom_shape(jnp.asarray(R), post.dinv, Fr)
    u = Fr * np.asarray(post.dinv)[None, None, :]
    Vref = np.einsum("nal,lm,nbm->nab", u, M, u)
    np.testing.assert_allclose(V, Vref, rtol=1e-8, atol=1e-14 * max(np.abs(Vref).max(), 1e-300))
    np.testing.assert_allclose(V, np.swapaxes(V, 1, 2))


def _row_block_clusters(ds):
    """Every row-block (an E row, an atom's F triple, a config's V sextet) its own cluster, ids contiguous
    within each batch and increasing across batches."""
    out, k = [], 0
    for i in range(ds.n_batches):
        cm, nc = np.asarray(ds.cfg_mask[i]), np.asarray(ds.node_cfg[i])
        E, F, V = np.full(len(cm), -1), np.full(len(nc), -1), np.full(len(cm), -1)
        for c in np.flatnonzero(cm):
            E[c] = k; k += 1
            for n in np.flatnonzero(nc == c):
                F[n] = k; k += 1
            V[c] = k; k += 1
        out.append({"E": E, "F": F, "V": V})
    return out, k


def test_press_block_mode(ard_setup):
    """Block mode is exact when every cluster is one row-block, and an approximation (finite, same order,
    not identical) for whole-configuration clusters."""
    from ace_jax.uq.clusters import row_clusters
    from ace_jax.fit.jackknife import press_scores
    prob, ds, ev, h, post = ard_setup
    sig = ev.sigmas(h)
    rb, Kb = _row_block_clusters(ds)
    Ge, le = press_scores(post, prob, ds, rb, Kb, sig, mode="exact")
    Gb, lb = press_scores(post, prob, ds, rb, Kb, sig, mode="block")
    np.testing.assert_allclose(Gb, Ge, rtol=1e-8, atol=1e-10 * np.abs(Ge).max())
    np.testing.assert_allclose(lb, le)
    rc, K = row_clusters(ds, None, float("inf"))
    Ge, _ = press_scores(post, prob, ds, rc, K, sig, mode="exact")
    Gb, _ = press_scores(post, prob, ds, rc, K, sig, mode="block")
    assert np.isfinite(Gb).all() and not np.allclose(Gb, Ge)
    rel = np.linalg.norm(Gb - Ge) / np.linalg.norm(Ge)
    assert rel < 1.0


def _n_live(ds):
    return int(np.asarray(ds.cfg_mask).sum())


def _groups_across_batches(ds):
    """Group labels pairing live config j with j + n/2 (every pair spans two batches), the rest None."""
    n = _n_live(ds)
    g = [None] * n
    for j in range(n // 2):
        g[j] = g[j + n // 2] = f"g{j}"
    return g


def test_press_group_clusters_span_batches_and_equal_exact_deletion(ard_setup):
    """A group cluster whose configurations lie in different batches: c - c_(-k) = A^-1 g~_k for the
    deletion of the whole group, and the same G as the stacked push-through form."""
    from ace_jax.uq.clusters import row_clusters
    from ace_jax.fit.jackknife import press_scores, spanning_clusters
    prob, ds, ev, h, post = ard_setup
    sig = ev.sigmas(h)
    assert ds.n_batches >= 2
    rc, K = row_clusters(ds, None, float("inf"), groups=_groups_across_batches(ds))
    assert K == _n_live(ds) - _n_live(ds) // 2
    assert len(spanning_clusters(rc)) >= 1
    Psi, y, kid = _rows(prob, ds, sig, rc=rc)
    A = _A(post)
    c = np.linalg.solve(A, Psi.T @ y)
    G, lev = press_scores(post, prob, ds, rc, K, sig)
    for k in range(K):
        m = kid == k
        ck = np.linalg.solve(A - Psi[m].T @ Psi[m], Psi[~m].T @ y[~m])
        np.testing.assert_allclose(c - ck, np.linalg.solve(A, G[:, k]), rtol=1e-6, atol=_REFIT_ATOL * np.abs(c).max())
        W = np.linalg.solve(np.asarray(post.chol), (Psi[m] * np.asarray(post.dinv)[None]).T)
        np.testing.assert_allclose(lev[k], np.linalg.eigvalsh(W.T @ W).max(), rtol=1e-8, atol=1e-12)


def test_press_rows_rejects_undeclared_spanning_cluster(ard_setup):
    """press_scores_rows only accumulates clusters declared in `span`; any other repeat is an error."""
    from ace_jax.uq.clusters import row_clusters
    from ace_jax.fit.jackknife import _batch_rows
    from ace_jax.fit.rows import chunked_rows_fn
    from ace_jax.uq.jackknife import press_scores_rows
    prob, ds, ev, h, post = ard_setup
    rc, K = row_clusters(ds, None, float("inf"), groups=_groups_across_batches(ds))
    rows = chunked_rows_fn(prob.model, prob.cfg)

    def batches():
        for i in range(ds.n_batches):
            bt = jax.tree.map(lambda a, i=i: a[i], ds)
            yield _batch_rows(rows(bt), bt, rc[i], ev.sigmas(h))
    with pytest.raises(ValueError, match="spans batches"):
        press_scores_rows(post, batches(), K)


def test_press_spanning_limits(ard_setup):
    from ace_jax.uq.clusters import row_clusters
    from ace_jax.fit.jackknife import press_scores
    prob, ds, ev, h, post = ard_setup
    rc, K = row_clusters(ds, None, float("inf"), groups=_groups_across_batches(ds))
    with pytest.raises(ValueError, match="block"):
        press_scores(post, prob, ds, rc, K, ev.sigmas(h), mode="block")
    with pytest.raises(ValueError, match="max_span_gib"):
        press_scores(post, prob, ds, rc, K, ev.sigmas(h), max_span_gib=1e-9)


def test_press_unchanged_without_groups(ard_setup):
    """groups=None and an all-None label list give the same clusters and the same scores."""
    from ace_jax.uq.clusters import row_clusters
    from ace_jax.fit.jackknife import press_scores
    prob, ds, ev, h, post = ard_setup
    rc0, K0 = row_clusters(ds, None, float("inf"))
    rc1, K1 = row_clusters(ds, None, float("inf"), groups=[None] * _n_live(ds))
    assert K0 == K1 and all(np.array_equal(a[q], b[q]) for a, b in zip(rc0, rc1) for q in "EFV")
    G0, _ = press_scores(post, prob, ds, rc0, K0, ev.sigmas(h))
    G1, _ = press_scores(post, prob, ds, rc1, K1, ev.sigmas(h))
    np.testing.assert_array_equal(G0, G1)


def test_row_clusters_groups_layout():
    from ace_jax.uq.clusters import row_clusters
    from ace_jax.fit.data import build_dataset
    small = _cfg(bulk("Ni", "fcc", a=3.65, cubic=True).repeat(2))
    large = _cfg(bulk("Ni", "fcc", a=3.65, cubic=True).repeat((12, 4, 4)))
    ds = build_dataset([small, large, small, small], {"elements": [28], "rcut": 6.25}, np.zeros(1), 2)
    rc, K = row_clusters(ds, [small, large, small, small], 18.75, groups=["a", None, "a", "b"])
    # "a" -> 0 (configs 0 and 2, two batches), large -> 2 force blocks + 1 E/V cluster (1, 2, 3), "b" -> 4
    assert K == 5
    assert rc[0]["E"][0] == rc[1]["E"][0] == 0 and set(rc[1]["F"][rc[1]["F"] >= 0][:32]) == {0}
    assert rc[0]["E"][1] == 3 and set(rc[0]["F"][rc[0]["F"] >= 1]) == {1, 2}
    assert rc[1]["E"][1] == rc[1]["V"][1] == 4
    with pytest.raises(ValueError, match="group labels"):
        row_clusters(ds, [small, large, small, small], 18.75, groups=["a"])


def test_detect_runs():
    from ace_jax.uq.clusters import cluster_labels, detect_runs
    at = bulk("Si", "diamond", a=5.43, cubic=True)

    def c(ct, scale=1.0, n=1):
        a = at.repeat(n)
        a.set_cell(a.cell * scale, scale_atoms=True)
        return _cfg(a)._replace(config_type=ct)
    # an NVT run of 3, a lone config, an NVT run of 2 of another type, then a variable-cell run of 5
    cs = [c("vac"), c("vac"), c("vac"), c("vac", n=2), c("int"), c("int")] + [c("npt", 1 + 0.01 * i) for i in range(5)]
    lab = detect_runs(cs, block=3)
    assert lab[:3] == ["run0"] * 3 and lab[3] == "run1" and lab[4:6] == ["run2"] * 2
    assert lab[6:9] == ["run3"] * 3 and lab[9:] == ["run4"] * 2                    # cut into blocks of 3
    sub = detect_runs(cs, block=3, types={"int"})
    assert sub[4:6] == ["run0"] * 2 and all(x is None for i, x in enumerate(sub) if i not in (4, 5))
    assert cluster_labels(cs, None) is None
    assert cluster_labels([x._replace(group="r7") for x in cs], "md_run") == ["r7"] * len(cs)


def test_load_configs_group_key(tmp_path):
    from ase.io import write
    from ace_jax.fit.data import load_configs
    frames = []
    for i in range(3):
        a = bulk("Si", "diamond", a=5.43)
        a.info["energy"] = -10.0 + i
        a.arrays["forces"] = np.zeros((len(a), 3))
        if i < 2:
            a.info["md_run"] = 7
        frames.append(a)
    f = tmp_path / "x.xyz"
    write(f, frames, format="extxyz")
    cs = load_configs(str(f), group_key="md_run")
    assert [c.group for c in cs] == ["7", "7", None]
    assert all(c.group is None for c in load_configs(str(f)))
    with pytest.raises(ValueError, match="group key"):
        load_configs(str(f), group_key="no_such_key")


def test_shape_factor_keeps_the_tail_when_k_exceeds_l(ard_setup):
    """tau = 1 with K > L is exact in every direction, including the ones holding < 1e-12 of sum sigma^2: a
    prediction along them keeps its variance (the tail was truncated before, losing up to ~50% of an energy
    row's sigma on a real fit)."""
    from ace_jax.fit.jackknife import shape_factor
    _, _, _, _, post = ard_setup
    L = len(post.mean)
    post = post._replace(chol=jnp.eye(L), dinv=np.ones(L), root=None)       # Q~ = G - g-bar
    rng = np.random.default_rng(0)
    U, _ = np.linalg.qr(rng.normal(size=(L, L)))
    V, _ = np.linalg.qr(rng.normal(size=(3 * L, L)))
    V -= V.mean(0)                                   # centred columns: Q~ = U diag(s) V^T exactly
    s = np.logspace(0, -9, L)
    G = U @ np.diag(s) @ V.T
    Qt = G - G.mean(1, keepdims=True)
    R = np.asarray(shape_factor(post, G))
    assert R.shape == (L, L)
    x = U[:, -3:].T + 1e-12 * rng.normal(size=(3, L))   # predictions along the smallest directions
    np.testing.assert_allclose(np.linalg.norm(x @ R, axis=1), np.linalg.norm(x @ Qt, axis=1), rtol=1e-6)
    assert np.asarray(shape_factor(post, G, tau=0.9)).shape[1] < L


def test_shape_factor_zero_spread_gives_zero_column(ard_setup):
    """K = 1 (or all-zero scores) centre to zero: R is a single zero column for any tau."""
    from ace_jax.fit.jackknife import shape_factor
    _, _, _, _, post = ard_setup
    L = len(post.mean)
    G = np.random.default_rng(0).normal(size=(L, 1))
    for tau in (1.0, 0.9):
        R = np.asarray(shape_factor(post, G, tau=tau))
        assert R.shape == (L, 1) and np.all(R == 0)
    R = np.asarray(shape_factor(post, np.zeros((L, 3)), tau=0.9))
    assert R.shape == (L, 1) and np.all(R == 0)


def test_solve_sym_guards_nonpositive_mu():
    """m2: I - H_kk with lambda_max(H_kk) = 1 (mu <= 0 within roundoff) gives a finite, floored solve, and
    the returned leverage is >= 1 - 1e-8 so the stage counts the cluster in n_lev_near1."""
    from ace_jax.fit.jackknife import _MU_FLOOR, _solve_sym
    rng = np.random.default_rng(0)
    U = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    for mu0 in (0.0, -1e-17, -1e-12):
        M = U @ np.diag([mu0, 0.3, 0.7, 1.0]) @ U.T
        b = rng.normal(size=4)
        x, lev = _solve_sym(M, b)
        assert np.isfinite(x).all() and np.abs(x).max() <= np.abs(b).sum() / _MU_FLOOR
        assert 1.0 - lev < 1e-8
    x, lev = _solve_sym(np.diag([0.5, 1.0]), np.array([1.0, 1.0]))
    np.testing.assert_allclose(x, [2.0, 1.0])
    assert lev == 0.5


def test_atom_shape_chunked(ard_setup, monkeypatch):
    from ace_jax.fit import jackknife
    from ace_jax.uq.clusters import row_clusters
    from ace_jax.fit.jackknife import atom_shape, press_scores, shape_factor
    from ace_jax.fit.rows import linear_rows
    prob, ds, ev, h, post = ard_setup
    rc, K = row_clusters(ds, None, float("inf"))
    G, _ = press_scores(post, prob, ds, rc, K, ev.sigmas(h))
    R = shape_factor(post, G)
    Fr = jnp.asarray(linear_rows(prob.model, prob.cfg, jax.tree.map(lambda a: a[0], ds))[0].F)
    N = Fr.shape[0]
    assert N > 3
    one = atom_shape(R, post.dinv, Fr, chunk=N)
    seen = []
    real = jnp.einsum
    monkeypatch.setattr(jackknife.jnp, "einsum", lambda *a, **k: (seen.append(a[1].shape[0]), real(*a, **k))[1])
    ch = atom_shape(R, post.dinv, Fr, chunk=3)
    np.testing.assert_allclose(ch, one, rtol=1e-12, atol=1e-300)
    assert max(seen) <= 3 and len(seen) == -(-N // 3)
    # kappa branch (no R / Q) chunked too
    post = post._replace(R=None, Q=None)
    np.testing.assert_allclose(post.atom_shape(Fr, chunk=3), post.atom_shape(Fr, chunk=N), rtol=1e-12, atol=1e-300)


@pytest.fixture(scope="module")
def ard_qr_setup(tiny_linear_problem):
    """ard_setup's posterior from the QR solver (the one --uq ard uses): its mean and factor carry ~1e-12 of
    max|c|, where the Cholesky one carries ~1e-8 (cond(A) ~ 7e11)."""
    from ace_jax.eval import highest_precision
    from ace_jax.fit.ard import ARDEvidence, ard_posterior, ard_statistics, body_order_columns
    from ace_jax.fit.hypers import default_prior
    prob, ds = tiny_linear_problem
    theta = default_prior(2.35).mu
    meta = {"nnll": [[None] * o for o in _orders(prob)], "n_B": prob.cfg.n_B, "n_pair": prob.cfg.n_pair,
            "NZ": prob.cfg.NZ, "rcut": prob.cfg.rcut, "elements": [14]}
    with highest_precision():
        ev = ARDEvidence(ard_statistics(theta, prob, ds, "joint", solver="qr"), np.asarray(prob.gamma),
                         body_order_columns(meta, prob.cfg))
        h = ev.h0(theta)
        post = ard_posterior(ev, h, 2.0, meta)
    return prob, ds, ev, h, post


@pytest.mark.parametrize("groups", [False, True])
def test_leave_cluster_out_equals_press_scores(ard_qr_setup, groups):
    """fit.linear.refit through jackknife.leave_cluster_out: the full fit is post.mean, and with no variable
    rows theta - theta_(-k) = A^-1 g~_k from press_scores to 1e-10 of max|c| (measured 4e-12) for every
    cluster, on both routes (every cluster by complement; every cluster by Woodbury but the checked one),
    and with group clusters that span batches (their rows accumulated over batches)."""
    from jax.scipy.linalg import cho_solve
    from ace_jax.fit.jackknife import leave_cluster_out, press_scores
    from ace_jax.uq.clusters import row_clusters
    prob, ds, ev, h, post = ard_qr_setup
    sig = ev.sigmas(h)
    rc, K = row_clusters(ds, None, float("inf"), groups=_groups_across_batches(ds) if groups else None)
    G, _ = press_scores(post, prob, ds, rc, K, sig)
    dinv = np.asarray(post.dinv)[:, None]                 # A^-1 = D^-1 S^-1 D^-1
    AinvG = dinv * np.asarray(cho_solve((jnp.asarray(post.chol), True), jnp.asarray(dinv * G)))
    c = np.asarray(post.mean)
    tol = 1e-10 * np.abs(c).max()
    for below, want in ((10 ** 9, "complement"), (0, "woodbury")):
        lco = leave_cluster_out(post, prob, ds, rc, sig, complement_below=below, check=1, log=lambda *a: None)
        assert lco.clusters == list(range(K))
        assert {lco.route(k) for k in range(K)} == {want}
        fit = lco.solve()
        np.testing.assert_allclose(fit[0], c, rtol=0, atol=tol)
        for k in range(K):
            np.testing.assert_allclose(fit[0] - lco.without(k, fit=fit), AinvG[:, k], rtol=0, atol=tol)
        if want == "woodbury":
            assert max(lco.check_routes().values()) < 1e-8
