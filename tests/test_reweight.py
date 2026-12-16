"""Group reweighting (ace_jax.fit.reweight): the engine against explicit refits on a synthetic problem, the
stopping and selection rule, and `aj reweight` end to end on a small fit."""
import hashlib
import json

import jax
import numpy as np
import pytest
import scipy.sparse as sp
from conftest import FIXTURE_DIR

jax.config.update("jax_enable_x64", True)

from ace_jax.fit.reweight.engine import Engine, SetSpec, intercept_weights  # noqa: E402
from ace_jax.fit.reweight.problem import Group, Problem  # noqa: E402

XYZ = FIXTURE_DIR / "si_tiny_train.xyz"
QUIET = dict(log=lambda *a: None)


def _ridge(blocks, lam):
    """theta of the ridge fit of weighted blocks (X, y, w) with prior precisions lam, by lstsq of the stacked
    system (an explicit refit)."""
    X = np.vstack([np.diag(np.sqrt(lam))] + [b[0] * b[2][:, None] for b in blocks])
    y = np.concatenate([np.zeros(len(lam))] + [b[1] * b[2] for b in blocks])
    return np.linalg.lstsq(X, y, rcond=None)[0]


def _problem(seed=3, p=10, complement_below=0, bias=0.4):
    """Configurations 0..N-1 with an E row and 3 F rows each (fixed); two target types in runs with derived
    rows (a shared bias in their targets) and, for type 'a', V rows; four guard configurations; the rest
    never left out.  Returns (Problem, lam, fixed rows (X, y, w, cfg))."""
    from ace_jax.fit.jackknife import leave_cluster_out_rows
    from ace_jax.fit.linear.prior_root import PriorRoot
    rng = np.random.default_rng(seed)
    lam = 10.0 ** rng.uniform(-2, 1, p)
    nf = 3
    runs = {"a": [[0, 1, 2], [3, 4], [5, 6, 7]], "b": [[8, 9], [10, 11, 12], [13]]}
    guard = [20, 21, 22, 23]
    N = 30
    nat = rng.integers(4, 9, N)
    th0 = rng.normal(size=p)
    Efix = rng.normal(size=(N, p))
    Efix[:, 0] *= 0.1                     # feature 0: weakly fixed by the fixed rows, a constant on the derived rows
    yE = Efix @ th0 + 0.05 * rng.normal(size=N)
    Ffix = rng.normal(size=(N, nf, p))
    Ffix[..., 0] *= 0.1
    yF = Ffix @ th0 + 0.05 * rng.normal(size=(N, nf))
    wE, wF = rng.uniform(0.5, 1.5, N), rng.uniform(0.5, 1.5, (N, nf))
    cfgs = [c for t in runs for r in runs[t] for c in r]
    typ = {c: t for t in runs for r in runs[t] for c in r}
    PD = rng.normal(size=(len(cfgs), p))
    PD[:, 0] = 1.0                        # so the shared bias is a direction the fit can take
    x = rng.uniform(0, 1, len(cfgs))
    yD = PD @ th0 + bias + 0.3 * x
    va = [c for c in cfgs if typ[c] == "a"]
    PVv = rng.normal(size=(2 * len(va), p))
    yVv = PVv @ th0 + rng.normal(size=2 * len(va))
    cid = np.full(N, len(runs["a"]) + len(runs["b"]) + len(guard))          # REST
    clusters = []
    for t in runs:
        for r in runs[t]:
            cid[r] = len(clusters)
            clusters.append({"cfgs": r, "kind": "target", "dtype": t})
    for g in guard:
        cid[g] = len(clusters)
        clusters.append({"cfgs": [g], "kind": "guard", "dtype": None})
    REST = len(clusters)
    X = np.concatenate([Efix, Ffix.reshape(-1, p)])
    y = np.concatenate([yE, yF.ravel()])
    w = np.concatenate([wE, wF.ravel()])
    cf = np.concatenate([np.arange(N), np.repeat(np.arange(N), nf)])
    o = np.argsort(cid[cf], kind="stable")
    batches = [((X * w[:, None])[o], (y * w)[o], cid[cf][o], np.arange(len(y)))]
    n_var = {int(cid[c]): 1 + 2 * (typ[c] == "a") for c in cfgs}
    lco = leave_cluster_out_rows(np.ones(p), PriorRoot.diag(1 / np.sqrt(lam)), batches, n_var,
                                 complement_below, rest=REST, check=1, **QUIET)
    groups = [Group("E_a", "E", "a"), Group("E_b", "E", "b"), Group("V_a", "V", "a")]
    gu = {int(cid[g]): (Efix[g][None], yE[g:g + 1], nat[g], Ffix[g], yF[g]) for g in guard}
    clV = np.concatenate([cid[cfgs], np.repeat(cid[va], 2)])
    P = Problem(lco=lco, PV=np.vstack([PD, PVv]), yV=np.concatenate([yD, yVv]),
                wV=np.concatenate([np.full(len(cfgs), 0.3), np.full(len(PVv), 0.2)]),
                groupV=np.array([0 if typ[c] == "a" else 1 for c in cfgs] + [2] * len(PVv)),
                clusterV=clV, xV=np.concatenate([x, np.full(len(PVv), np.nan)]),
                scaleV=np.concatenate([np.ones(len(cfgs)), np.full(len(PVv), 7.0)]), groups=groups,
                clusters=clusters, guard=gu)
    return P, lam, (X, y, w, cf), nat


def _explicit(eng, P, lam, fixed, st, k=None):
    """theta of an explicit refit of state st without fold k (every row of it dropped, intercept rows rebuilt)."""
    X, y, w, cf = fixed
    cs = [] if k is None else P.clusters[k]["cfgs"]
    keep_f = ~np.isin(cf, cs)
    m = st["mD"][P.groupV]
    keep_v = (P.clusterV != (-2 if k is None else k)) & (m > 0)
    blocks = [(X[keep_f], y[keep_f], w[keep_f]), (P.PV[keep_v], P.yV[keep_v], P.wV[keep_v] * m[keep_v])]
    drop = None if k is None else np.flatnonzero(P.clusterV == k)
    for gi in np.flatnonzero(st["mZ"] > 0):
        u, yz, wz = eng.zrow(gi, drop if drop is not None and len(drop) else None)
        blocks.append((u[None], np.array([yz]), np.array([wz * st["mZ"][gi]])))
    return _ridge(blocks, lam)


@pytest.mark.parametrize("rows", ["diff", "zeroT"])
def test_heldout_matches_explicit_refits(rows):
    P, lam, fixed, nat = _problem()
    eng = Engine(P, **QUIET)
    st = eng.state({"E_a": 2.0, "E_b": 3.0, "V_a": 1.5}, rows, None)
    if rows == "zeroT":
        st["mD"][:2] = 0.7                                 # derived rows and intercept rows together
    U, t, cl, zs = eng.var_rows(st)
    fit = P.lco.solve(U, t)
    assert np.allclose(fit[0], _explicit(eng, P, lam, fixed, st), rtol=1e-9, atol=1e-10)
    rV, guard, routes = eng.heldout(st, U, t, cl, zs, fit)
    assert set(routes) == {"complement", "woodbury"}       # both routes exercised
    gE, gF = [], []
    for k in range(len(P.clusters)):
        thk = _explicit(eng, P, lam, fixed, st, k)
        rows_k = np.flatnonzero(P.clusterV == k)
        np.testing.assert_allclose(rV[rows_k], P.yV[rows_k] - P.PV[rows_k] @ thk, rtol=1e-8, atol=1e-9)
        if k in P.guard:
            XE, yE, n, XF, yF = P.guard[k]
            gE += list((yE - XE @ thk) / n)
            gF += list(yF - XF @ thk)
    assert np.isclose(guard["rest_E_meV_atom"], 1e3 * np.sqrt(np.mean(np.square(gE))), rtol=1e-8)
    assert np.isclose(guard["rest_F_eV_A"], np.sqrt(np.mean(np.square(gF))), rtol=1e-8)


def test_zrow_is_the_intercept_of_the_residuals():
    P, *_ = _problem()
    eng = Engine(P, **QUIET)
    th = np.random.default_rng(5).normal(size=P.PV.shape[1])
    for gi in (0, 1):
        rows, c = eng.c_int[gi]
        u, y, _ = eng.zrow(gi)
        r = P.yV[rows] - P.PV[rows] @ th
        assert np.isclose(y - u @ th, np.polyfit(P.xV[rows], r, 1)[1])
    assert np.isclose(intercept_weights(np.array([0.0, 1.0, 2.0])) @ np.array([1.0, 3.0, 5.0]), 1.0)


def test_run_set_rule_grid_and_holdout():
    P, *_ = _problem()
    eng = Engine(P, **QUIET)
    spec = SetSpec(name="t", groups=["E_a", "E_b"], tol={"E_a": 0.01, "E_b": 0.01}, rows="zeroT", max_iter=8)
    res, th = eng.run_set(spec)
    h = res["history"]
    assert len(th) == len(h)
    assert all(min(x["mult"].values()) >= 1 - 1e-12 for x in h)       # one-sided
    for lim, i in res["selected"].items():
        adm = [x for x in h if x["G"] <= 1 + float(lim)]
        assert i == (min(adm, key=lambda x: x["S"])["index"] if adm else None)
    g = SetSpec(name="g", groups=["E_a", "E_b"], tol={"E_a": 0.01, "E_b": 0.01}, rows="diff", grid=[1, 4])
    rg, thg = eng.run_set(g)
    assert [x["iter"] for x in rg["history"]] == [1, 4] and len(thg) == 2
    d = SetSpec(name="d", groups=["E_a", "E_b"], tol={"E_a": 0.01, "E_b": 0.01}, rows="diff",
                grid=[{"E_a": 4, "E_b": 4}, {"E_a": 2}])
    rd, thd = eng.run_set(d)
    assert [x["iter"] for x in rd["history"]] == [0, 1] and np.allclose(thd[0], thg[1])
    assert rd["history"][1]["mult"] == {"E_a": 2.0, "E_b": 1.0}
    with pytest.raises(ValueError, match="whole-cell"):
        eng.run_set(SetSpec(name="w", groups=["E_a"], tol={"E_a": 0.01}, grid=[{"W": 2}]))
    # holdout: type a's derived rows stay out of the fit (as if absent) and are still reported
    st = eng.state({"E_a": 3.0, "E_b": 2.0}, "diff", "a")
    assert st["mD"][0] == 0 and st["mD"][1] == 2.0 and st["mD"][2] == 1.0
    ev = eng.evaluate(st)
    ev_b = eng.evaluate(eng.state({"E_b": 2.0}, "diff", None))
    assert np.allclose(ev["theta"], ev_b["theta"]) and "E_a" in ev["heldout"]
    rh, _ = eng.run_set(SetSpec(name="h", groups=["E_a", "E_b"], tol={"E_a": 0.01, "E_b": 0.01}, holdout="a", max_iter=2))
    assert all(x["heldout"]["E_a"]["n"] > 0 for x in rh["history"])


def test_irls_reduces_the_bias_and_the_guard_stops_overweighting():
    """One biased group: the IRLS lowers its held-out bias below the benchmark's; pushed hard (gamma 2, a
    tight guard), the guard stops the run before max_iter."""
    P, *_ = _problem(bias=0.8)
    eng = Engine(P, **QUIET)
    tol = {"E_a": 0.01, "E_b": 0.01}
    res, _ = eng.run_set(SetSpec(name="b", groups=["E_a", "E_b"], tol=tol, target="bias", gamma=0.5, max_iter=10,
                                 guard=1.0, guard_stop=1e9, limits=(1.0,), patience=10))
    h = res["history"]
    b0 = abs(eng.bench_eval["heldout"]["E_a"]["bias"])
    best = h[res["primary"]]
    assert abs(best["heldout"]["E_a"]["bias"]) < 0.5 * b0 and best["S"] < h[0]["S"]
    hard, _ = eng.run_set(SetSpec(name="s", groups=["E_a", "E_b"], tol=tol, target="bias", gamma=2.0, max_iter=30,
                                  cap=1e8, guard=0.01, guard_stop=0.02, patience=30))
    assert hard["stop"] == "guard" and hard["history"][-1]["G"] > 1.02
    assert all(x["G"] <= 1.02 for x in hard["history"][:-1])


# --------------------------------------------------------------------------- aj reweight end to end

def _fit_run(tmp_path):
    from ace_jax.cli import main
    out = tmp_path / "run"
    assert main(["fit", "--model", str(FIXTURE_DIR / "si_fitted.npz"), "--train", str(XYZ), "--energy-key",
                 "dft_energy", "--force-key", "dft_force", "--virial-key", "dft_virial", "--m-per-species", "0",
                 "--opt", "lbfgs", "--map-steps", "5", "--configs-per-batch", "4", "--r0", "2.35", "--rungs", "map",
                 "--out", str(out)]) == 0
    return out


def test_aj_reweight_end_to_end(tmp_path, capsys):
    """aj fit, then derived rows bt - dia (one dia cell per bt cell), V_bt and a plan: the benchmark is the
    run's own readout, the plan sha256 is recorded, the iterates and selections are written, and
    `aj reweight export` writes an iterate's model."""
    if not XYZ.exists():
        pytest.skip("missing fixture")
    from ace_jax import load
    from ace_jax.cli import main
    from ace_jax.fit.data import load_configs
    from ace_jax.fit.derived import write_rows
    run = _fit_run(tmp_path)
    cs = load_configs(XYZ, "dft_energy", "dft_force", "dft_virial")
    bt = [i for i, c in enumerate(cs) if c.config_type == "bt"]
    dia = [i for i, c in enumerate(cs) if c.config_type == "dia"][:5]
    r, c, v = [], [], []
    for k, i in enumerate(bt):
        j = dia[k % len(dia)]
        r += [k, k]; c += [i, j]; v += [1.0, -len(cs[i].numbers) / len(cs[j].numbers)]
    write_rows(tmp_path / "rows.json", sp.csr_matrix((v, (r, c)), shape=(len(bt), len(cs))), ["E_bt"] * len(bt), bt,
               train=XYZ)
    plan = {"about": ["test"], "data": {"ref": "first five dia"},
            "rule": {"target": "mean_abs", "gamma": 0.25, "max_iter": 2, "guard": 0.5, "guard_stop": 1.0, "limits": [0.5]},
            "sets": [{"name": "irls", "groups": ["E_bt", "V_bt"], "tol": {"E_bt": 0.001, "V_bt": "x0.25"}},
                     {"name": "grid", "groups": ["E_bt"], "tol": {"E_bt": 0.001}, "grid": [1, 2]}]}
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    out = tmp_path / "rw"
    assert main(["reweight", str(run), "--derived", str(tmp_path / "rows.json"), "--plan", str(tmp_path / "plan.json"),
                 "--out", str(out), "--n-guard", "5"]) == 0
    log = capsys.readouterr().out
    assert "route check" not in log or "inaccurate" not in log
    res = json.loads((out / "reweight.json").read_text())
    assert res["plan_sha256"] == hashlib.sha256((tmp_path / "plan.json").read_bytes()).hexdigest()
    assert (out / "plan.json").read_bytes() == (tmp_path / "plan.json").read_bytes()
    assert [g[0] for g in res["groups"]] == ["E_bt", "V_bt"] and len(res["extra"]["guard"]) == 5
    assert set(res["sets"]) == {"irls", "grid"}
    for nm, s in res["sets"].items():
        th = np.load(out / f"thetas_{nm}.npy")
        assert th.shape[0] == len(s["history"]) and np.isfinite(th).all()
        assert set(s["history"][0]["report"]) == {"test_E_meV_atom", "test_F_eV_A"}
    # the benchmark (derived rows off, V rows as fitted) is the run's own fit
    model, _, _ = load(run / "model.npz")
    th_b = np.load(out / "theta_benchmark.npy")
    z = np.load(run / "model.npz")
    ref = np.concatenate([z["WB"].T.ravel(), z["Wpair"].T.ravel()])
    np.testing.assert_allclose(th_b[:len(ref)], ref, rtol=1e-6, atol=1e-8 * np.abs(ref).max())
    # export an iterate
    assert main(["reweight", "export", str(out), "irls:1", "--out", str(tmp_path / "it1")]) == 0
    z1 = np.load(tmp_path / "it1" / "model.npz")
    th1 = np.load(out / "thetas_irls.npy")[1]
    np.testing.assert_array_equal(np.concatenate([z1["WB"].T.ravel(), z1["Wpair"].T.ravel()]), th1[:len(ref)])
    rec = json.loads((tmp_path / "it1" / "reweight_export.json").read_text())
    assert rec["spec"] == "irls:1" and rec["plan_sha256"] == res["plan_sha256"]
    load(tmp_path / "it1" / "model.npz")
    # export with the ARD stage at the run's hyperparameters: its posterior mean is the iterate
    mult = res["sets"]["irls"]["history"][1]["mult"]
    assert main(["reweight", "export", str(out), "irls:1", "--out", str(tmp_path / "it1u"), "--uq", "ard",
                 "--ard-val-frac", "0.3", "--ard-transfer", "none"]) == 0
    rec = json.loads((tmp_path / "it1u" / "reweight_export.json").read_text())
    u = rec["uq"]
    assert u["fit_metric"] <= 1e-8 and u["options"]["ard_prior"] == "fixed"
    assert u["options"]["ard_cluster_size"] == float("inf") and u["options"]["ard_val_frac"] == 0.3
    assert u["multipliers"] == {"E_bt": mult.get("E_bt", 0.0), "V_bt": mult.get("V_bt", 1.0)}
    assert u["clusters"] == len(cs)                  # one jackknife cluster per training configuration
    from ace_jax.uq.ard import ARDPosterior
    post = ARDPosterior.load(tmp_path / "it1u" / "posterior.npz")
    assert post.R is not None and np.isfinite(np.asarray(post.R)).all()
    assert np.load(tmp_path / "it1u" / "posterior.npz")["R"].dtype == np.float64     # not the served float32
    np.testing.assert_array_equal(np.load(tmp_path / "it1u" / "model.npz")["WB"], z1["WB"])
    assert (tmp_path / "it1u" / "ard.json").exists()
    # sequential (the default) and joint mode are the same posterior at the fixed prior
    assert u["options"]["ard_mode"] == "sequential"
    assert main(["reweight", "export", str(out), "irls:1", "--out", str(tmp_path / "it1j"), "--uq", "ard",
                 "--ard-val-frac", "0.3", "--ard-transfer", "none", "--ard-mode", "joint"]) == 0
    pj = ARDPosterior.load(tmp_path / "it1j" / "posterior.npz")
    Rs, Rj = np.asarray(post.R, np.float64), np.asarray(pj.R, np.float64)
    np.testing.assert_allclose(Rj @ Rj.T, Rs @ Rs.T, rtol=0, atol=1e-8 * np.abs(Rs @ Rs.T).max())
    np.testing.assert_allclose(pj.mean, post.mean, rtol=0, atol=1e-8 * np.abs(post.mean).max())
    from ace_jax.fit.reweight import uq_config
    with pytest.raises(ValueError, match="ard_prior 'fixed'"):
        uq_config(None, {"ard_prior": "fit"})
    with pytest.raises(ValueError, match="unknown sets"):
        main(["reweight", str(run), "--derived", str(tmp_path / "rows.json"), "--plan", str(tmp_path / "plan.json"),
              "--out", str(out), "--only", "nope"])
