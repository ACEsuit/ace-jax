"""Group reweighting of a finished linear fit (`aj reweight`): iteratively reweighted least squares on groups
of rows (derived-row groups and the V rows of a config_type) at the run's fixed hyperparameters, with exact
leave-one-fold-out validation and a guard on the rest of the training set.

    aj reweight RUN --derived ROWS.json --plan PLAN.json --out DIR [--only SET,...]
    aj reweight export DIR SET:i --out RUN2 [--uq ard]   (SET:i, SET (its primary selection) or benchmark)

`problem` builds the rows and folds, `engine` runs a plan's sets.  Outputs in DIR: plan.json (a copy; its
sha256 is in every result), reweight.json (per set: its rule, stop reason, selections and full history),
thetas_<set>.npy (one theta per iterate or grid point) and theta_benchmark.npy.

Plan (JSON): "rule" (defaults for every set), "sets" [{name, groups, tol, target, rows, holdout, grid, and
any rule field}], optional "groups" {name: {"quantity": "V", "config_type": t}} and "engine"
{"check", "qr_all_below"}; any other top-level key ("data", "about") is recorded only."""
import dataclasses
import hashlib
import json
import pathlib
import time

import numpy as np

ENGINE_KEYS = {"check", "qr_all_below"}


def read_plan(path):
    """(plan, raw bytes, sha256) of a plan file."""
    raw = pathlib.Path(path).read_bytes()
    plan = json.loads(raw)
    if not plan.get("sets"):
        raise ValueError(f"{path}: no sets")
    bad = set(plan.get("engine", {})) - ENGINE_KEYS
    if bad:
        raise ValueError(f"{path}: engine options {sorted(bad)} are not supported (only {sorted(ENGINE_KEYS)})")
    return plan, raw, hashlib.sha256(raw).hexdigest()


def reweight(run, derived, plan_path, out, config, only=(), cluster_by="runs", n_guard=None, block=10,
             factors_dir=None, max_gib=None, log=print):
    """Run the sets of plan_path (all, or `only`) on the finished run `run` with the derived rows file
    `derived`; results in `out` (module docstring).  config: run -> (args, FitConfig), `cli.run_config`.
    Returns the result dict."""
    from ..derived import file_sha256, read_rows
    from .engine import Engine, specs_from
    from .problem import N_GUARD, build_problem, load_run
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    plan, raw, sha = read_plan(plan_path)
    names = [s["name"] for s in plan["sets"]]
    only = set(only) - {""}
    if only - set(names):
        raise ValueError(f"unknown sets {sorted(only - set(names))} (plan has {names})")
    sets = [s for s in plan["sets"] if not only or s["name"] in only]
    (out / "plan.json").write_bytes(raw)
    log(f"plan {plan_path} sha256 {sha[:16]}; sets {[s['name'] for s in sets]}")
    R = load_run(run, config, log=log)
    rows = read_rows(derived, R.data.train, train=R.args.train)
    eng_opt = plan.get("engine", {})
    group_names = sorted({g for s in plan["sets"] for g in s["groups"]})
    P = build_problem(R, rows, group_names, plan.get("groups"), cluster_by=cluster_by,
                      n_guard=N_GUARD if n_guard is None else n_guard, block=block,
                      complement_below=eng_opt.get("qr_all_below", 2000), check=eng_opt.get("check", 2),
                      directory=factors_dir, max_gib=max_gib, log=log)
    eng = Engine(P, log=log)
    be = eng.bench_eval
    log("benchmark held-out: " + "  ".join(
        f"{k} {v:+.3f}" if not isinstance(v, dict) else
        f"{k} int {v.get('intercept', np.nan):+.3f} bias {v.get('bias', np.nan):+.3f} |r| {v['mean_abs']:.3f}"
        for k, v in be["heldout"].items()))
    np.save(out / "theta_benchmark.npy", be["theta"])
    res_f = out / "reweight.json"
    res = json.loads(res_f.read_text()) if res_f.exists() else {}
    if res and res.get("plan_sha256") != sha:
        raise ValueError(f"{res_f} holds results of another plan (sha256 {res['plan_sha256'][:16]}): use a new --out")
    res.update({"plan_sha256": sha, "run": str(pathlib.Path(run).resolve()), "derived": str(pathlib.Path(derived).resolve()),
                "derived_sha256": file_sha256(derived), "ace_jax": _version(),
                "extra": P.extra, "data": plan.get("data", {}), "groups": [list(g) for g in P.groups],
                "benchmark": {k: v for k, v in be.items() if k != "theta"}})
    res.setdefault("sets", {})
    for spec in specs_from({**plan, "sets": sets}, be["train"], P.groups):
        r, thetas = eng.run_set(spec)
        res["sets"][spec.name] = r
        np.save(out / f"thetas_{spec.name}.npy", thetas)
        _write_json(res_f, res)
    log("done")
    return res


def _version():
    from importlib import metadata
    try:
        return metadata.version("ace-jax")
    except metadata.PackageNotFoundError:
        return "0+unknown"


def _write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    tmp.replace(path)


def iterate_theta(out, spec):
    """(theta, record) of SPEC in a reweight output directory: "benchmark", "SET" (its primary selection) or
    "SET:i" (history index i)."""
    out = pathlib.Path(out)
    res = json.loads((out / "reweight.json").read_text())
    if spec == "benchmark":
        return np.load(out / "theta_benchmark.npy"), {"spec": "benchmark"}
    name, _, k = spec.partition(":")
    if name not in res["sets"]:
        raise ValueError(f"no set {name!r} in {out} (sets: {sorted(res['sets'])})")
    s = res["sets"][name]
    i = s["primary"] if k == "" else int(k)
    if i is None:
        raise ValueError(f"set {name} has no primary selection: give SET:i")
    h = s["history"][i]
    return np.load(out / f"thetas_{name}.npy")[i], {"spec": f"{name}:{i}", "iter": h["iter"], "mult": h["mult"],
                                                     "S": h["S"], "G": h["G"]}


UQ_FORCED = {"uq": "ard", "ard_prior": "fixed", "ard_solver": "qr"}
# whole configurations: the paper's CR3, not aj fit's 3 r_cut blocks.  ard_mode sequential: at a fixed prior the
# noise scales are fixed too, so the combined statistics at theta's give the same posterior as joint mode, in one
# L^2 matrix, and a run with tied noise (noise "shared", which joint mode refuses) is allowed
UQ_DEFAULTS = {"ard_cluster_size": float("inf"), "ard_mode": "sequential"}
FIT_METRIC_TOL = 1e-8


def iterate_plan_set(out, rec):
    """The plan entry of the set of iterate record `rec` (None for the benchmark)."""
    if rec["spec"] == "benchmark":
        return None
    name = rec["spec"].partition(":")[0]
    plan = json.loads((pathlib.Path(out) / "plan.json").read_text())
    return next(s for s in plan["sets"] if s["name"] == name)


def iterate_multipliers(groups, rec):
    """{group: multiplier} of an iterate, Engine.state's rule for difference rows: derived-row groups (kind "E")
    off and V groups at 1 unless the iterate reweights them."""
    m = {nm: (1.0 if kind == "V" else 0.0) for nm, kind, _ in groups}
    m.update({k: float(v) for k, v in rec.get("mult", {}).items()})
    return m


def reweighted_data(R, res, rec, log=print):
    """(FitData, {group: multiplier}) of run R (`load_run`) with the rows of iterate `rec` at its weights: w_V of
    the configurations of a V group times its multiplier, and the live derived-row groups of the reweight's
    --derived file (weight times multiplier) after the run's own derived rows."""
    import scipy.sparse as sp
    from ..data import build_dataset
    from ..derived import DerivedRows, read_rows
    mult = iterate_multipliers(res["groups"], rec)
    vt = {dt: mult[nm] for nm, kind, dt in res["groups"] if kind == "V"}
    tr = [c._replace(w_V=c.w_V * vt[c.config_type]) if c.config_type in vt else c for c in R.data.train]
    rows = read_rows(res["derived"], R.data.train, train=R.args.train)
    m = np.array([mult.get(g, 0.0) for g in rows.group])
    k = m > 0
    parts = [] if R.data.derived is None else [R.data.derived]
    if k.any():
        parts.append(DerivedRows(sp.csr_matrix(rows.C)[np.flatnonzero(k)], np.asarray(rows.weight, float)[k] * m[k],
                                 np.asarray(rows.group, dtype=object)[k], np.asarray(rows.cluster_cfg)[k]))
    der = None if not parts else DerivedRows(sp.vstack([sp.csr_matrix(d.C) for d in parts]).tocsr(),
                                             np.concatenate([np.asarray(d.weight, float) for d in parts]),
                                             np.concatenate([np.asarray(d.group, dtype=object) for d in parts]),
                                             np.concatenate([np.asarray(d.cluster_cfg, np.int64) for d in parts]))
    log(f"reweighted rows: V multipliers {vt}; derived rows {0 if der is None else len(der)} "
        f"({int(k.sum())} of {len(rows)} from {res['derived']})")
    ds = build_dataset(tr, R.data.meta, R.data.E0, R.cfg.batch, pack=R.cfg.pack_mode, log=log)
    return R.data._replace(train=tr, ds_train=ds, derived=der), mult


def fit_metric(post, d, theta):
    """|R d| / |R theta| in the posterior's own metric (A = R^T R): with u = Gamma x and S = chol chol^T,
    x^T A x = |chol^T u|^2."""
    Lc = np.asarray(post.chol, np.float64)
    g = 1.0 / np.asarray(post.dinv, np.float64)
    return float(np.linalg.norm(Lc.T @ (g * d)) / np.linalg.norm(Lc.T @ (g * theta)))


def uq_config(cfg, ard=None):
    """The run's FitConfig for the export's ARD stage: UQ_DEFAULTS, then the given ard options (FitConfig field
    names), then UQ_FORCED.  ard_prior "fit" is refused: refitted ARD scales would move the posterior mean away
    from the iterate."""
    ard = {k: v for k, v in (ard or {}).items() if v is not None}
    if ard.get("ard_prior", "fixed") != "fixed" or ard.get("ard_solver", "qr") not in ("qr", "auto"):
        raise ValueError("reweight export --uq keeps the run's hyperparameters: ard_prior 'fixed', ard_solver 'qr'")
    bad = set(ard) - {f.name for f in dataclasses.fields(cfg)}
    if bad:
        raise ValueError(f"unknown ARD options {sorted(bad)}")
    c = dataclasses.replace(cfg, **{**UQ_DEFAULTS, **ard, **UQ_FORCED})
    c.validate()
    return c


def export(out, spec, dest, config, uq=None, ard=None, log=print):
    """A run directory `dest` for an iterate of a reweight output `out`: model.npz (the run's model with the
    iterate's coefficients), theta_map.json (the run's hyperparameters, unchanged) and reweight_export.json.

    uq "ard": also the ARD stage of `aj fit --uq ard` (posterior.npz, ard.json) on the iterate's own rows
    (`reweighted_data`) at the run's hyperparameters (`uq_config`: ard_prior "fixed"), so its shape factor is
    the CR3 jackknife of the reweighted fit.  ard: FitConfig ARD fields over the run's.  The stage's posterior
    mean must be the iterate (fit metric <= FIT_METRIC_TOL) or nothing is written."""
    import shutil
    from ..pipeline.export import linear_arrays_from_mean, model_file_blocked
    from .problem import load_run
    if uq not in (None, "ard"):
        raise ValueError(f"reweight export: uq must be 'ard' or None, got {uq!r}")
    out, dest = pathlib.Path(out), pathlib.Path(dest)
    res = json.loads((out / "reweight.json").read_text())
    theta, rec = iterate_theta(out, spec)
    R = load_run(res["run"], config, log=log, build=uq is None)
    why = model_file_blocked(R.cfg)
    if why is not None:
        raise ValueError(f"no model file for this run: {why}")
    info, ard_res = {}, None
    if uq == "ard":
        ard_res, info = _export_uq(out, res, rec, R, theta, ard, log)
        pcfg = info.pop("_pcfg")
    else:
        pcfg = R.prob.cfg
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(dest / "model.npz", **linear_arrays_from_mean(R.data.z, R.data.E0, pcfg, theta))
    shutil.copy(pathlib.Path(res["run"]) / "theta_map.json", dest / "theta_map.json")
    if ard_res is not None:
        from ...uq.conformal import json_safe
        # float64, not the served default float32: a prediction's sigma along the data-determined directions is
        # a cancellation in R (energy rows: float32 storage moved sigma by ~1% median, up to ~50%)
        ard_res.posterior.save(dest / "posterior.npz", dtype=np.float64)
        _write_json(dest / "ard.json", json_safe(ard_res.report))
    _write_json(dest / "reweight_export.json", {**rec, "reweight": str(out.resolve()), "run": res["run"],
                                                 "plan_sha256": res["plan_sha256"], "derived": res.get("derived"),
                                                 "derived_sha256": res.get("derived_sha256"),
                                                 **({"uq": info} if info else {}),
                                                 "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    log(f"exported {rec['spec']} of {out} to {dest / 'model.npz'}" + (" with posterior.npz" if ard_res else ""))
    return dest / "model.npz"


def _export_uq(out, res, rec, R, theta, ard, log):
    from ..ard import run_ard_stage
    from ..pipeline.problem import build_problem
    s = iterate_plan_set(out, rec)
    if s is not None and (s.get("rows", "diff") != "diff" or s.get("holdout")):
        raise ValueError(f"{rec['spec']}: --uq needs a set of difference rows without holdout "
                         f"(rows {s.get('rows', 'diff')!r}, holdout {s.get('holdout')!r})")
    cfg = uq_config(R.cfg, ard)
    data, mult = reweighted_data(R, res, rec, log=log)
    b = build_problem(cfg, data, log=log)
    ar = run_ard_stage(cfg, data, b, R.theta, log=log)
    post = ar.posterior
    mean = np.asarray(post.mean, np.float64)
    if mean.shape != theta.shape:
        raise ValueError(f"the ARD posterior has {mean.shape[0]} coefficients, the iterate {theta.shape[0]}")
    fm = fit_metric(post, mean - theta, theta)
    rel = float(np.linalg.norm(mean - theta) / np.linalg.norm(theta))
    log(f"ARD posterior mean vs the iterate: fit metric {fm:.2e}, coefficients {rel:.2e}")
    if not fm <= FIT_METRIC_TOL:
        raise ValueError(f"the ARD posterior mean is not the iterate (fit metric {fm:.2e} > {FIT_METRIC_TOL:.0e}): "
                         f"the rebuilt rows differ from the reweighted fit")
    Rf = post.R
    info = {"uq": "ard", "multipliers": mult, "fit_metric": fm, "coef_rel": rel,
            "options": {k: getattr(cfg, k) for k in ("ard_prior", "ard_solver", "ard_cluster_size", "ard_cluster_by",
                                                     "ard_val_frac", "ard_coverage", "ard_groups", "ard_transfer",
                                                     "ard_press", "ard_mode")},
            "clusters": int(ar.report["n_clusters"]),
            "shape_columns": None if Rf is None else int(np.shape(Rf)[1]),
            "h": np.asarray(post.h, float).tolist(), "_pcfg": b.prob.cfg}
    return ar, info
