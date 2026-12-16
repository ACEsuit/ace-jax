"""Group reweighting of a finished linear fit (`aj reweight`): iteratively reweighted least squares on groups
of rows (derived-row groups and the V rows of a config_type) at the run's fixed hyperparameters, with exact
leave-one-fold-out validation and a guard on the rest of the training set.

    aj reweight RUN --derived ROWS.json --plan PLAN.json --out DIR [--only SET,...]
    aj reweight export DIR SET:i --out RUN2        (SET:i, SET (its primary selection) or benchmark)

`problem` builds the rows and folds, `engine` runs a plan's sets.  Outputs in DIR: plan.json (a copy; its
sha256 is in every result), reweight.json (per set: its rule, stop reason, selections and full history),
thetas_<set>.npy (one theta per iterate or grid point) and theta_benchmark.npy.

Plan (JSON): "rule" (defaults for every set), "sets" [{name, groups, tol, target, rows, holdout, grid, and
any rule field}], optional "groups" {name: {"quantity": "V", "config_type": t}} and "engine"
{"check", "qr_all_below"}; any other top-level key ("data", "about") is recorded only."""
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


def reweight(run, derived, plan_path, out, only=(), cluster_by="runs", n_guard=None, block=10,
             factors_dir=None, max_gib=None, log=print):
    """Run the sets of plan_path (all, or `only`) on the finished run `run` with the derived rows file
    `derived`; results in `out` (module docstring).  Returns the result dict."""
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
    R = load_run(run, log=log)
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
    from ... import __version__
    res.update({"plan_sha256": sha, "run": str(pathlib.Path(run).resolve()), "derived": str(pathlib.Path(derived).resolve()),
                "derived_sha256": file_sha256(derived), "ace_jax": __version__,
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


def export(out, spec, dest, log=print):
    """A run directory `dest` for an iterate of a reweight output `out`: model.npz (the run's model with the
    iterate's coefficients), theta_map.json (the run's hyperparameters, unchanged) and reweight_export.json."""
    import shutil
    from ..pipeline.export import linear_arrays_from_mean, model_file_blocked
    from .problem import load_run
    out, dest = pathlib.Path(out), pathlib.Path(dest)
    res = json.loads((out / "reweight.json").read_text())
    theta, rec = iterate_theta(out, spec)
    R = load_run(res["run"], log=log)
    why = model_file_blocked(R.cfg)
    if why is not None:
        raise ValueError(f"no model file for this run: {why}")
    pcfg = R.prob.cfg
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(dest / "model.npz", **linear_arrays_from_mean(R.data.z, R.data.E0, pcfg, theta))
    shutil.copy(pathlib.Path(res["run"]) / "theta_map.json", dest / "theta_map.json")
    _write_json(dest / "reweight_export.json", {**rec, "reweight": str(out.resolve()), "run": res["run"],
                                                 "plan_sha256": res["plan_sha256"], "derived": res.get("derived"),
                                                 "derived_sha256": res.get("derived_sha256"),
                                                 "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    log(f"exported {rec['spec']} of {out} to {dest / 'model.npz'}")
    return dest / "model.npz"


def add_parser(sub):
    p = sub.add_parser("reweight", help="reweight groups of rows of a finished linear fit by IRLS with exact "
                                        "leave-one-fold-out stopping (aj reweight export DIR SET:i --out RUN2 "
                                        "writes an iterate's model)")
    p.add_argument("run", help="the finished aj fit run directory (fit.yaml, theta_map.json)")
    p.add_argument("--derived", required=True, help="derived rows file (aj fit --derived format) of the groups")
    p.add_argument("--plan", required=True, help="plan JSON: rule, sets, optional groups")
    p.add_argument("--out", required=True)
    p.add_argument("--only", default="", help="comma-separated set names (default: every set)")
    p.add_argument("--cluster-by", default="runs",
                   help="validation folds of the target configurations: 'runs' (detected MD runs) or an info key")
    p.add_argument("--n-guard", type=int, default=None, help="guard configurations (default 200)")
    p.add_argument("--run-block", type=int, default=10,
                   help="frames per fold for variable-cell trajectories under --cluster-by runs")
    p.add_argument("--factors-dir", default=None,
                   help="memory-map the leave-out factors in this directory instead of holding them in memory")
    p.add_argument("--max-gib", type=float, default=None, help="refuse when the leave-out factors need more")
    e = sub.add_parser("reweight-export", help="(aj reweight export) a run directory with the model of a "
                                               "reweighting iterate")
    e.add_argument("dir", help="the aj reweight output directory")
    e.add_argument("spec", help="SET:i, SET (its primary selection) or benchmark")
    e.add_argument("--out", required=True)


def run(a):
    if a.cmd == "reweight-export":
        export(a.dir, a.spec, a.out)
        return
    t0 = time.time()

    def log(*s):
        print(f"[{time.time() - t0:7.0f} s]", *s, flush=True)
    reweight(a.run, a.derived, a.plan, a.out, only=a.only.split(","), cluster_by=a.cluster_by, n_guard=a.n_guard,
             block=a.run_block, factors_dir=a.factors_dir, max_gib=a.max_gib, log=log)
