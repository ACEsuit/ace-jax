import csv
import dataclasses
import json
import pathlib

import numpy as np


def _dump(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)


def _write_stage(out, name, payload):
    if name == "data" and payload.perm is not None:
        np.save(out / "split_perm.npy", payload.perm)
    elif name == "radial_candidate":           # hours of learning: kept even if the gate then fails
        key, W, info = payload
        np.savez(out / f"radial_lam={key}.npz", rnl_Wnlq=np.asarray(W), steps=info["steps"],
                 theta_final=info["theta_final"])
    elif name == "map":
        _dump(out / "theta_map.json", payload.theta._asdict())
        if payload.convergence is not None:
            _dump(out / "map_convergence.json", payload.convergence)
        if payload.restarts is not None:
            _dump(out / "map_restarts.json", payload.restarts)
        if payload.sigma_type_ratios is not None:
            _dump(out / "sigma_type_ratios.json", np.asarray(payload.sigma_type_ratios).tolist())
    elif name == "rungs":
        for rung, dr in payload.draws.items():
            np.save(out / f"draws_{rung}.npy", dr)
        if "laplace" in payload.info:
            _dump(out / "laplace_info.json", payload.info["laplace"])
        if "nuts" in payload.info:
            _dump(out / "nuts_summary.json", payload.info["nuts"])
    elif name == "ard":
        _write_ard(out, payload)
    elif name == "model":
        np.savez(out / "model.npz", **payload)


def _write_ard(out, ard):
    """posterior.npz + ard.json of an ARDResult (the checkpoint and write_outputs alike)."""
    ard.posterior.save(out / "posterior.npz")
    from ...uq.conformal import json_safe
    _dump(out / "ard.json", json_safe(ard.report))      # strict JSON: an infinite q is written "inf"


def checkpoint_writer(out, names=None):
    """An on_stage callback for fit(): writes split_perm.npy, theta_map.json, map_convergence.json,
    map_restarts.json, draws_*.npy, laplace_info.json, and (uq "ard") posterior.npz,
    ard.json and the ARD-mean model.npz as each stage finishes (the run.py layout), so they survive a failure in a
    later stage.  Learned radial candidates go to radial_lam=<key>.npz (rnl_Wnlq, steps, theta_final).
    names: write only these stages (None: all)."""
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    return lambda name, payload: (names is None or name in names) and _write_stage(out, name, payload)


def _metrics_csv(path, metrics, split, extra=None):
    """extra: columns appended to every row (uq ard: ard_degenerate, issue #136)."""
    rows = [{"rung": key.split("/")[1], "quantity": q, **m, **(extra or {})}
            for key, per_q in metrics.items() if key.startswith(f"{split}/")
            for q, m in per_q.items()]
    if rows:
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def fitted_e0(res):
    """The E0 the fit ended with: the pre-fit E0, plus the joint-E0 shift (e0='lsq') at the MAP."""
    E0, pcfg = np.asarray(res.data.E0, float), res.built.prob.cfg
    if not getattr(pcfg, "e0_cols", False):
        return E0
    if res.readout is not None:
        mu = np.asarray(res.readout)
    elif getattr(res, "ard", None) is not None:          # ARD: the posterior mean the model file holds
        mu = np.asarray(res.ard.posterior.mean)
    else:
        from .export import _posterior
        mu = np.asarray(_posterior(res, res.theta)[0])
    return E0 + mu[pcfg.len_readout:pcfg.len_readout + pcfg.NZ]


def write_outputs(res, out, layout=("run",), argv=None, save_model=True, model_draws=1, log=print):
    """Write the run artefacts; with save_model, also the fitted model file
    (model.npz for the linear arm, gp_model.npz for the GP arm; see export.py)."""
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    cfg, d, b = res.config, res.data, res.built
    _dump(out / "theta_map.json", res.theta._asdict())
    if res.map.convergence is not None:         # optimiser, polish record, final |grad|, converged
        _dump(out / "map_convergence.json", res.map.convergence)
    if res.radial is not None:
        r, c = res.radial, res.config
        _dump(out / "radial_info.json", {
            "selected": r.info["selected"], "scores": r.info["scores"],
            "n_q": int(np.shape(r.W)[-1]), "n_q_requested": c.radial_n_q,   # to_analytic only widens
            "steps": c.radial_steps, "reprofile_every": c.radial_reprofile_every,
            "lam_grid": list(c.radial_lam_grid), "val_frac": c.radial_val_frac,
            "to_analytic_relres_max": r.relres_max, "n_fit": r.n_fit, "n_val": r.n_val,
            "seconds": r.seconds})
    for rung, dr in res.rungs.draws.items():
        np.save(out / f"draws_{rung}.npy", dr)
    if "nuts" in res.rungs.info:
        _dump(out / "nuts_summary.json", res.rungs.info["nuts"])
    des = getattr(b.prob, "derived", None)
    if des is not None:                                 # the derived rows' residuals per group, served mean
        from ..derived import group_report
        coef = [("ard", res.ard.posterior.mean)] if res.ard is not None else \
            [("map", v[0]) for v in (res.posteriors or {}).values() if v is not None][:1]
        rep = {k: group_report(des.group, des.w, des.y - des.P @ np.asarray(c, float)) for k, c in coef}
        _dump(out / "derived.json", {"file": str(cfg.derived), "n_rows": int(len(des.y)), "residuals": rep})
        for k, r in rep.items():
            log(f"derived rows ({k} mean): " + "; ".join(
                f"{g} n {v['n']} bias {v['bias']:+.4f} rms {v['rms']:.4f} eV" for g, v in r.items()))
        if not rep:
            log("derived rows: no stored posterior mean to report their residuals with")
    if "run" in layout:
        if d.perm is not None:
            np.save(out / "split_perm.npy", d.perm)
        if res.map.restarts is not None:
            _dump(out / "map_restarts.json", res.map.restarts)
        if res.map.sigma_type_ratios is not None:
            _dump(out / "sigma_type_ratios.json", np.asarray(res.map.sigma_type_ratios).tolist())
        if "laplace" in res.rungs.info:
            _dump(out / "laplace_info.json", res.rungs.info["laplace"])
        for key, arr in res.preds.arrays.items():
            split, rung = key.split("/")
            np.savez(out / f"pred_{split}_{rung}.npz", **arr)
        if "ridge_scores" in res.preds.pops:
            _dump(out / "pops_ridge.json", res.preds.pops["ridge_scores"])
        if "envelope" in res.preds.pops:
            np.savez(out / "pops_envelope_test.npz", **res.preds.pops["envelope"])
        _dump(out / "metrics.json", res.preds.metrics)
        _dump(out / "timings.json", res.timings)
        els = [int(e) for e in d.meta["elements"]]
        _dump(out / "config.json", {**(argv or dataclasses.asdict(cfg)), "M": int(b.prob.ind.XM.shape[0]),
                                    "len_basis": b.gpcfg.len_readout,
                                    "E0": dict(zip(map(str, els), map(float, fitted_e0(res))))})
    if "cli" in layout:
        extra = None
        if getattr(res, "ard", None) is not None:         # a degenerate ARD endpoint is served only when allowed
            extra = {"ard_degenerate": bool(res.ard.report.get("ard_degenerate", False))}
        _metrics_csv(out / "metrics.csv", res.preds.metrics, "test", extra)
        _metrics_csv(out / "metrics_ood.csv", res.preds.metrics, "ood", extra)
        if "run" not in layout:
            _dump(out / "config.json", {**(argv or {}), "M": int(b.prob.ind.XM.shape[0]),
                                        "len_basis": b.gpcfg.len_readout, "n_train": len(d.train),
                                        "n_test": len(d.test),
                                        # metrics.csv then scores the training set
                                        **({"test_is_train": True} if d.ds_test is d.ds_train else {})})
    if res.ard is not None:
        _write_ard(out, res.ard)
    if save_model:
        from .export import save_model as _save
        path = _save(res, out, n_draws=model_draws, log=log)
        if path is not None:
            log(f"fitted model: {path}")
