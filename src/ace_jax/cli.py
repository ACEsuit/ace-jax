"""python -m acegp.cli: fit the hybrid GP on an extxyz dataset with an exported
ACE model, run the requested rungs of the ladder, write draws and the metrics
table (per atom energies in meV/atom, forces in eV/A, virials in eV)."""
import argparse
import json
import os
import pathlib

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from .eval import highest_precision
from .fit.data import load_configs
from .fit.pipeline.objective import _pad_to_multiple  # noqa: F401  (moved to the pipeline; kept importable)


def _add_fit_args(p):
    p.add_argument("--config", default=None,
                   help="a fit.yaml run file (flag names as keys, the basis in a `basis:` block); "
                        "command-line flags override it")
    p.add_argument("--model", default=None,
                   help="an ACE basis/model .npz (or give --order/--max-degree to build the basis)")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--train", help="training extxyz (with --test, or tested on itself)")
    src.add_argument("--data", help="one extxyz split by a seeded permutation (--ntrain/--ntest/--test-start)")
    p.add_argument("--test"); p.add_argument("--ood", help="extra out-of-distribution test extxyz")
    p.add_argument("--ntrain", type=int, default=800); p.add_argument("--ntest", type=int, default=200)
    p.add_argument("--test-start", type=int, default=None)
    p.add_argument("--energy-key", default="energy")
    p.add_argument("--force-key", default="forces"); p.add_argument("--virial-key", default="virial")
    p.add_argument("--stress-key", default=None,
                   help="stress label (eV/A^3, 3x3 or Voigt-6) used as the virial, virial = -stress * volume, when a config has no virial label")
    p.add_argument("--weights", default=None,
                   help='JSON: an ACEfit weights dict {"default": {"E":..,"F":..,"V":..}, <config_type>: ..} '
                        'or a list of weight factors [{"Structural": {}}, {"ConfigType": {...}}]; '
                        'or the path of a .json file holding either')
    p.add_argument("--e0", choices=["model", "lsq", "prefit"], default="model",
                   help="per-species E0: the model's (default); lsq fits it jointly with the readout (a wide "
                        "prior around a least-squares start); prefit fixes it at least squares on the training "
                        "energies before the fit")
    p.add_argument("--baseline", default=None, help="dimer_mean.npz: fit the residual to this pair mean")
    p.add_argument("--configs-per-batch", type=int, default=8)
    p.add_argument("--batch-pack", choices=["auto", "on", "off"], default="auto",
                   help="size-aware batching: pack configs into batches by an atom budget (the largest "
                        "config) instead of fixed groups of --configs-per-batch; auto = only when the "
                        "fixed layout would pad badly (mixed bulk + big cells)")
    p.add_argument("--m-per-species", type=int, default=0,
                   help="inducing points per species of the residual GP. 0 (default) = linear ACE; > 0 adds "
                        "the GP arm (experimental, advanced: much slower and more memory; try 6-100)")
    p.add_argument("--kernel", default="cosine", choices=["cosine", "matern32"])
    p.add_argument("--no-bump", action="store_true")
    p.add_argument("--density", choices=["none", "pair", "pca"], default="none",
                   help="GP feature map: full descriptor, pair densities, or a PCA view (--pca-d)")
    p.add_argument("--pca-d", type=int, default=128)
    p.add_argument("--embedding", default=None, help="MACE element table (JSON): frozen species coregionalization")
    p.add_argument("--objective", default="lml", choices=["lml", "loo"])
    p.add_argument("--lml", choices=["device", "host-cache"], default="device",
                   help="host-cache: cache the linear design rows in host RAM (GP, pair|pca, L-BFGS, map only)")
    p.add_argument("--lml-solver", choices=["qr", "svd", "cholesky"], default="qr",
                   help="linear arm: the evidence and posterior by QR (stable; default), by one SVD (svd: the "
                        "MAP's evaluations O(L) after one SVD, as stable as QR; shared noise only, else QR), or by "
                        "a Cholesky of the Gram (faster at large basis, but loses accuracy when the fit nearly "
                        "interpolates its data). The GP arm always uses the Cholesky")
    p.add_argument("--row-precision", choices=["float64", "float32"], default="float64",
                   help="float32: compute the design rows (and, on a GPU, their QR) in float32, the bulk "
                        "of a fit's work; the evidence and coefficients stay float64. Linear arm with the QR "
                        "solver only: the GP arm and --learn-radial are not supported yet")
    p.add_argument("--row-check", action="store_true",
                   help="with --row-precision float32: after the MAP, refit on statistics perturbed at "
                        "float32 rounding and record how much the training RMSE changes (warns above 10%%; "
                        "it costs a second MAP)")
    p.add_argument("--opt", choices=["adam", "lbfgs"], default="lbfgs",
                   help="hyperparameter MAP optimiser: lbfgs (default) = bounded L-BFGS-B, then (linear arm, "
                        "see --map-polish) a Newton polish to a stationary point; adam = numpyro SVI for "
                        "--map-steps steps, which can stop far from the optimum on large data")
    p.add_argument("--map-polish", choices=["auto", "on", "off"], default="auto",
                   help="Newton polish of the L-BFGS MAP to a stationary point, with the exact Hessian built "
                        "one Hessian-vector product per free hyperparameter (~2.3x the gradient's memory). "
                        "auto (default): on for the linear arm, off for the GP arm, where each HVP is a "
                        "forward-over-reverse pass through the streamed objective (one gradient can take a "
                        "minute, a polish hours at large scale)")
    p.add_argument("--strict", action="store_true",
                   help="fail, instead of warning, when the MAP ends away from a stationary point (a "
                        "predicted Newton gain above 1e-3 nats)")
    p.add_argument("--noise", choices=["auto", "per-quantity", "shared"], default="auto",
                   help="noise hyperparameters: per-quantity learns sigma_E, sigma_F and sigma_V separately, and at "
                        "the optimum each cancels its quantity's --weights; shared learns ONE sigma for every "
                        "weighted row (ACEpotentials' BLR), so the E:F:V weights set the balance. auto (default): "
                        "shared when --weights is given, per-quantity otherwise (and per-quantity where shared is "
                        "not available: --sigma-type, joint ARD, --solver lstsq)")
    p.add_argument("--solver", choices=["evidence", "lstsq"], default="evidence",
                   help="lstsq: plain weighted least squares with no prior (teaching; overfits a large basis)")
    p.add_argument("--map-restarts", type=int, default=1, help="L-BFGS multi-start (best log-posterior)")
    p.add_argument("--init", default=None, help="theta_map.json to start the MAP from")
    p.add_argument("--checkpoint", default=None, metavar="DIR",
                   help="resumable fit: save the training statistics (CPU) every --checkpoint-every minutes and "
                        "the MAP's best hyperparameters to DIR; rerunning the same command resumes from them "
                        "(GBs: 8 L^2 bytes per quantity)")
    p.add_argument("--mpi", action="store_true",
                   help="shard the training statistics over MPI ranks (run under srun/mpirun, one rank per node; "
                        "needs the [mpi] extra): each rank streams every N-th batch, the factors are merged onto "
                        "rank 0, which runs the rest of the fit")
    p.add_argument("--stats-only", action="store_true",
                   help="stop after the training statistics, saved to --checkpoint DIR (with --mpi: merged into one "
                        "file): the first job of a two-job fit; the same command without --stats-only and --mpi, "
                        "on one node, then runs only the MAP")
    p.add_argument("--checkpoint-every", type=float, default=45.0, metavar="MIN",
                   help="minutes between training-statistics checkpoints (default 45)")
    p.add_argument("--rungs", default="map",
                   help="comma-separated from map,laplace,pathfinder,vi,nuts (default map; the others add "
                        "hyperparameter draws and cost far more than the MAP)")
    p.add_argument("--n-draws", type=int, default=100)
    p.add_argument("--laplace", choices=["svi", "fd"], default="svi")
    p.add_argument("--map-steps", type=int, default=500,
                   help="MAP iterations: L-BFGS-B iterations (at most 4x as many evaluations), or Adam steps")
    p.add_argument("--vi-steps", type=int, default=2000)
    p.add_argument("--nuts-warmup", type=int, default=500); p.add_argument("--nuts-samples", type=int, default=500)
    p.add_argument("--nuts-chains", type=int, default=4); p.add_argument("--r0", type=float, default=None,
                   help="typical nearest-neighbour distance (A); centres the GP hyperprior "
                        "(default when building the basis: its mean bond length)")
    p.add_argument("--uq", choices=["blr", "pops", "ard", "ard-gp"], default="blr",
                   help="pops/ard: linear arm (--m-per-species 0); ard = ARD posterior with a "
                        "calibrated per-atom forces_std (see --ard-variance), writes posterior.npz; "
                        "ard-gp: the same calibrated force UQ on the GP arm (--m-per-species > 0), from the "
                        "jackknife-sandwich posterior over [B | k(B, B_M)] at the MAP hyperparameters; "
                        "writes gp_model.npz (the ARD mean) and posterior.npz")
    p.add_argument("--ard-mode", choices=["joint", "sequential"], default="joint",
                   help="joint: noise + ARD scales by evidence; sequential: ARD only, one Gram (low memory "
                        "with --uq ard; --uq ard-gp still holds ~4 Dt^2 joint arrays)")
    p.add_argument("--ard-variance", choices=["sandwich", "kappa"], default="sandwich",
                   help="ARD force-uncertainty shape: sandwich (default) = delete-one-cluster PRESS jackknife "
                        "(misspecification-robust); kappa = the posterior A^-1 shape. Both get the "
                        "per-group scales")
    p.add_argument("--ard-solver", choices=["auto", "qr", "cholesky"], default="auto",
                   help="ard: factorisation of the ARD evidence and posterior -- qr (auto with --uq ard) factors the "
                        "data rows, so the prior floor can sit decades lower than cholesky's (auto with --uq ard-gp)")
    p.add_argument("--ard-cond-max", type=float, default=None,
                   help="ard: the prior floor keeps cond(S) below this (default: 1e22 qr, 1e14 cholesky)")
    p.add_argument("--ard-prior", choices=["fit", "fixed"], default="fit",
                   help="ard: fit = the ARD scales by evidence (default); fixed = keep the MAP's own prior (the BLR "
                        "fit's single sigma_c) in the hold-out fits and the served posterior, so the calibrated "
                        "per-atom forces and the jackknife shape are those of the BLR posterior")
    p.add_argument("--ard-allow-degenerate", action="store_true",
                   help="ard: write the posterior even when every ARD scale ends on the prior floor with the "
                        "evidence pointing below it (by default the fit stops with an error)")
    p.add_argument("--ard-val-frac", type=float, default=0.2,
                   help="stratified train fraction held out to score the per-group force scales "
                        "(rms factor and conformal quantile) with the hold-out posterior")
    p.add_argument("--force-shape", choices=["iso", "aniso"], default="aniso",
                   help="ard: anisotropic (Mahalanobis, default) or isotropic (|e|/sqrt(v/3), spherical radius) conformal force scores")
    p.add_argument("--ard-coverage", type=float, default=0.9,
                   help="ard: nominal coverage 1 - alpha of the per-group conformal quantile")
    p.add_argument("--ard-groups", choices=["distortion", "none"], default="distortion",
                   help="ard: conformal groups = distortion bands x [z = z*] (8), or none (2)")
    p.add_argument("--ard-cluster-size", type=float, default=3.0,
                   help="ard: sandwich block side in units of r_cut ('inf': whole configurations)")
    p.add_argument("--ard-cluster-by", default=None, metavar="KEY|runs",
                   help="ard: jackknife clusters -- configurations sharing the value of info[KEY] form one cluster "
                        "(e.g. an MD run id); 'runs' detects runs (same config_type, size and cell, consecutive). "
                        "Default: each configuration (split by --ard-cluster-size)")
    p.add_argument("--derived", default=None, metavar="ROWS.json",
                   help="derived rows (ace_jax.fit.derived): fixed combinations of training energies fitted as extra "
                        "energy rows, e.g. defect - bulk differences; needs --train (ids index the training file)")
    p.add_argument("--ard-press", choices=["exact", "block"], default="exact",
                   help="ard: PRESS correction of the jackknife scores (exact: per-cluster solve; block: block approximation)")
    p.add_argument("--ard-transfer", choices=["exponent", "sqrt", "none"], default="exponent",
                   help="ard: carry the hold-out scales to the served posterior by (N/N_fit)^beta -- exponent: "
                        "beta fitted per run from a second, smaller hold-out fit (clipped to [0, 1/2]); "
                        "sqrt: beta = 1/2; none: beta = 0")
    p.add_argument("--ard-n-min", type=int, default=20,
                   help="ard: groups with fewer configurations borrow a neighbouring group's scales")
    p.add_argument("--no-ard-support", action="store_true",
                   help="ard: skip the covariate-shift support reference")
    p.add_argument("--ard-support-features", choices=["raw", "normalised"], default="raw",
                   help="ard: support-reference features -- raw descriptors, or normalised (unit-norm descriptor "
                        "plus log-norm channels per body order, which flag atoms losing neighbours)")
    p.add_argument("--learn-radial", action="store_true",
                   help="learn the tensor radials (VarPro, held-out gate) before the fit; the saved model "
                        "is marked radial_learned and splined at deploy time")
    p.add_argument("--radial-n-q", type=int, default=12,
                   help="tensor-radial polynomial span after widening (with --learn-radial)")
    p.add_argument("--radial-steps", type=int, default=300,
                   help="optimiser iterations per roughness weight (with --learn-radial)")
    p.add_argument("--radial-reprofile-every", type=int, default=100,
                   help="re-fit the evidence hyperparameters every this many radial steps; each re-fit "
                        "restarts the optimiser (with --learn-radial)")
    p.add_argument("--radial-opt", choices=["lbfgs", "newton"], default="lbfgs",
                   help="radial optimiser: L-BFGS-B, or trust-region Newton with exact Hessian-vector "
                        "products (each costs about two gradients; capped by --radial-cg-iters per iteration)")
    p.add_argument("--radial-cg-iters", type=int, default=20,
                   help="Hessian-vector products per Newton iteration, at most (with --radial-opt newton)")
    p.add_argument("--radial-lam-grid", default="0,1e-2",
                   help="comma-separated relative roughness weights the gate picks among, "
                        "alongside the initial radials (with --learn-radial)")
    p.add_argument("--radial-val-frac", type=float, default=0.2,
                   help="fraction of the training configs held out for the gate (with --learn-radial)")
    p.add_argument("--pops-ridge", default="auto")
    p.add_argument("--seed", type=int, default=0); p.add_argument("--out", default=None)
    p.add_argument("--model-draws", type=int, default=1,
                   help="GP arm: hyperparameter draws stored in gp_model.npz (1 = the MAP; more = "
                        "evenly spaced draws of the last rung, each adding a (Dt, Dt) factor)")
    p.add_argument("--no-save-model", action="store_true",
                   help="skip writing the fitted model (model.npz linear / gp_model.npz GP)")
    p.add_argument("--devices", type=int, default=1,
                   help="shard sufficient statistics over this many devices (experimental)")
    return p


def _parse_weights(s):
    """(ACEfit weights dict, factor list): exactly one is set, from one JSON string."""
    from .fit.weights import ConfigType, PerConfig, Quantity, Structural
    if not s:
        return None, None
    if not s.lstrip().startswith(('{', '[', '"')):
        if not pathlib.Path(s).is_file(): raise ValueError(f"--weights {s!r} is neither JSON nor an existing file")
        s = pathlib.Path(s).read_text()  # a path to a JSON file works as well as the string
    v = json.loads(s)
    if isinstance(v, dict):
        return v, None
    if isinstance(v, list):
        cls = {"Structural": Structural, "Quantity": Quantity, "ConfigType": ConfigType, "PerConfig": PerConfig}
        return None, [cls[name](**kw) for entry in v for name, kw in entry.items()]
    raise ValueError("--weights must be a JSON object (ACEfit weights) or a JSON list (weight factors)")


def _fit_config(a):
    """FitConfig for `ace-jax fit` arguments, keeping the CLI's historical defaults
    (model E0, run_pathfinder's own 16 samples / 15 iterations) and its statistics
    rule ("auto": the fit's QR statistics are reused, being bitwise a recompute's; the
    GP and Cholesky objectives' split statistics are not, so those recompute per draw)."""
    from .fit.pipeline import FitConfig
    weights, factors = _parse_weights(a.weights)
    rungs = tuple(r.strip() for r in a.rungs.split(","))
    ridge = a.pops_ridge if a.pops_ridge in ("auto", "blr") else float(a.pops_ridge)
    cfg = FitConfig(
        model=a.model if a.model is not None else _basis_spec(a, embedding=a.basis_embedding),
        arm="gp" if a.m_per_species > 0 else "linear", energy_key=a.energy_key,
        force_key=a.force_key, virial_key=a.virial_key, stress_key=a.stress_key, ntrain=a.ntrain, ntest=a.ntest,
        test_start=a.test_start, seed=a.seed, batch=a.configs_per_batch,
        batch_pack=a.batch_pack, weights=weights, factors=factors,
        baseline=a.baseline, e0=a.e0, m_per_species=a.m_per_species, kernel=a.kernel, bump=not a.no_bump,
        density=a.density, pca_d=a.pca_d, embedding=a.embedding, r0=a.r0, objective=a.objective,
        lml=a.lml, lml_solver=a.lml_solver, row_precision=a.row_precision, row_check=a.row_check, devices=a.devices, opt=a.opt, map_steps=a.map_steps, map_restarts=a.map_restarts,
        map_polish=a.map_polish, strict=a.strict, noise=a.noise, checkpoint=a.checkpoint, mpi=a.mpi, stats_only=a.stats_only,
        checkpoint_every=a.checkpoint_every,
        init=json.load(open(a.init)) if a.init else None, rungs=rungs, laplace=a.laplace,
        n_draws=a.n_draws, vi_steps=a.vi_steps, nuts_warmup=a.nuts_warmup, nuts_samples=a.nuts_samples,
        nuts_chains=a.nuts_chains, uq=a.uq, ard_mode=a.ard_mode, ard_variance=a.ard_variance, ard_val_frac=a.ard_val_frac,
        ard_force_shape=a.force_shape, ard_coverage=a.ard_coverage, ard_groups=a.ard_groups,
        ard_cluster_size=a.ard_cluster_size, ard_cluster_by=a.ard_cluster_by, derived=a.derived, ard_press=a.ard_press, ard_n_min=a.ard_n_min,
        ard_transfer=a.ard_transfer, ard_support=not a.no_ard_support, ard_solver=a.ard_solver,
        ard_cond_max=a.ard_cond_max, ard_allow_degenerate=a.ard_allow_degenerate, ard_prior=a.ard_prior,
        ard_support_features=a.ard_support_features,
        learn_radial=a.learn_radial, radial_n_q=a.radial_n_q, radial_steps=a.radial_steps,
        radial_reprofile_every=a.radial_reprofile_every, radial_opt=a.radial_opt, radial_cg_iters=a.radial_cg_iters,
        radial_lam_grid=tuple(float(x) for x in str(a.radial_lam_grid).split(",") if x.strip()),
        radial_val_frac=a.radial_val_frac,
        solver=a.solver, predict_train=False, pops_ridge=ridge,
        predict_stats="auto", pf_samples=16, pf_maxiter=15)
    return cfg.validate()


def _check_fit_args(p, a):
    """Cross-flag rules for `aj fit` that argparse cannot express (run after any
    fit.yaml merge, so the file may supply what the command line leaves out)."""
    building = a.order is not None or a.max_degree is not None
    if a.model is None and not building:
        p.error("give one of --model, --order/--max-degree, or --config")
    if a.model is not None and building:
        p.error("--model and --order/--max-degree are alternatives: give one")
    if building and (a.order is None or a.max_degree is None):
        p.error("--order and --max-degree go together")
    if a.train is None and a.data is None:
        p.error("one of the arguments --train --data is required")
    if a.out is None:
        p.error("the following arguments are required: --out")
    if a.model is not None and a.r0 is None:
        p.error("--r0 is required with --model")


def run(a):
    """aj fit.  While it runs, stdout is line-buffered (a log redirected to a file follows the fit
    line by line, not only at exit) and <out>/progress.jsonl receives one JSON event per stage,
    MAP evaluation and radial-learning round (`fit.linear.progress`)."""
    import contextlib
    import os
    import sys
    from .fit.linear.progress import emit, progress_file
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if getattr(a, "mpi", False):
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        if comm.Get_rank() > 0:          # a statistics worker: no log, no progress file, no outputs
            from .fit.pipeline.run import StatsOnlyDone
            from .fit.stats import MPIWorkerDone
            with open(os.devnull, "w") as null, contextlib.redirect_stdout(null):
                try:
                    _run_fit(a)
                except (MPIWorkerDone, StatsOnlyDone):
                    pass
            return {}
        print(f"mpi: {comm.Get_size()} ranks (training statistics sharded; rank 0 fits)")
    with progress_file(out / "progress.jsonl"):
        emit("fit", status="start", argv=getattr(a, "_argv", None))
        from .fit.pipeline.run import StatsOnlyDone
        try:
            metrics = _run_fit(a)
        except StatsOnlyDone:
            emit("fit", status="stats-only")
            return {}
        emit("fit", status="done", test=metrics)          # {rung: {quantity: {rmse, mae, ...}}}
    return metrics


def _run_fit(a):
    from .fit.pipeline import fit, load_fit_data, write_outputs
    from .fit.pipeline.outputs import checkpoint_writer
    from .fit.linear.progress import stage
    cfg = _fit_config(a)
    with stage("data"):
        data = (load_fit_data(cfg, data=a.data, ood=a.ood) if a.data
                else load_fit_data(cfg, train=a.train, test=a.test, ood=a.ood))
    if a.r0 is None:
        print(f"r0 {data.r0:.3f} A (mean bond length of the basis; pass --r0 to override)")
    # hand the only reference to fit: --learn-radial swaps the model (and FitData.basis's), so the
    # pre-radial FitData -- its model, datasets and npz -- is not kept alive here for the whole run
    held = [data]
    del data
    # write_outputs writes the rest at the end; learned radials are hours of work, so keep them as they finish
    res = fit(cfg, held.pop(), on_stage=checkpoint_writer(a.out, names=("radial_candidate",)))
    data = res.data
    a.noise = res.config.noise         # --noise auto as validate() resolved it: config.json and fit.yaml record that
    with stage("outputs"):
        write_outputs(res, a.out, layout=("cli",), argv=vars(a), save_model=not a.no_save_model,
                      model_draws=a.model_draws)
    from . import runfile
    fit_p = _parser()._subparsers._group_actions[0].choices["fit"]
    runfile.write(pathlib.Path(a.out) / "fit.yaml",
                  runfile.resolved(a, data, fit_dests=runfile._dests(fit_p), argv=getattr(a, "_argv", [])))
    return {key.split("/")[1]: m for key, m in res.preds.metrics.items() if key.startswith("test/")}


def _is_operator(path):
    """A model file written by `operators.io.save` (meta kind "operator")."""
    if not str(path).endswith(".npz"):
        return False
    z = np.load(path)
    return "meta_json" in z.files and json.loads(bytes(z["meta_json"]).decode()).get("kind") == "operator"


def _is_density(path):
    """An operator model file with a centred part (`operators.centred`: an electron-density model)."""
    return json.loads(bytes(np.load(path)["meta_json"]).decode()).get("centred") is not None


def _eval_operator(a):
    """`aj eval` of a Hamiltonian model file, through `HamiltonianCalculator`.

    --data a directory of reference blocks (ace-jax operator caches *.npz, or subdirectories in
    the DeepH layout): prints the block errors of every channel, on-site and off-site, and the
    electronic-structure errors of the model's eigenvalues (its H and its S) against the
    reference's on the --kpts grid, bands within --window of the reference Fermi level
    (`ham.cli.score`, `ham.metrics`: band errors at a common zero and from own Fermi levels, Fermi
    level, band energy, density of states; --metrics-out writes the per-structure records as JSON).
    --data an extxyz file: the band energy, Fermi level, forces and stress of each structure;
    --out writes them back as <prefix>band_energy, <prefix>free_energy, <prefix>fermi_level
    (info), <prefix>forces (arrays) and <prefix>stress (info, periodic cells).
    --blocks-out DIR: the predicted H and S of structure i in DIR/<i>, DeepH layout."""
    from ase import Atoms
    from ase.stress import voigt_6_to_full_3x3_stress
    from .ham import cli as hc
    calc = hc._calc(a, tuple(a.kpts))
    p = a.prefix
    if os.path.isdir(a.data):
        hc.score(calc, a.data, a.window, a.metrics_out, a.blocks_out)
        return

    def blocks_out(i, at):
        if a.blocks_out:
            calc.write_results(os.path.join(a.blocks_out, f"{i:04d}"), at)

    configs = load_configs(a.data, energy_key=a.energy_key, force_key=a.force_key, virial_key=a.virial_key, stress_key=a.stress_key)
    frames = None
    if a.out:
        from ase_extxyz.io import read_cextxyz
        frames = list(read_cextxyz(a.data, index=":", create_calc=False))
    print("structure  atoms   band energy / atom   Fermi level   max |F|")
    for i, c in enumerate(configs):
        at = Atoms(numbers=c.numbers, positions=c.positions, cell=c.cell, pbc=c.pbc)
        at.calc = calc
        E, F = float(at.get_potential_energy()), np.asarray(at.get_forces())
        print(f"{i:9d} {len(at):6d} {E / len(at):20.6f} {calc.get_fermi_level():13.6f} {np.abs(F).max():9.4f}")
        if frames is not None:
            f = frames[i]
            f.info[f"{p}band_energy"], f.info[f"{p}free_energy"], f.info[f"{p}fermi_level"] = E, float(calc.results["free_energy"]), calc.get_fermi_level()
            f.arrays[f"{p}forces"] = F
            if at.pbc.all():
                f.info[f"{p}stress"] = voigt_6_to_full_3x3_stress(np.asarray(at.get_stress()))
        blocks_out(i, at)
    if frames is not None:
        from ase_extxyz.io import write_cextxyz
        write_cextxyz(a.out, frames)
        print(f"wrote {a.out}")


def cmd_eval(a):
    """Evaluate a fitted/exported model on a dataset.  Prints the per-config-type E/F/V
    RMSE table (fit/report.py) for the labels present, and with --out writes the input
    structures back as extxyz with every original label kept and the predictions added:
    info <prefix>energy (eV) and <prefix>stress (3x3, eV/A^3, periodic cells only),
    arrays <prefix>forces (eV/A); a gp_model.npz adds info <prefix>energy_std and arrays
    <prefix>forces_std, --posterior (ARD) arrays <prefix>forces_std.  The structures go
    through the ase-extxyz plugin (create_calc=False: no label moves into a calculator).
    Without a posterior or GP, every config is evaluated in batches (`batch.BatchCalculator`:
    configs padded into size buckets, neighbour lists built on the device, one compile per
    bucket); with one, config by config through its calculator.  A linear model is evaluated
    exactly (lean, never splined: spline_tol=None).

    An operator model (`operators.io`, a Hamiltonian): `_eval_operator`; one with a centred part
    (an electron-density model): the density errors against --data's density files
    (`ham.cli.density_score`; --metrics-out writes the per-structure records as JSON)."""
    if _is_operator(a.model):
        if _is_density(a.model):                          # a density model: `ham.cli.density_score` on --data's density files
            from .ham import cli as hc
            return hc.cmd_density_eval(a)
        return _eval_operator(a)
    from ase import Atoms
    from ase.stress import voigt_6_to_full_3x3_stress
    from .fit.data import VOIGT
    from .fit.report import format_rmse_table, rmse_by_type
    keys = dict(energy_key=a.energy_key, force_key=a.force_key, virial_key=a.virial_key, stress_key=a.stress_key)
    configs = load_configs(a.data, **keys)
    frames = None
    if a.out:                 # passed through as ASE Atoms: create_calc=False keeps every label as written
        from ase_extxyz.io import read_cextxyz
        frames = list(read_cextxyz(a.data, index=":", create_calc=False))
    gp = str(a.model).endswith(".npz") and "gp_json" in np.load(a.model).files   # gp_model.npz from `fit`
    ard = getattr(a, "posterior", None) is not None
    if gp and ard:
        from .fit.ard import ARDPosterior
        if ARDPosterior.load(a.posterior).prior_root.M == 0:
            raise ValueError("--posterior is a linear `fit --uq ard` posterior: it belongs with its model.npz, "
                             "not a gp_model.npz (a GP model takes the posterior.npz of `fit --uq ard-gp`)")
    if gp and ard and getattr(a, "shape_path", "rows") == "committee":
        raise ValueError("--shape-path committee is the linear --uq ard path; a gp_model.npz (--uq ard-gp) "
                         "uses the design rows")
    if gp:
        from .calc.gp import GPCalculator          # --posterior: the posterior.npz of `fit --uq ard-gp`
        calc = GPCalculator.from_file(a.model, deriv_dtc=not getattr(a, "no_deriv_dtc", False),
                                      posterior=a.posterior if ard else None)
    elif ard:
        from .calc.point import ACECalculator
        calc = ACECalculator(a.model, posterior=a.posterior, spline_tol=None, shape_path=getattr(a, "shape_path", "rows"))
    batch = None
    if not gp and not ard:            # no per-config uncertainty: the whole dataset in batches
        from .batch import BatchCalculator
        batch = BatchCalculator(a.model, spline_tol=None).calculate(
            [Atoms(numbers=c.numbers, positions=c.positions, cell=c.cell, pbc=c.pbc) for c in configs])
    # --per-atom (ARD): a separate extxyz of the served per-atom arrays, unprefixed
    # (forces_pred, forces_std, forces_q, forces_group, forces_cov, forces_q_mahal, support_*)
    per_atom, served = [], {}
    if ard:
        post = calc.posterior
        want_pa = bool(getattr(a, "per_atom", None))
        if want_pa and post.group_table is None:
            print("note: schema-2 posterior: forces_q/forces_group/forces_cov are not written "
                  "(refit with --uq ard)")
        served = {"q": want_pa and post.group_table is not None,
                  "mahal": want_pa and post.group_table is not None and post.force_shape == "aniso",
                  "support": want_pa and getattr(a, "support", False)}
        if served["support"] and gp:
            print("note: the support diagnostic is served for a linear model.npz only: support_ok/support_q "
                  "are not written")
            served["support"] = False
        if served["support"] and post.support is None:
            print("note: this posterior has no support reference: support_ok/support_q are not written")
            served["support"] = False
    p = a.prefix
    Em, Fm, Vm = [], [], []
    with highest_precision():
        for i, c in enumerate(configs):
            at = Atoms(numbers=c.numbers, positions=c.positions, cell=c.cell, pbc=c.pbc)
            if batch is not None:
                E, F = float(batch.energy[i]), batch.forces[i]
                S = batch.stress[i] if at.pbc.all() else None
            else:
                at.calc = calc
                E, F = float(at.get_potential_energy()), np.asarray(at.get_forces())
                S = np.asarray(at.get_stress()) if at.pbc.all() else None      # Voigt xx yy zz yz xz xy
            Em.append(E); Fm.append(F)
            Vm.append(np.full(6, np.nan) if S is None else -S * at.get_volume())   # the virial, VOIGT order
            s_ard = (np.asarray(calc.get_property("forces_std", at))           # on request: E/F reused
                     if ard and (frames is not None or getattr(a, "per_atom", None)) else None)
            if frames is not None:
                f = frames[i]
                f.info[f"{p}energy"] = E
                f.arrays[f"{p}forces"] = F
                if S is not None:
                    f.info[f"{p}stress"] = voigt_6_to_full_3x3_stress(S)
                if gp and "energy_std" in calc.results:      # not for an ard-gp model (no posterior factor)
                    f.info[f"{p}energy_std"] = float(calc.results["energy_std"])
                if gp and "forces_std" in calc.results:
                    f.arrays[f"{p}forces_std"] = np.asarray(calc.results["forces_std"])
                if ard:
                    f.arrays[f"{p}forces_std"] = s_ard
            if ard and getattr(a, "per_atom", None):
                out_at = Atoms(numbers=c.numbers, positions=c.positions, cell=c.cell, pbc=c.pbc)
                out_at.arrays["forces_pred"] = F
                out_at.arrays["forces_std"] = s_ard
                if served["q"]:
                    out_at.arrays["forces_q"] = np.asarray(calc.get_property("forces_q", at))
                    out_at.arrays["forces_group"] = np.asarray(calc.get_property("forces_group", at))
                    if served["mahal"]:
                        out_at.arrays["forces_cov"] = np.asarray(
                            calc.get_property("forces_cov", at)).reshape(len(at), 9)
                        out_at.arrays["forces_q_mahal"] = np.asarray(calc.get_property("forces_q_mahal", at))
                if served["support"]:
                    sup = calc.get_property("forces_support", at)
                    out_at.arrays["support_ok"] = np.asarray(sup["support_ok"], bool)
                    out_at.arrays["support_q"] = np.asarray(sup["support_q"], float)
                per_atom.append(out_at)
    nat = np.array([len(c.numbers) for c in configs])
    E = np.array([np.nan if c.energy is None else c.energy for c in configs])
    F = np.concatenate([np.full((len(c.numbers), 3), np.nan) if c.forces is None else c.forces for c in configs])
    V = np.array([np.full(6, np.nan) if c.virial is None else [c.virial[i, j] for i, j in VOIGT] for c in configs])
    print(format_rmse_table(rmse_by_type([c.config_type for c in configs], nat, E, np.array(Em),
                                         F, np.concatenate(Fm), V, np.array(Vm)), f"{a.data} vs {a.model}"))
    if frames is not None:
        out = pathlib.Path(a.out).expanduser()
        if out.parent and str(out.parent) != ".":
            out.parent.mkdir(parents=True, exist_ok=True)
        from ase_extxyz.io import write_cextxyz
        write_cextxyz(str(out), frames)
        print(f"wrote {len(frames)} configurations with predictions ({p}energy, {p}forces, ...) to {out}")
    if per_atom:
        from ase.io import write as _write
        _write(a.per_atom, per_atom)
        print(f"wrote per-atom uncertainty arrays for {len(per_atom)} configs to {a.per_atom}")
    return 0


_NEED3 = "this posterior predates schema 3; refit with --uq ard"
_ARD_ONLY = "aj calibrate supports --uq ard posteriors only, not --uq ard-gp"


class UsageError(ValueError):
    """A user-facing condition: `main` prints "aj <cmd>: error: ..." and exits 2 instead of a traceback."""


def _print_group_table(t):
    d = t.to_dict() if hasattr(t, "to_dict") else t
    merged = {int(k): int(src) for k, src in d["merged"]}
    print(f"{'g':>2} {'n_cfg (T_val/U)':>16} {'lam_rms':>9} {'q':>8} {'r':>7}")
    for g in range(len(d["q"])):
        line = (f"{g:>2} {d['n_cfg'][g]:>6} ({d['n_cfg_val'][g]}/{d['n_cfg_cal'][g]})".ljust(26)
                + f" {d['lam_rms'][g]:9.4g} {d['q'][g]:8.4g} {d['r'][g]:7.3g}")
        print(line + (f"  -> g_src {merged[g]}" if g in merged else ""))


def cmd_calibrate(a):
    """Recalibrate the per-group conformal scales of an ARD posterior on a labelled set U (the posterior
    mean and covariance are untouched): per-group replace by default (groups with >= effective_n_min(n_min,
    alpha) U configurations -- n_min at the default coverage -- use U only, the rest pool T_val + U),
    --append pools everywhere, --replace uses U only."""
    import dataclasses
    import hashlib

    from ase import Atoms

    from .calc.point import ACECalculator
    from .fit.ard import ARDPosterior, conformal_scores
    from .uq.conformal import effective_n_min, group_scales
    if "gp_json" in np.load(a.posterior).files:           # a gp_model.npz passed as the posterior
        raise UsageError(f"{a.posterior}: {_ARD_ONLY}")
    post = ARDPosterior.load(a.posterior)
    if post.prior_root.M > 0:                               # ard-gp: ACECalculator cannot serve the GP columns
        raise UsageError(f"{a.posterior}: {_ARD_ONLY}")
    if post.group_table is None or post.cal is None:
        raise UsageError(f"{a.posterior}: {_NEED3}")
    configs = load_configs(a.data, energy_key=a.energy_key, force_key=a.force_key, virial_key=a.virial_key)
    if not any(c.forces is not None for c in configs):
        raise ValueError(f"calibrate: no forces under --force-key {a.force_key!r} in {a.data}")
    calc = ACECalculator(a.model, posterior=a.posterior, shape_path=a.shape_path)
    t0 = post.group_table
    lam_g = np.asarray(t0["lam_rms"], float)
    G, n_min = len(t0["q"]), int(t0["n_min"])
    n_keep = effective_n_min(n_min, t0["alpha"])     # a group replaced by U alone must reach a finite q
    want_support = post.support is not None
    s_u, g_u, c_u, X_u, Z_u = [], [], [], [], []
    with highest_precision():
        for ci, c in enumerate(configs):
            if c.forces is None:
                continue
            at = Atoms(numbers=c.numbers, positions=c.positions, cell=c.cell, pbc=c.pbc)
            at.calc = calc
            cov = np.asarray(calc.get_property("forces_cov", at))
            g = np.asarray(calc.get_property("forces_group", at)).astype(int)
            e = np.asarray(c.forces) - at.get_forces()
            lam = lam_g[g]
            V = cov / np.where(lam > 0, lam, np.nan)[:, None, None] ** 2          # exact: cov = lam^2 V
            v = np.trace(V, axis1=1, axis2=2)
            ok = np.isfinite(v) & (v > 0)
            if not ok.any():
                continue
            s = conformal_scores(e[ok], V[ok], post.force_shape, post.eps)
            s_u.append(s); g_u.append(g[ok]); c_u.append(np.full(int(ok.sum()), ci))
            if want_support:
                X, Z = calc.support_descriptors(at)
                X_u.append(X[ok]); Z_u.append(Z[ok])
    if not s_u:
        raise ValueError("calibrate: no atoms with a positive posterior shape and a force label")
    s_u, g_u, c_u = map(np.concatenate, (s_u, g_u, c_u))
    cal = post.cal
    src_new = int(np.max(cal["src"])) + 1
    c_old = np.asarray(cal["cfg"], np.int64)
    c_u = c_u + (int(c_old.max()) + 1 if len(c_old) else 0)
    u_cfg = np.array([len(np.unique(c_u[g_u == g])) for g in range(G)])
    g_old = np.asarray(cal["groups"]).astype(int)
    if a.replace:
        keep_old = np.zeros(len(g_old), bool)
    elif a.append:
        keep_old = np.ones(len(g_old), bool)
    else:
        keep_old = u_cfg[g_old] < n_keep                                  # per-group replace
    S = np.r_[np.asarray(cal["scores"], np.float32)[keep_old], s_u.astype(np.float32)]
    Gg = np.r_[g_old[keep_old], g_u]
    Cc = np.r_[c_old[keep_old], c_u]
    Ss = np.r_[np.asarray(cal["src"]).astype(int)[keep_old], np.full(len(s_u), src_new)]
    tab = group_scales(S.astype(float), Gg, Cc, G, t0["alpha"], n_min, src=Ss, log=print)
    h = hashlib.sha256()
    with open(a.data, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    mode = "replace" if a.replace else ("append" if a.append else "per-group")
    sources = list(t0.get("sources", [])) + [{"path": str(a.data), "sha256": h.hexdigest(),
                                               "n_cfg": int(len(np.unique(c_u))), "n_atoms": int(len(s_u)),
                                               "mode": mode}]
    tab = dataclasses.replace(tab, sources=sources)
    support = None
    if want_support:
        from .uq.support import recalibrate_support
        support = recalibrate_support(post.support, mode, u_cfg, n_keep, np.concatenate(X_u),
                                      np.concatenate(Z_u), s_u, c_u, g_u)
    new = post._replace(group_table=tab.to_dict(),
                        cal={"scores": S.astype(np.float32), "groups": Gg.astype(np.int8),
                             "cfg": Cc.astype(np.int64), "src": Ss.astype(np.int16)},
                        support=support)
    new.save(a.out)
    _print_group_table(tab)
    print(f"wrote recalibrated posterior ({mode}, {len(s_u)} atoms in {len(np.unique(c_u))} configs) to {a.out}")
    return 0


def cmd_basis(a):
    from .basis.export import save_npz
    from .basis.model import build_basis
    auth = build_basis(_basis_spec(a, embedding=a.embedding), seed=a.seed)
    out = pathlib.Path(a.out).expanduser()
    if out.parent and str(out.parent) != ".":
        out.parent.mkdir(parents=True, exist_ok=True)
    save_npz(out, auth)
    m, meta = auth.model, auth.meta
    print(f"basis: {m.a2b_shape[0]} B functions ({meta['n_AA']} AA), "
          f"{meta['n_pair']} pair, {meta['len_basis']} basis entries, "
          f"lmax {meta['lmax']}, rcut {meta['rcut']} -> {a.out}")
    return auth


def _int_list(s):
    return tuple(int(x) for x in str(s).replace(" ", "").strip("[]()").split(","))


_EXPORT_FORMATS = {".yace": "yace", ".json": "lammps"}


def _export_symmetrix(a, out):
    """`aj export --format symmetrix`: the model file through Symmetrix's own converter."""
    if a.structure or a.delta is not None or a.aa_dag != "auto":
        raise UsageError("--structure, --delta and --aa-dag are for the other formats; a Symmetrix model needs none")
    from .export.symmetrix import SymmetrixUnavailable, export_symmetrix
    if out.parent and str(out.parent) != ".":
        out.parent.mkdir(parents=True, exist_ok=True)
    try:
        info = export_symmetrix(a.model, out)
    except SymmetrixUnavailable as e:
        raise UsageError(str(e)) from None
    except (ValueError, KeyError) as e:           # the converter's refusals; a KeyError is an array it needs
        raise UsageError(f"Symmetrix cannot convert {a.model}: {e}") from None
    print(f"symmetrix: elements {' '.join(info['elements'])}, lmax {info['lmax']}, "
          f"{sum(info['monomials'])} products{'' if all(info['coupled']) else ', no coupled form'} -> {out}")
    print(f"LAMMPS: pair_style symmetrix/ace; pair_coeff * * {out} {' '.join(info['elements'])}")
    return info


def cmd_export(a):
    """`aj export`: a model as an ML-PACE .yace (`write_yace`), a lammps-jax bundle (`export_lammps`) or a
    Symmetrix JSON model (`export_symmetrix`, the conversion by the installed Symmetrix)."""
    if a.print_env is not None:
        return _export_print_env(a)
    if not a.model or not a.out:
        raise UsageError("aj export needs --model and --out (or --print-env BUNDLE)")
    from .eval import load
    from .eval.pace_model import PACEModel
    out = pathlib.Path(a.out).expanduser()
    fmt = a.format or _EXPORT_FORMATS.get(out.suffix)
    if fmt is None:
        raise UsageError(f"{a.out}: give --format yace|lammps|symmetrix, or an --out ending in .yace or .json")
    if fmt == "yace" and a.aa_dag != "auto":
        raise UsageError("--aa-dag sets a lammps-jax bundle's product basis; a .yace needs none")
    if fmt == "symmetrix":
        return _export_symmetrix(a, out)
    model, meta, extra = load(a.model)
    aa_dag = None if a.aa_dag == "chain" else a.aa_dag
    if out.parent and str(out.parent) != ".":
        out.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "yace":
        if a.structure:
            raise UsageError("--structure sizes a lammps-jax bundle; a .yace needs none")
        from .eval import write_yace
        if isinstance(model, PACEModel):
            if a.delta is not None:
                raise UsageError("--delta sets the radial tables of an ACE model; a .yace model is written as read")
            write_yace(model, out, spec=extra)
            print(f"yace: {a.model} written back -> {out}")
            return None
        info = write_yace(model, out, **({"delta": a.delta} if a.delta is not None else {}))
        print(f"yace: {info['functions']} functions, {info['terms']} terms, lmax {info['lmax']}, "
              f"nradmax {info['nradmax']}, tabulated radials -> {out}")
        print("note: ML-PACE reads tabulated radials only with its tabulated-radial addition, "
              "not yet in its releases; ace-jax reads the file as is")
        return info
    if a.delta is not None:
        raise UsageError("--delta is for a .yace export")
    if not a.structure:
        raise UsageError("a lammps-jax bundle needs --structure: the extxyz LAMMPS starts from, "
                         "which sizes its atom and neighbour buffers")
    try:
        procs = None if a.procs is None else _int_list(a.procs)
    except ValueError:
        procs = ()
    if procs is not None and (len(procs) != 3 or min(procs) < 1):
        raise UsageError("--procs takes the LAMMPS processor grid: three integers px,py,pz")
    if a.ffi_precision == "mixed" and (a.no_ffi or a.dtype != "float64"):
        raise UsageError("--ffi-precision mixed is the kernel's, for a float64 bundle: not with --no-ffi or "
                         f"--dtype {a.dtype}")
    if (a.ffi or a.ffi_flags) and a.no_ffi:
        raise UsageError("--no-ffi exports the XLA program: give it without --ffi / --ffi-flags")
    if (a.ffi or a.ffi_flags) and ((a.dtype != "float64" and a.platform == "cpu")
                                   or a.layout not in ("auto", "matrix")):
        raise UsageError("--ffi runs ace-jax's C++ or CUDA kernel: it needs the matrix layout, and float64 "
                         "on the CPU")
    try:
        import lammps_jax  # noqa: F401
    except ImportError:
        raise UsageError("a lammps-jax bundle needs lammps-jax installed (pip install lammps-jax)") from None
    from ase import Atoms

    from .export.lammps import export_lammps, neighbour_capacity
    from .fit.xyz import read_extxyz
    c = read_extxyz(a.structure)[0]
    at = Atoms(numbers=c.numbers, positions=c.positions, cell=c.cell, pbc=c.pbc)
    cap = neighbour_capacity(at, float(meta["rcut"]), skin=a.skin, slots=a.slots, procs=procs)
    from ase.data import atomic_numbers
    els = None if a.type_elements is None else [
        int(e) if e.strip().isdigit() else atomic_numbers[e.strip()] for e in a.type_elements.split(",")]
    ffi = False if a.no_ffi else "auto"           # auto: the C++ kernel for a CPU bundle when it can (choose_ffi)
    if a.ffi or a.ffi_flags:                      # required: compile (or reuse) it now, and refuse what it cannot run
        from .eval import ffi as kernel
        try:
            ffi = kernel.library(flags=a.ffi_flags.split() if a.ffi_flags else None, gpu=a.platform != "cpu")
        except kernel.FFIUnavailable as e:
            raise UsageError(str(e)) from None
    b = export_lammps(model, meta, out, max_atoms=cap["max_atoms"], max_edges=cap["max_edges"],
                      k_dense=cap["k_dense"], max_owned=cap["max_owned"], max_neighbors=cap["max_neighbors"],
                      dtype=a.dtype, layout=a.layout, type_elements=els, platform=a.platform,
                      precision_structure=at if a.dtype != "float64" else None, aa_dag=aa_dag, ffi=ffi,
                      ffi_precision=a.ffi_precision)
    per = "" if procs is None else f", per MPI rank of {'x'.join(map(str, procs))}"
    print(f"lammps-jax: layout {b['ace_jax']['layout']}, {a.dtype}, {a.platform or 'cuda'}, sized for {len(at)} "
          f"atoms of {a.structure}{per} (max_atoms {cap['max_atoms']}, neighbour slots {cap['k_dense']}) -> {out}")
    if b["ace_jax"].get("ffi"):
        _print_ffi_env(b["ace_jax"]["ffi"])
    elif b["ace_jax"].get("ffi_reason"):
        print(f"C++ kernel not used ({b['ace_jax']['ffi_reason']}): the bundle runs the XLA program")
    return b


def cmd_native(a):
    """`aj native`: the native acceleration on this machine -- the C++ kernel (`eval.ffi`: compiler, flags, CPU,
    whether its library is built), on a CUDA GPU the CUDA kernel likewise (nvcc, flags, GPU), and the `native`
    extra's matscipy-neighbours -- and with --build, the kernels compiled into the cache now (on a cluster: run
    it on a compute node).  --build exits 1 when a kernel cannot be compiled.  A platform wheel's prebuilt
    C++ kernel is reported as such and needs no build (--flags compiles the source here instead)."""
    import importlib.metadata
    import os
    import platform
    import re
    import subprocess
    import time

    import jaxlib

    from .eval import ffi as kernel
    from .eval.nlist import have_matscipy_neighbours
    from .export.lammps import FFI_MIN_LAMMPS_JAX, lammps_jax_version

    flags = a.flags.split() if a.flags else None
    pre = None if flags or os.environ.get("ACEJAX_FFI_FLAGS") else kernel.prebuilt()
    try:
        lib, cxx, flags = kernel.library_path(flags)
        ver = subprocess.run([cxx, "--version"], capture_output=True, text=True).stdout.splitlines()[:1]
        print(f"C++ compiler:  {cxx} ({ver[0] if ver else 'unknown version'})")
    except kernel.FFIUnavailable as e:
        lib = None
        print(f"C++ compiler:  none ({e})")
    print(f"flags:         {' '.join(kernel.DEFAULT_FLAGS if flags is None else flags)}  "
          "(--flags, or ACEJAX_FFI_FLAGS)")
    print(f"CPU:           {kernel._cpu()} ({platform.machine()}); jaxlib {jaxlib.__version__}")
    built = pre is not None or (lib is not None and lib.exists())
    if pre is not None:               # a platform wheel's kernel: what a plain library() takes, nothing to compile
        print(f"C++ kernel:    prebuilt ({pre[1]}): {pre[0]}  (--flags or ACEJAX_FFI_FLAGS compiles it here instead)")
    elif a.build and lib is not None and not built:
        t0 = time.perf_counter()
        try:
            lib = kernel.library(flags)
        except kernel.FFIUnavailable as e:
            print(f"C++ kernel:    build failed: {e}")
            raise SystemExit(1) from None
        built = True
        print(f"C++ kernel:    built in {time.perf_counter() - t0:.1f} s: {lib}")
    elif built:
        print(f"C++ kernel:    built: {lib}")
    else:
        print("C++ kernel:    " + ("not built yet (compiled on first use; `aj native --build` builds it now): "
                                    f"{lib}" if lib is not None else "unavailable (no C++ compiler)"))
    if a.build and not built:
        raise SystemExit(1)
    import jax
    if jax.default_backend() == "gpu":                # the CUDA kernel, for the GPU JAX sees
        gflags = a.gpu_flags.split() if a.gpu_flags else None
        try:
            glib, nvcc, gflags = kernel.library_path(gflags, gpu=True)
            ver = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout.splitlines()[-1:]
            print(f"nvcc:          {nvcc} ({ver[0] if ver else 'unknown version'})")
        except kernel.FFIUnavailable as e:
            glib = None
            print(f"nvcc:          none ({e})")
        if glib is not None:
            print(f"GPU flags:     {' '.join(gflags)}  (--gpu-flags, or ACEJAX_FFI_GPU_FLAGS)")
        d = jax.devices()[0]
        print(f"GPU:           {d.device_kind} (sm_{kernel.gpu_arch()}; {d.client.platform_version})")
        built = glib is not None and glib.exists()
        if a.build and glib is not None and not built:
            t0 = time.perf_counter()
            try:
                glib = kernel.library(gflags, gpu=True)
            except kernel.FFIUnavailable as e:
                print(f"CUDA kernel:   build failed: {e}")
                raise SystemExit(1) from None
            built = True
            print(f"CUDA kernel:   built in {time.perf_counter() - t0:.1f} s: {glib}")
        elif built:
            print(f"CUDA kernel:   built: {glib}")
        else:
            print("CUDA kernel:   " + ("not built yet (compiled on first use; `aj native --build` builds it now): "
                                      f"{glib}" if glib is not None
                                      else "unavailable (no nvcc: load a CUDA module, or pip install \"ace-jax[cuda13]\")"))
        if a.build and not built:
            raise SystemExit(1)
    if have_matscipy_neighbours():
        print(f"neighbours:    matscipy-neighbours {importlib.metadata.version('matscipy-neighbours')}")
    else:
        print("neighbours:    ASE's list (pip install \"ace-jax[native]\" for matscipy-neighbours)")
    lj = lammps_jax_version()
    vers = re.match(r"(\d+)\.(\d+)\.(\d+)", lj or "")
    ok = bool(vers) and tuple(map(int, vers.groups())) >= FFI_MIN_LAMMPS_JAX
    print(f"lammps-jax:    {lj}" + ("" if ok else " (the LAMMPS CPU kernel needs >= 0.2.1)") if lj
          else "lammps-jax:    not installed (only for LAMMPS export)")


def _print_ffi_env(record):
    """The shell line that runs LAMMPS on a kernel bundle, and how to run it."""
    from .eval import ffi as kernel
    gpu = record["target"] == kernel.TARGET_GPU
    ranks = "a GPU per MPI rank" if gpu else "one MPI rank per core (the kernel is single-threaded)"
    print(f"{'CUDA' if gpu else 'C++'} kernel: {record['library']}\n"
          f"  run LAMMPS with `newton on`, {ranks}, and\n"
          f"  export LAMMPS_JAX_FFI_HANDLERS=\"{record['handlers']}\"")


def _export_print_env(a):
    """`aj export --print-env BUNDLE`: the kernel run environment of an exported bundle, on the machine
    that runs LAMMPS (no model, no export)."""
    import json
    if a.model or a.out:
        raise UsageError("--print-env reads an exported bundle: give it without --model and --out")
    path = pathlib.Path(a.print_env).expanduser()
    try:
        aj = json.loads(path.read_text()).get("ace_jax", {})
    except (OSError, ValueError) as e:
        raise UsageError(f"{path}: not a readable lammps-jax bundle ({e})") from None
    if not aj.get("ffi"):
        raise UsageError(f"{path}: not a kernel bundle (no ace_jax.ffi record); it needs no extra environment")
    return _print_ffi_env(_ffi_here(aj["ffi"]))


def _ffi_here(record):
    """A kernel bundle's record with the library on THIS machine: the recorded one when it exists here
    (a shared filesystem), else the kernel compiled here (`eval.ffi.library`, cached), CUDA for a GPU bundle."""
    if pathlib.Path(record["library"]).exists():
        return record
    from .eval import ffi as kernel
    gpu = record["target"] == kernel.TARGET_GPU
    try:
        lib = kernel.library(gpu=gpu)
    except kernel.FFIUnavailable as e:
        raise UsageError(f"{record['library']} is not on this machine, and the kernel cannot be compiled here: {e}") from None
    print(f"# {record['library']} is not on this machine: compiled the kernel here")
    return {**record, "library": str(lib), "handlers": kernel.handlers(lib, gpu)}


def add_basis_args(p, *, fit):
    """The basis-definition flags, shared by `aj basis` and `aj fit`.  On `aj fit`
    the embedding flag is --basis-embedding (--embedding is the GP species
    table there) and --seed is the fit's own."""
    p.add_argument("--elements", default=None, required=not fit, help="comma-separated Z numbers or symbols"
                   + (" (default: the species in the data)" if fit else ""))
    p.add_argument("--order", type=int, required=not fit, help="correlation order")
    p.add_argument("--max-degree", type=int, required=not fit, help="TotalDegree level bound")
    p.add_argument("--wL", type=float, default=1.5)
    p.add_argument("--rcut", type=float, default=None,
                   help="cutoff (default 5.5; with an embedding, 2.5 x mean bond length)")
    p.add_argument("--rin", type=float, default=0.0)
    p.add_argument("--radial-mode", default="onehot", choices=["onehot", "glorot_normal", "zero"],
                   help="initial tensor radials: onehot (R_n = P_n, the frozen-fit default) or seeded "
                        "glorot_normal mixtures (a random start, e.g. for learned radials)")
    p.add_argument("--pair-mode", default="onehot")
    p.add_argument("--radial-basis", choices=["poly", "sbessel"], default="poly",
                   help="tensor-radial basis: poly (ACEpotentials, polynomials of a transformed distance) or "
                        "sbessel (PACE's simplified spherical Bessel functions of r, as pacemaker's radials)")
    p.add_argument("--no-gamma", action="store_true", help="skip the smoothness prior")
    p.add_argument("--no-coupling-cache", action="store_true",
                   help="always compute the coupling instead of using the per-shape cache")
    p.add_argument("--coupling-cache-dir", default=None,
                   help="coupling cache directory (default: $ACEJAX_COUPLING_CACHE or ~/.cache/ace-jax/coupling)")
    p.add_argument("--basis-embedding" if fit else "--embedding", default=None,
                   help="frozen element embedding of the basis: a JSON table {Z, emb} or 'identity' "
                        "(builds ace_embedding_model: ace1-compatible, factorised radial)")
    p.add_argument("--nmax-by-order", type=_int_list, default=None,
                   help="comma-separated cap on the radial degree n of each many-body term, per correlation order "
                        "from 1 (pacemaker's nradmax_by_orders; the last entry repeats)")
    p.add_argument("--lmax-by-order", type=_int_list, default=None,
                   help="comma-separated cap on l per correlation order (pacemaker's lmax_by_orders); with "
                        "--wL 1 the TotalDegree level is pacemaker's power order")
    p.add_argument("--d-max", type=int, default=None, help="cap on per-order channel widths (default lossless)")
    p.add_argument("--maxl", type=int, default=None)
    p.add_argument("--reduction", choices=["pca", "truncate"], default="pca")
    if not fit:
        p.add_argument("--seed", type=int, default=0)


def _basis_spec(a, *, embedding):
    from .basis.model import BasisSpec
    kw = {f: getattr(a, f) for f in BasisSpec.FIELDS if f not in ("embedding", "elements")}
    els = None if a.elements is None else tuple(
        str(e).strip() for e in (a.elements if isinstance(a.elements, (list, tuple)) else a.elements.split(",")))
    return BasisSpec(elements=els, embedding=embedding, **kw)


def _parser():
    top = argparse.ArgumentParser(prog="ace-jax",
                                  description="Fit and evaluate ACE models in JAX (short alias: aj)")
    from . import __version__
    top.add_argument("--version", action="version", version=f"ace-jax {__version__}")
    sub = top.add_subparsers(dest="cmd", required=True)
    fit_p = sub.add_parser("fit", help="fit a linear ACE model (default), or with --m-per-species > 0 the experimental hybrid ACE + residual GP")
    _add_fit_args(fit_p)
    add_basis_args(fit_p.add_argument_group("basis (built in memory; instead of --model)"), fit=True)
    ev = sub.add_parser("eval", help="evaluate a model on a dataset: RMSE table vs the labels, predictions to extxyz")
    ev.add_argument("--model", required=True); ev.add_argument("--data", required=True)
    ev.add_argument("--energy-key", default="energy"); ev.add_argument("--force-key", default="forces")
    ev.add_argument("--virial-key", default="virial")
    ev.add_argument("--stress-key", default=None,
                    help="stress label (eV/A^3, 3x3 or Voigt-6) used as the virial, virial = -stress * volume, when a config has no virial label")
    ev.add_argument("--out", default=None,
                    help="extxyz to write: the input structures, every label kept, plus the predictions "
                         "(<prefix>energy, <prefix>forces, <prefix>stress, and *_std for UQ models)")
    ev.add_argument("--prefix", default="ace_", help="name prefix of the predicted keys (default ace_)")
    ev.add_argument("--posterior", default=None, help="posterior.npz from `fit --uq ard` (with its model.npz) or `fit --uq ard-gp` (with its gp_model.npz): adds <prefix>forces_std")
    ev.add_argument("--per-atom", default=None,
                    help="with --posterior: extxyz of the served per-atom arrays (forces_pred, forces_std, "
                         "forces_q, forces_group; forces_cov, forces_q_mahal for an aniso posterior)")
    ev.add_argument("--support", action="store_true",
                    help="with --posterior --per-atom: add support_ok and support_q (covariate-shift support)")
    ev.add_argument("--shape-path", choices=["rows", "committee"], default="rows",
                    help="ard: evaluate the uncertainty shape from the whole cell's force design rows (rows) or as "
                         "the forces of an r-output linear ACE (committee: same values, memory O(N r) not O(N L))")
    ev.add_argument("--no-deriv-dtc", action="store_true",
                    help="gp_model.npz only: SoR-only forces_std, without the derivative-DTC term "
                         "(whose whole-cell (n, K, d, 3) arrays may not fit for a big cell)")
    hm = ev.add_argument_group("operator (Hamiltonian) models: --data is a directory of reference blocks, or an extxyz file")
    hm.add_argument("--kpts", type=int, nargs=3, default=[3, 3, 3], help="Gamma-centred k-point grid (default 3 3 3)")
    hm.add_argument("--nelectrons", default=None,
                    help="electrons the bands hold: a number per cell, or Z:n,Z:n per atom of each element (default: what the model "
                         "file records from its fit, else the atomic numbers)")
    hm.add_argument("--width", type=float, default=0.1, help="smearing width in the model's energy unit (default 0.1)")
    hm.add_argument("--smearing", choices=["fermi-dirac", "gaussian"], default="fermi-dirac")
    hm.add_argument("--window", type=float, nargs=2, default=[-12.0, 5.0],
                    help="eigenvalues scored: from LO to HI of the reference Fermi level (default -12 5)")
    hm.add_argument("--overlap-threshold", type=float, default=0.0, metavar="X",
                    help="drop the combinations of orbitals whose overlap eigenvalue at a k-point is below X before diagonalising "
                         "(default 0: none); 1e-3 for a diffuse basis whose predicted bands are far off although the blocks are close")
    hm.add_argument("--metrics-out", default=None, help="JSON file for the electronic-structure metrics of every reference structure")
    hm.add_argument("--blocks-out", default=None, help="directory for the predicted H and S blocks of each structure (DeepH layout)")
    hm.add_argument("--threads", type=int, default=1, help="threads of the off-site evaluation on a CPU (default 1)")
    cal = sub.add_parser("calibrate", help="recalibrate the per-group conformal scales of an ARD posterior "
                                           "on a labelled set (per-group replace by default)")
    cal.add_argument("--model", required=True); cal.add_argument("--posterior", required=True)
    cal.add_argument("--data", required=True, help="labelled extxyz U (needs forces under --force-key)")
    cal.add_argument("--energy-key", default="energy"); cal.add_argument("--force-key", default="forces")
    cal.add_argument("--virial-key", default="virial")
    cal.add_argument("--shape-path", choices=["rows", "committee"], default="rows",
                    help="ard: evaluate the uncertainty shape from the whole cell's force design rows (rows) or as "
                         "the forces of an r-output linear ACE (committee: same values, memory O(N r) not O(N L))")
    mode = cal.add_mutually_exclusive_group()
    mode.add_argument("--append", action="store_true", help="pool U with the stored T_val scores in every group")
    mode.add_argument("--replace", action="store_true", help="use U only in every group")
    cal.add_argument("--out", required=True)
    exp = sub.add_parser("export", help="write a model for LAMMPS: an ML-PACE .yace (pair_style pace), a "
                                        "lammps-jax bundle (.json, pair_style jax) or a Symmetrix model "
                                        "(--format symmetrix, pair_style symmetrix/ace)")
    exp.add_argument("--model", default=None, help="a model .npz (linear ACE) or .yace (required)")
    exp.add_argument("--out", default=None, help="the file to write: .yace or .json (else give --format; required)")
    exp.add_argument("--format", choices=["yace", "lammps", "symmetrix"], default=None,
                     help="yace: ML-PACE C-tilde (exact, tabulated radials); lammps: a lammps-jax bundle; "
                          "symmetrix: a Symmetrix JSON model, converted by the installed Symmetrix "
                          "(default: from the --out extension, .json being a lammps-jax bundle)")
    exp.add_argument("--delta", type=float, default=None,
                     help="yace: radial table spacing and ML-PACE deltaSplineBins in Å (default 0.001; "
                          "the cutoff must be a whole number of it)")
    exp.add_argument("--structure", default=None,
                     help="lammps: the extxyz LAMMPS starts from (first configuration); it sizes the buffers")
    exp.add_argument("--skin", type=float, default=1.0, help="lammps: the LAMMPS neighbour skin (Å)")
    exp.add_argument("--slots", choices=["skin", "cutoff"], default="skin",
                     help="lammps: neighbour slots for rcut + skin (safe) or rcut (tighter; stable MD only)")
    exp.add_argument("--layout", default="auto", choices=["auto", "sparse", "dense", "matrix"],
                     help="lammps: bundle layout")
    exp.add_argument("--dtype", default="float64", choices=["float64", "float32"], help="lammps: precision")
    exp.add_argument("--platform", default=None, choices=["cuda", "cpu"],
                     help="lammps: the lammps-jax backend the bundle runs on (default cuda)")
    exp.add_argument("--procs", default=None,
                     help="lammps: the LAMMPS processor grid px,py,pz; sizes one MPI rank's buffers "
                          "(run LAMMPS with `processors px py pz`)")
    exp.add_argument("--aa-dag", default="auto", choices=["auto", "chain", "greedy", "prefix"],
                     help="lammps: the product basis form: auto (greedy for large bases, else chain), chain, or the "
                          "DAG plans greedy / prefix (on a CUDA GPU, --ffi is faster than any of them)")
    exp.add_argument("--print-env", default=None, metavar="BUNDLE",
                     help="instead of an export: print the environment that runs LAMMPS on an exported kernel "
                          "bundle, resolved on this machine (run it where LAMMPS runs; a kernel library missing "
                          "here is compiled here)")
    exp.add_argument("--ffi", action="store_true",
                     help="lammps: require ace-jax's kernel for linear ACE (one FFI call per step; on --platform "
                          "cpu the default takes it when it can and says why not), compiled on first use with the "
                          "C++ compiler ($CXX, c++, g++ or clang++), or nvcc for a GPU bundle, and cached")
    exp.add_argument("--no-ffi", action="store_true",
                     help="lammps, --platform cpu: the XLA program, not the C++ kernel")
    exp.add_argument("--ffi-flags", default=None,
                     help="lammps: the kernel's compiler flags (implies --ffi; default \"-O3 -march=native\", "
                          "or \"-O3 -arch=sm_XY\" for a GPU): on a login node for compute nodes of another CPU "
                          "type, e.g. --ffi-flags=\"-O3 -march=x86-64-v3\" (with =), or -arch=sm_80 for an A100")
    exp.add_argument("--ffi-precision", choices=("float64", "mixed"), default="float64",
                     help="lammps: 'mixed' runs the kernel's product basis in float32 and the rest in float64 "
                          "(faster for large models; energies carry ~0.1 meV of noise in 200 atoms, so minimise "
                          "with a force-based min_style, not a line search); needs the kernel and float64")
    exp.add_argument("--type-elements", default=None,
                     help="lammps: comma-separated element of each LAMMPS atom type, in type order "
                          "(default: the model's element order)")
    nat = sub.add_parser("native", help="the native acceleration here: the C++ kernel's compiler, flags and "
                                        "cache, on a CUDA GPU the CUDA kernel's, and matscipy-neighbours; "
                                        "--build compiles the kernels now")
    nat.add_argument("--build", action="store_true",
                     help="compile the C++ kernel, and on a CUDA GPU the CUDA kernel, into the cache now (else "
                          "each is compiled on first use); on a cluster, run it on a compute node.  Exits 1 when "
                          "one cannot be compiled")
    nat.add_argument("--flags", default=None,
                     help="the kernel's compiler flags (default \"-O3 -march=native\", or ACEJAX_FFI_FLAGS), "
                          "e.g. --flags=\"-O3 -march=x86-64-v3\" (with =)")
    nat.add_argument("--gpu-flags", default=None,
                     help="the CUDA kernel's nvcc flags (default \"-O3 -arch=sm_XY\" for this GPU, or "
                          "ACEJAX_FFI_GPU_FLAGS)")
    from .ham import cli as ham_cli
    ham_cli.add_parser(sub)
    ham_cli.density_add_parser(sub)
    _reweight_parser(sub)
    con = sub.add_parser("basis", help="author a new ACE basis: a frozen model (seeded radial init) saved as .npz")
    add_basis_args(con, fit=False)
    con.add_argument("--out", required=True)
    con.add_argument("--config", default=None,
                     help="a fit.yaml: its `basis:` block (and `seed`); command-line flags override it")
    return top


def _reweight_parser(sub):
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
    e.add_argument("--uq", choices=["ard"], default=None,
                   help="ard: also the ARD stage of aj fit --uq ard (posterior.npz) on the iterate's rows at the run's "
                        "hyperparameters (ard prior fixed): its shape factor is the CR3 jackknife of the reweighted fit")
    g = e.add_argument_group("ARD options (with --uq ard; default: the run's, clusters whole configurations)")
    for flag, kw in REWEIGHT_ARD_FLAGS:
        g.add_argument(flag, default=None, **kw)


# (flag, argparse kwargs) of the aj fit ARD options reweight export takes; dest = the FitConfig field
REWEIGHT_ARD_FLAGS = [
    ("--ard-cluster-by", dict(metavar="KEY|runs", help="jackknife clusters: configurations sharing info[KEY], or "
                                                      "detected MD runs")),
    ("--ard-cluster-size", dict(type=float, help="cluster block side in units of r_cut (default inf: whole "
                                                 "configurations)")),
    ("--ard-val-frac", dict(type=float)), ("--ard-coverage", dict(type=float)),
    ("--ard-groups", dict(choices=["distortion", "none"])), ("--ard-press", dict(choices=["exact", "block"])),
    ("--ard-transfer", dict(choices=["exponent", "sqrt", "none"])), ("--ard-n-min", dict(type=int)),
    ("--ard-mode", dict(choices=["joint", "sequential"], help="default sequential (the same posterior at a fixed prior)")),
    ("--force-shape", dict(dest="ard_force_shape", choices=["iso", "aniso"])),
]


def _reweight_ard(a):
    return {(kw.get("dest") or f[2:].replace("-", "_")): getattr(a, kw.get("dest") or f[2:].replace("-", "_"))
            for f, kw in REWEIGHT_ARD_FLAGS}


def cmd_reweight(a):
    from .fit.reweight import export, reweight
    if a.cmd == "reweight-export":
        import time
        t0 = time.time()
        export(a.dir, a.spec, a.out, run_config, uq=a.uq, ard=_reweight_ard(a),
               log=lambda *s: print(f"[{time.time() - t0:7.0f} s]", *s, flush=True))
        return
    import time
    t0 = time.time()

    def log(*s):
        print(f"[{time.time() - t0:7.0f} s]", *s, flush=True)
    reweight(a.run, a.derived, a.plan, a.out, run_config, only=a.only.split(","), cluster_by=a.cluster_by, n_guard=a.n_guard,
             block=a.run_block, factors_dir=a.factors_dir, max_gib=a.max_gib, log=log)


def run_config(run):
    """(args, FitConfig) of a finished `aj fit` run directory: its fit.yaml (the resolved run), or a cmd.txt
    (a command line a driver script recorded).  The output directory is only parsed, never written."""
    import contextlib
    import io
    import shlex
    run = pathlib.Path(run)
    if (run / "fit.yaml").exists():
        argv = ["fit", "--config", str(run / "fit.yaml"), "--out", str(run)]
    elif (run / "cmd.txt").exists():
        argv = shlex.split((run / "cmd.txt").read_text().strip())[1:]
        if "--out" in argv:
            argv[argv.index("--out") + 1] = str(run)
    else:
        raise FileNotFoundError(f"{run}: no fit.yaml (or cmd.txt): not an aj fit run directory")
    with contextlib.redirect_stdout(io.StringIO()):     # _parse prints a line per flag over the file
        args = _parse(argv)
    return args, _fit_config(args)


def _config_path(argv):
    for i, t in enumerate(argv):
        if t == "--config" and i + 1 < len(argv):
            return argv[i + 1]
        if t.startswith("--config="):
            return t.split("=", 1)[1]
    return None


def _apply_config(sub, cmd, path):
    """Load a fit.yaml into `sub`'s defaults (so explicit flags still win) and
    un-require what the file supplies.  Returns the defaults applied."""
    from . import runfile
    from .basis.model import BasisSpec
    try:
        cfg = runfile.read(path)
        if cmd == "basis":             # aj basis: the basis block (+ seed); the fit keys are not its business
            flat = {**cfg.get("basis", {}), **({"seed": cfg["seed"]} if "seed" in cfg else {})}
            defaults = runfile.defaults_for(sub, flat, basis_fields=(), basis_dest_map={})
        else:
            defaults = runfile.defaults_for(sub, cfg, basis_fields=BasisSpec.FIELDS,
                                            basis_dest_map={"embedding": "basis_embedding"})
    except (OSError, ValueError, TypeError) as e:
        sub.error(str(e))
    for act in sub._actions:
        if act.dest in defaults:
            act.required = False
    sub.set_defaults(**defaults)
    return defaults


GP_ONLY = ("kernel", "no_bump", "density", "pca_d", "embedding")   # `aj fit` dests read only by the GP arm


def _parse(argv=None):
    """Parse the command line, layering a --config fit.yaml under it."""
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    top = _parser()
    subs = top._subparsers._group_actions[0].choices
    cmd = next((t for t in argv if not t.startswith("-")), None)
    if cmd == "reweight" and argv[argv.index(cmd) + 1:argv.index(cmd) + 2] == ["export"]:
        i = argv.index(cmd)                     # `aj reweight export ...` is the reweight-export parser
        argv[i:i + 2] = ["reweight-export"]
        cmd = "reweight-export"
    path = _config_path(argv) if cmd in ("fit", "basis") else None
    defaults = _apply_config(subs[cmd], cmd, path) if path else {}
    a = top.parse_args(argv)
    a._argv = argv                              # as typed: recorded in out/fit.yaml provenance
    if defaults:
        from . import runfile
        given = runfile.explicit_dests(subs[cmd], argv[argv.index(cmd) + 1:])
        for k in sorted(set(defaults) & given):
            print(f"override: {k} {defaults[k]} -> {getattr(a, k)} (command line)")
        # alternatives: choosing one side on the command line drops the file's other side
        # (argparse's mutual exclusion never sees a default, and _check_fit_args would refuse both)
        for mine, other in (({"train"}, {"data"}), ({"data"}, {"train"}),
                            ({"model"}, {"order", "max_degree"}), ({"order", "max_degree"}, {"model"})):
            if a.cmd == "fit" and mine & given:
                for k in sorted((other & set(defaults)) - given):
                    print(f"override: {k} {defaults[k]} -> None (command line gives "
                          f"{'/'.join('--' + m.replace('_', '-') for m in sorted(mine & given))})")
                    setattr(a, k, None)
    if a.cmd == "fit" and not a.learn_radial:   # typed options only: a fit.yaml records every default
        from . import runfile
        typed = runfile.explicit_dests(subs["fit"], argv[argv.index(cmd) + 1:])
        from .basis.model import BasisSpec       # basis flags (--radial-mode, --radial-basis) are not the learner's
        stray = sorted(d for d in typed if d.startswith("radial_") and d not in BasisSpec.FIELDS)
        if stray:
            subs["fit"].error(f"--{stray[0].replace('_', '-')} needs --learn-radial")
    if a.cmd == "fit" and a.m_per_species == 0:  # GP-only options would be silently ignored on the linear arm
        from . import runfile
        typed = runfile.explicit_dests(subs["fit"], argv[argv.index(cmd) + 1:])
        gp_only = sorted(typed & set(GP_ONLY))
        if gp_only:
            subs["fit"].error(f"--{gp_only[0].replace('_', '-')} needs --m-per-species > 0 (the GP arm)")
    if a.cmd == "fit":
        _check_fit_args(subs["fit"], a)
    return a


def main(argv=None):
    """Console entry point; returns 0 because the script wrapper passes the
    result to sys.exit (a returned dict would print and exit 1)."""
    import sys

    from .basis.coupling import BasisUnavailable
    from .ham import cli as ham_cli
    a = _parse(argv)
    try:
        {"eval": cmd_eval, "basis": cmd_basis, "calibrate": cmd_calibrate, "export": cmd_export,
         "native": cmd_native, "ham": ham_cli.run, "density": ham_cli.density_run,
         "reweight": cmd_reweight, "reweight-export": cmd_reweight}.get(a.cmd, run)(a)
    except (BasisUnavailable, UsageError, ham_cli.UsageError) as e:       # a user-facing condition, not a crash
        print(f"aj {a.cmd}: error: {e}", file=sys.stderr)
        raise SystemExit(2) from None
    return 0


if __name__ == "__main__":
    main()
