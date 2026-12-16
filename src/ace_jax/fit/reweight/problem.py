"""The reweighting problem of a finished linear `aj fit` run: its fixed rows, factorised once per validation
fold (`fit.jackknife.leave_cluster_out_rows`), and the variable rows whose group weights the IRLS changes.

Rows
  fixed     the run's prior and every E, F and V row at its fitted weight (and the run's own derived rows,
            if it had any), except the rows of the reweighted quantity groups.
  variable  derived-row groups (`--derived`: one group per "group" name; off in the benchmark) and quantity
            groups, the V rows of the configurations of one config_type (`V_<type>`, or a plan's "groups"
            entry {"quantity": "V", "config_type": ...}; at weight 1 in the benchmark, as fitted).

Validation folds (clusters)
  target    the configurations of every config_type that owns variable rows, grouped into runs
            (`uq.clusters.detect_runs`, or an info key): a fold drops all of a run's rows, fixed and variable.
  guard     n_guard configurations drawn (seeded) from the rest: not of a target type, not an isolated atom,
            not in any derived row's terms.  Each is a fold of its own; its held-out E and F residuals give
            the guard ratio G.
  rest      every other configuration: never left out (in the base factor).

The fit is in the coordinates u = Lambda^(1/2) theta of the run's diagonal prior Lambda, so the prior rows
are the identity; theta comes back in the original ones."""
import contextlib
import dataclasses
import io
import json
import pathlib
import shlex
from collections.abc import Callable
from typing import NamedTuple

import jax
import numpy as np

MPA = 160217.66               # eV/A^3 -> MPa
N_GUARD, GUARD_SEED = 200, 20261123


class Group(NamedTuple):
    name: str
    kind: str                 # "E": derived rows (energy combinations); "V": virial rows of configurations
    dtype: str | None         # the config_type the group belongs to (holdout), None when mixed


@dataclasses.dataclass
class Problem:
    lco: object                    # fit.linear.refit.LeaveClusterOut of the fixed rows
    PV: np.ndarray                 # (nv, L) variable rows, unweighted
    yV: np.ndarray
    wV: np.ndarray                 # base weights (already / sigma)
    groupV: np.ndarray             # index into groups
    clusterV: np.ndarray           # fold of each variable row (-1: none)
    xV: np.ndarray                 # thermal regressor of derived rows (mean squared force label of the row's
                                   # configuration), nan for V rows
    scaleV: np.ndarray             # metric unit factor: 1 for derived rows (eV), MPa / volume for V rows
    groups: list                   # [Group]
    clusters: list                 # [{"cfgs": [...], "kind": "target"|"guard", "dtype": str|None}]
    guard: dict                    # fold -> (XE (1, L), yE (1,), nat, XF (n, L), yF (n,))
    report: Callable | None = None  # theta -> dict (test-split errors; reporting only)
    extra: dict = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        self.gid = {g.name: i for i, g in enumerate(self.groups)}


class Run(NamedTuple):
    run: pathlib.Path
    args: object
    cfg: object
    data: object
    prob: object
    theta: object
    sig: np.ndarray                # (3,) noise scales of E, F, V
    lam: np.ndarray                # (L,) prior precisions


def load_run(run, log=print, build=True):
    """The finished `aj fit` run directory `run` (fit.yaml or cmd.txt, theta_map.json): its parsed options, FitConfig,
    FitData and (build) Problem, hyperparameters, noise scales and prior precisions.  Linear arm only."""
    from ... import cli
    from ..hypers import Hypers
    from ..objective import linear_prior_diag, log_sigmas
    from ..pipeline import load_fit_data
    from ..pipeline.problem import build_problem
    run = pathlib.Path(run)
    if not jax.config.jax_enable_x64:
        raise RuntimeError("reweighting needs float64: jax.config.update('jax_enable_x64', True)")
    if (run / "fit.yaml").exists():                      # the resolved run file aj fit writes
        argv = ["fit", "--config", str(run / "fit.yaml"), "--out", str(run)]
    elif (run / "cmd.txt").exists():                     # a command line recorded by a driver script
        argv = shlex.split((run / "cmd.txt").read_text().strip())[1:]
        if "--out" in argv:
            argv[argv.index("--out") + 1] = str(run)      # never written: only parsed
    else:
        raise FileNotFoundError(f"{run}: no fit.yaml (or cmd.txt): not an aj fit run directory")
    with contextlib.redirect_stdout(io.StringIO()):     # _parse prints a line per flag over the file
        args = cli._parse(argv)
    cfg = cli._fit_config(args)
    if cfg.arm == "gp":
        raise ValueError(f"{run}: reweighting needs a linear-arm fit (--m-per-species 0)")
    data = load_fit_data(cfg, train=args.train, test=args.test, log=log)
    theta = Hypers(**json.loads((run / "theta_map.json").read_text()))
    if not build:
        return Run(run, args, cfg, data, None, theta, None, None)
    prob = build_problem(cfg, data, log=log).prob
    sig = np.exp(np.asarray([float(s) for s in log_sigmas(theta)]))
    lam = np.asarray(linear_prior_diag(theta, prob), np.float64)
    return Run(run, args, cfg, data, prob, theta, sig, lam)


def quantity_groups(names, defined=None):
    """Quantity groups among plan group names: {name: Group} for "V_<config_type>" names and the plan's
    "groups" entries ({"quantity": "V", "config_type": t}).  Only V rows can be reweighted this way."""
    out = {}
    for nm, d in (defined or {}).items():
        if d.get("quantity") != "V" or not d.get("config_type"):
            raise ValueError(f"plan group {nm!r}: a quantity group needs quantity 'V' and a config_type, got {d}")
        out[nm] = Group(nm, "V", str(d["config_type"]))
    for nm in names:
        if nm not in out and nm.startswith("V_"):
            out[nm] = Group(nm, "V", nm[2:])
    return out


def _run_labels(configs, by, types, train, block):
    from ..derived import training_ids
    from ...uq.clusters import detect_runs
    if by == "runs":
        return detect_runs(configs, block=block, types=types)
    ids = training_ids(train, by)
    return [x if c.config_type in types else None for x, c in zip(ids, configs)]


def build_problem(R, derived, group_names, plan_groups=None, cluster_by="runs", n_guard=N_GUARD, block=10,
                  complement_below=2000, check=2, directory=None, max_gib=None, log=print):
    """Problem of run R (`load_run`) with the derived rows `derived` (fit.derived.DerivedRows over its training
    configurations) and the quantity groups named in group_names (the plan's sets) or plan_groups."""
    from ..derived import config_slots
    from ..jackknife import fit_batches, leave_cluster_out_rows
    from ..linear.prior_root import PriorRoot
    from ..linear.refit import Factor
    from ..pipeline.data import _isolated
    from ..rows import chunked_rows_fn
    data, prob, sig = R.data, R.prob, R.sig
    configs, ds = data.train, data.ds_train
    n = len(configs)
    L = len(R.lam)
    types = np.array([c.config_type for c in configs], dtype=object)
    vol = np.array([abs(np.linalg.det(np.asarray(c.cell, float))) if np.any(c.pbc) else np.nan for c in configs])
    xF = np.array([float(np.mean(np.asarray(c.forces) ** 2)) if c.forces is not None else np.nan for c in configs])

    # ---- groups
    C = derived.C.tocsr()
    groups = []
    for g in derived.groups:
        t = set(types[derived.cluster_cfg[derived.group == g]])
        groups.append(Group(g, "E", t.pop() if len(t) == 1 else None))
    qg = quantity_groups([g for g in group_names if g not in derived.groups], plan_groups)
    groups += list(qg.values())
    unknown = sorted(set(group_names) - {g.name for g in groups})
    if unknown:
        raise ValueError(f"plan groups {unknown} are neither derived-row groups ({derived.groups}) nor V_<config_type>")
    vcfg = {g.name: np.flatnonzero((types == g.dtype) & np.array([c.virial is not None for c in configs]))
            for g in qg.values()}
    for nm, ix in vcfg.items():
        if len(ix) == 0:
            raise ValueError(f"group {nm}: no training configuration of type {qg[nm].dtype!r} has a virial")
    is_var_v = np.zeros(n, bool)
    for ix in vcfg.values():
        is_var_v[ix] = True

    # ---- folds
    target_types = sorted({t for t in types[derived.cluster_cfg]} | {g.dtype for g in qg.values()})
    labels = _run_labels(configs, cluster_by, target_types, R.args.train, block)
    cid = np.full(n, -1, np.int64)
    runs = {}
    for i, lab in enumerate(labels):
        if lab is not None and types[i] in target_types:
            cid[i] = runs.setdefault(lab, len(runs))
    bad = np.flatnonzero((cid < 0) & np.isin(types, target_types))
    if len(bad):
        raise ValueError(f"configuration {bad[0]} (type {types[bad[0]]}) has no {cluster_by} label")
    clusters = [{"cfgs": [], "kind": "target", "dtype": None} for _ in runs]
    for i in np.flatnonzero(cid >= 0):
        clusters[cid[i]]["cfgs"].append(int(i))
    for c in clusters:
        c["dtype"] = str(types[c["cfgs"][0]])
    rcut = float(data.meta["rcut"])
    iso = np.array([_isolated(c, rcut) for c in configs])
    has_e = np.array([c.energy is not None for c in configs])
    pool = np.setdiff1d(np.flatnonzero(~np.isin(types, target_types) & ~iso & has_e), np.unique(C.indices))
    if n_guard > len(pool):
        raise ValueError(f"n_guard {n_guard} > {len(pool)} candidate guard configurations")
    guard = np.sort(np.random.default_rng(GUARD_SEED).choice(pool, n_guard, replace=False)) if n_guard else np.zeros(0, int)
    for g in guard:
        cid[g] = len(clusters)
        clusters.append({"cfgs": [int(g)], "kind": "guard", "dtype": None})
    REST = len(clusters)
    cid[cid < 0] = REST

    # ---- per-batch fold ids of the fixed rows (the reweighted V rows are left out: -1)
    b_of, s_of = config_slots(ds)
    per_batch = []
    for i in range(ds.n_batches):
        cm = np.asarray(ds.cfg_mask[i])
        ncfg = np.asarray(ds.node_cfg[i])
        E, F, V = np.full(len(cm), -1, np.int64), np.full(len(ncfg), -1, np.int64), np.full(len(cm), -1, np.int64)
        per_batch.append({"E": E, "F": F, "V": V})
    for j in range(n):
        b, s = b_of[j], s_of[j]
        d = per_batch[b]
        d["E"][s] = cid[j]
        d["V"][s] = -1 if is_var_v[j] else cid[j]
        nodes = np.flatnonzero((np.asarray(ds.node_cfg[b]) == s) & np.asarray(ds.node_mask[b]))
        d["F"][nodes] = cid[j]

    # ---- variable-row counts per fold (routing only)
    n_var = {}
    for j in derived.cluster_cfg:
        n_var[int(cid[j])] = n_var.get(int(cid[j]), 0) + 1
    for j in np.flatnonzero(is_var_v):
        n_var[int(cid[j])] = n_var.get(int(cid[j]), 0) + 6

    # ---- one pass over the training batches: fixed rows into factors; E rows of the derived rows' terms,
    # the reweighted V rows, the guard configurations' E/F rows and, with no test file, the test factors
    touched = np.unique(C.indices)
    t_at = {int(j): k for k, j in enumerate(touched)}
    ET = np.zeros((len(touched), L))
    yT = np.zeros(len(touched))
    vrows = {}                                  # config -> (6, L) rows, (6,) labels, weight
    grows = {}
    gset = set(guard.tolist())
    same_test = data.ds_test is ds
    tE, tF = Factor.empty(L + 1), Factor.empty(L + 1)
    tn = [0, 0]

    def test_add(r, bt):
        nonlocal tE, tF
        ok = np.asarray(bt.cfg_mask) & (np.asarray(bt.w_E) > 0)
        na = np.bincount(np.asarray(bt.node_cfg)[np.asarray(bt.node_mask)], minlength=len(ok))
        if ok.any():
            X = np.asarray(r.E)[ok] / na[ok][:, None]
            tE = tE.add(np.hstack([X, (np.asarray(bt.y_E)[ok] / na[ok])[:, None]]), np.zeros(int(ok.sum())))
            tn[0] += int(ok.sum())
        nm = np.asarray(bt.node_mask) & (np.asarray(bt.w_F) > 0)
        if nm.any():
            X = np.asarray(r.F)[nm].reshape(-1, L)
            tF = tF.add(np.hstack([X, np.asarray(bt.y_F)[nm].reshape(-1, 1)]), np.zeros(len(X)))
            tn[1] += len(X)

    def tap(i, bt, r):
        here = np.flatnonzero(b_of == i)
        rE = None
        for j in here:
            s = s_of[j]
            if j in t_at or j in gset or is_var_v[j]:
                rE = np.asarray(r.E) if rE is None else rE
            if j in t_at:
                ET[t_at[j]], yT[t_at[j]] = rE[s], float(bt.y_E[s])
            if is_var_v[j]:
                vrows[int(j)] = (np.asarray(r.V[s]), np.asarray(bt.y_V[s]), float(bt.w_V[s]))
            if j in gset:
                nodes = np.flatnonzero((np.asarray(bt.node_cfg) == s) & np.asarray(bt.node_mask))
                grows[int(j)] = (rE[s][None], np.asarray([float(bt.y_E[s])]), len(nodes),
                                 np.asarray(r.F)[nodes].reshape(-1, L), np.asarray(bt.y_F)[nodes].reshape(-1))
        if same_test:
            test_add(r, bt)

    root = PriorRoot.diag(1.0 / np.sqrt(R.lam))
    lco = leave_cluster_out_rows(np.ones(L), root, fit_batches(prob, ds, per_batch, sig, derived=prob.derived, tap=tap),
                                 n_var, complement_below, rest=REST, check=check, directory=directory,
                                 max_gib=max_gib, log=log)
    if not same_test:
        fn = chunked_rows_fn(prob.model, prob.cfg)
        for i in range(data.ds_test.n_batches):
            bt = jax.tree.map(lambda a, i=i: a[i], data.ds_test)
            test_add(fn(bt), bt)

    # ---- variable rows: derived rows, then the V rows of the quantity groups (6 per configuration)
    Ct = C[:, touched]
    PD, yD = np.asarray(Ct @ ET), np.asarray(Ct @ yT)
    gid = {g.name: k for k, g in enumerate(groups)}
    PV, yV, wV = [PD], [yD], [np.asarray(derived.weight, float) / sig[0]]
    groupV = [np.array([gid[g] for g in derived.group], int)]
    clusterV = [cid[derived.cluster_cfg]]
    xV, scaleV = [xF[derived.cluster_cfg]], [np.ones(len(yD))]
    for nm, ix in vcfg.items():
        for j in ix:
            P6, y6, w = vrows[int(j)]
            PV.append(P6); yV.append(y6); wV.append(np.full(6, w / sig[2]))
            groupV.append(np.full(6, gid[nm])); clusterV.append(np.full(6, cid[j]))
            xV.append(np.full(6, np.nan)); scaleV.append(np.full(6, MPA / vol[j]))
    clusterV = np.concatenate(clusterV)
    clusterV[clusterV == REST] = -1
    guard_rows = {int(cid[g]): grows[int(g)] for g in guard}

    def resid_rms(f, th, m):
        return float(np.sqrt(np.sum((f.R @ np.r_[-th, 1.0]) ** 2) / m)) if m else float("nan")

    def report(th):
        th = np.asarray(th)
        return {"test_E_meV_atom": 1e3 * resid_rms(tE, th, tn[0]), "test_F_eV_A": resid_rms(tF, th, tn[1])}

    log(f"reweighting: {len(yD)} derived rows in groups {derived.groups}; V groups "
        f"{ {nm: len(ix) for nm, ix in vcfg.items()} } (configurations); {len(runs)} target folds ({cluster_by}), "
        f"{len(guard)} guard configurations; L {L}; sigma {sig.tolist()}")
    return Problem(lco=lco, PV=np.concatenate(PV), yV=np.concatenate(yV), wV=np.concatenate(wV),
                   groupV=np.concatenate(groupV), clusterV=clusterV, xV=np.concatenate(xV),
                   scaleV=np.concatenate(scaleV), groups=groups, clusters=clusters, guard=guard_rows, report=report,
                   extra={"sigma": sig.tolist(), "n_train": n, "n_derived": len(yD), "guard": guard.tolist(),
                          "cluster_by": cluster_by, "n_guard": int(n_guard), "guard_seed": GUARD_SEED})
