"""Group IRLS on the variable rows of a `problem.Problem`, with exact leave-one-fold-out early stopping (a port
of the si-qoi-uq paper's defect_irls engine onto `fit.linear.refit.LeaveClusterOut`).

Targets of an E group (derived rows: residual r = label - model in eV; thermal regressor x)
  intercept  OLS intercept of r on x (the error extrapolated to x = 0, e.g. to the relaxed structure)
  bias       mean r
  mean_abs   mean |r|
Each signed target has a cluster-robust standard error (clusters = folds).  With floor_se a group's ratio is
  rho = max(|target|, se) / max(tol, se),
so a group whose error is within its standard error counts as converged.  V groups use mean |r| in MPa.

rows "zeroT": an E group enters as one intercept row, sum_i c_i (D_i theta) = sum_i c_i y_i (c: the intercept
weights over its rows), weighted by the group's weight mass; a refit without a fold rebuilds it without that
fold's rows (`LeaveClusterOut.without(swap=...)`).

Iteration (weights w = m^2 on squared residuals, one per reweighted group):
  w <- clip(w * rho_train^gamma, [w_start (one-sided) or w_start/cap, w_start * cap])
Early stopping:
  S_k = sqrt(mean over reweighted groups of rho_heldout^2), from leave-one-fold-out residuals
  G_k = max(held-out guard E RMSE per atom, held-out guard F RMSE) / the benchmark's
  stop when G_k > 1 + guard_stop, or S has not improved by delta (relative) for `patience` iterations, or
  the weights are stationary (max |dlog w| < tol_w), or at max_iter.
  Selected at guard limit l, among iterations with G_k <= 1 + l: "min_S" (argmin S) or "first_feasible"
  (the first with every rho_heldout <= 1; argmin S if none).  Both are recorded.
Grid: constant multipliers (a number for every group, or a dict group -> m) scored and selected the same way."""
import dataclasses
import time

import numpy as np

TARGETS = ("intercept", "bias", "mean_abs")


def intercept_weights(x):
    """c with c @ r = the OLS intercept of r regressed on [1, x]."""
    A = np.stack([np.ones_like(x), x], 1)
    return np.linalg.solve(A.T @ A, A.T)[0]


def intercept_se(x, r, cl):
    """Cluster-robust (CR1) standard error of the OLS intercept of r on [1, x], clusters cl."""
    A = np.stack([np.ones_like(x), x], 1)
    Bi = np.linalg.inv(A.T @ A)
    e = r - A @ (Bi @ (A.T @ r))
    u = np.unique(cl)
    if len(u) < 2:
        return float("nan")
    meat = sum(np.outer(A[cl == c].T @ e[cl == c], A[cl == c].T @ e[cl == c]) for c in u)
    V = Bi @ meat @ Bi * len(u) / (len(u) - 1) * (len(r) - 1) / max(len(r) - 2, 1)
    return float(np.sqrt(V[0, 0]))


@dataclasses.dataclass
class SetSpec:
    name: str
    groups: list                   # names of the reweighted groups
    tol: dict                      # group name -> tolerance (eV for E groups, MPa for V)
    target: str = "intercept"
    rows: str = "diff"             # "diff": reweight the derived rows; "zeroT": one intercept row per E group
    holdout: str | None = None     # a config_type whose E groups stay out of the fit (reported only)
    grid: list | None = None       # constant multipliers instead of IRLS
    gamma: float = 0.5
    one_sided: bool = True
    cap: float = 1e4
    floor_se: bool = True
    max_iter: int = 30
    patience: int = 3
    delta: float = 0.01
    tol_w: float = 0.01
    guard: float = 0.10
    guard_stop: float = 0.15
    limits: tuple = (0.05, 0.10, 0.15)
    select: str = "min_S"          # or "first_feasible"


class Engine:
    def __init__(self, prob, log=print, check=True):
        P = self.P = prob
        self.log, self.t0 = log, time.time()
        self.c_int = {}                # E group -> (its rows, intercept weights)
        for gi, g in enumerate(P.groups):
            if g.kind == "E":
                rows = np.flatnonzero(P.groupV == gi)
                if len(np.unique(np.round(P.xV[rows], 6))) >= 2:
                    self.c_int[gi] = (rows, intercept_weights(P.xV[rows]))
        if check and P.lco.checks:
            st = self.state({g.name: 1.0 for g in P.groups if g.kind == "E"}, "zeroT", None)
            st["mD"][:] = 1.0
            U, t, cl, _ = self.var_rows(st)
            P.lco.check_routes(U, t, cl)
        self.bench = self.state({}, "diff", None)
        self.bench_eval = self.evaluate(self.bench)
        self.ref_guard = self.bench_eval["heldout"]["rest_E_meV_atom"], self.bench_eval["heldout"]["rest_F_eV_A"]

    def state(self, mult, rows, holdout):
        """mult: group name -> multiplier of its reweighted rows.  Benchmark: E groups off, V groups at 1."""
        P = self.P
        mD = np.array([1.0 if g.kind == "V" else 0.0 for g in P.groups])
        mZ = np.zeros(len(P.groups))
        for nm, m in mult.items():
            gi = P.gid[nm]
            if P.groups[gi].kind == "E" and rows == "zeroT":
                if gi not in self.c_int:
                    raise ValueError(f"group {nm}: rows zeroT needs at least two distinct thermal regressor values")
                mZ[gi] = m
            else:
                mD[gi] = m
        if holdout is not None:
            for gi, g in enumerate(P.groups):
                if g.dtype == holdout and g.kind == "E":
                    mD[gi] = mZ[gi] = 0.0
        return {"mD": mD, "mZ": mZ}

    def zrow(self, gi, drop=None):
        """Intercept row of E group gi (unweighted), its target and the group's weight mass (optionally without
        the variable rows `drop`)."""
        P = self.P
        rows, c = self.c_int[gi]
        wz = np.sqrt(np.sum(P.wV[rows] ** 2))            # the whole group's weight mass, fixed
        if drop is not None:
            rows = rows[~np.isin(rows, drop)]
            c = intercept_weights(P.xV[rows])
        return c @ P.PV[rows], float(c @ P.yV[rows]), wz

    def var_rows(self, st):
        """Weighted variable rows of state st: U, t, their folds, and [(group, row index)] of the intercept rows."""
        P = self.P
        m = st["mD"][P.groupV]
        live = m > 0
        U = P.PV[live] * (P.wV[live] * m[live])[:, None]
        t = P.yV[live] * P.wV[live] * m[live]
        cl = P.clusterV[live]
        zs, Uz, tz = [], [], []
        for gi in np.flatnonzero(st["mZ"] > 0):
            u, y, wz = self.zrow(gi)
            a = wz * st["mZ"][gi]
            zs.append((gi, len(t) + len(Uz)))
            Uz.append(a * u)
            tz.append(a * y)
        if Uz:
            U, t, cl = np.vstack([U, np.stack(Uz)]), np.concatenate([t, tz]), np.concatenate([cl, -np.ones(len(tz), int)])
        return U, t, cl, zs

    def swap(self, st, zs, k):
        """The intercept rows fold k enters, rebuilt without its rows (LeaveClusterOut.without's swap)."""
        if not zs:
            return None
        drop = np.flatnonzero(self.P.clusterV == k)
        idx, Us, ts = [], [], []
        for gi, j in zs:
            if not np.isin(self.c_int[gi][0], drop).any():
                continue
            u, y, wz = self.zrow(gi, drop)
            a = wz * st["mZ"][gi]
            idx.append(j)
            Us.append(a * u)
            ts.append(a * y)
        return (np.asarray(idx), np.stack(Us), np.asarray(ts)) if idx else None

    def heldout(self, st, U, t, cl, zs, fit):
        """Held-out residual of every variable row (each from its own fold's refit) and the guard E/F residuals."""
        P = self.P
        rV = np.full(len(P.yV), np.nan)
        gE, gF, routes = [], [], {}
        for k in range(len(P.clusters)):
            route = P.lco.route(k)
            routes[route] = routes.get(route, 0) + 1
            thk = P.lco.without(k, U, t, cl, swap=self.swap(st, zs, k), fit=fit)
            rows = np.flatnonzero(P.clusterV == k)
            rV[rows] = P.yV[rows] - P.PV[rows] @ thk
            if k in P.guard:
                XE, yE, nat, XF, yF = P.guard[k]
                gE += list((yE - XE @ thk) / nat)
                gF += list(yF - XF @ thk)
        return rV, {"rest_E_meV_atom": 1e3 * float(np.sqrt(np.mean(np.square(gE)))) if gE else float("nan"),
                    "rest_F_eV_A": float(np.sqrt(np.mean(np.square(gF)))) if gF else float("nan")}, routes

    def metrics(self, r):
        """Per group: value (signed for intercept/bias), its cluster-robust SE, mean |r| and RMS, over the rows
        with a finite residual."""
        P = self.P
        out = {}
        for gi, g in enumerate(P.groups):
            rows = np.flatnonzero(P.groupV == gi)
            rows = rows[np.isfinite(r[rows])]
            if len(rows) == 0:
                continue
            if g.kind == "V":
                out[g.name] = {"mean_abs": float(np.mean(np.abs(r[rows] * P.scaleV[rows]))), "n": int(len(rows))}
                continue
            rr, x, cl = r[rows], P.xV[rows], P.clusterV[rows]
            u = np.unique(cl)
            mu = float(np.mean(rr))
            se_mu = float(np.sqrt(sum((np.sum(rr[cl == k] - mu)) ** 2 for k in u)) / len(rr)
                          * np.sqrt(len(u) / max(len(u) - 1, 1)))
            d = {"bias": mu, "bias_se": se_mu, "mean_abs": float(np.mean(np.abs(rr))),
                 "rms": float(np.sqrt(np.mean(rr ** 2))), "n": int(len(rows))}
            if len(np.unique(np.round(x, 6))) >= 3:
                d.update(intercept=float(intercept_weights(x) @ rr), intercept_se=intercept_se(x, rr, cl))
            else:
                d.update(intercept=float("nan"), intercept_se=float("nan"))
            out[g.name] = d
        return out

    @staticmethod
    def ratio(mt, nm, kd, target, floor_se, tol):
        """rho of group nm: error / tolerance, both floored at the standard error with floor_se."""
        d = mt[nm]
        if kd == "V" or target == "mean_abs":
            return d["mean_abs"] / tol
        v, se = abs(d[target]), d.get(f"{target}_se", float("nan"))
        if floor_se and np.isfinite(se):
            return max(v, se) / max(tol, se)
        return v / tol

    @staticmethod
    def err(mt, nm, kd, target):
        d = mt[nm]
        return d["mean_abs"] if (kd == "V" or target == "mean_abs") else abs(d[target])

    def evaluate(self, st):
        U, t, cl, zs = self.var_rows(st)
        fit = self.P.lco.solve(U, t)
        th = fit[0]
        r_tr = self.P.yV - self.P.PV @ th
        rV, guard, routes = self.heldout(st, U, t, cl, zs, fit)
        return {"theta": th, "train": self.metrics(r_tr), "heldout": {**self.metrics(rV), **guard},
                "report": self.P.report(th) if self.P.report else {}, "routes": routes}

    def run_set(self, spec):
        P = self.P
        if spec.target not in TARGETS or spec.rows not in ("diff", "zeroT") or spec.select not in ("min_S", "first_feasible"):
            raise ValueError(f"set {spec.name}: target {spec.target!r}, rows {spec.rows!r}, select {spec.select!r}")
        gis = [P.gid[g] for g in spec.groups]
        tol = np.array([spec.tol[g] for g in spec.groups], float)
        kinds = [P.groups[gi].kind for gi in gis]
        names = [g.name for g in P.groups]
        hist, thetas = [], []

        def G_of(ho):
            return max(ho["rest_E_meV_atom"] / self.ref_guard[0], ho["rest_F_eV_A"] / self.ref_guard[1])

        def record(k, w, ev):
            S, eh, rh = score_of(ev["heldout"], spec.groups, kinds, tol, spec.target, spec.floor_se)
            Str, et, rt = score_of(ev["train"], spec.groups, kinds, tol, spec.target, spec.floor_se)
            G = G_of(ev["heldout"])
            hist.append({"index": len(hist), "iter": k, "mult": dict(zip(spec.groups, np.sqrt(w).tolist())), "mW": {},
                         "S": S, "S_train": Str, "G": G,
                         "e_heldout": dict(zip(spec.groups, eh.tolist())), "e_train": dict(zip(spec.groups, et.tolist())),
                         "rho_heldout": dict(zip(spec.groups, rh.tolist())), "rho_train": dict(zip(spec.groups, rt.tolist())),
                         "train": ev["train"], "heldout": ev["heldout"], "report": ev["report"], "routes": ev["routes"]})
            thetas.append(ev["theta"])
            self.log(f"{spec.name} {'k' if spec.grid else 'it'} {k}: S {S:.3f} (train {Str:.3f}) G {G:.4f} | held-out "
                     + "  ".join(f"{nm} {_short(ev['heldout'][nm], spec.target)}" for nm in names if nm in ev["heldout"])
                     + f" | rest E {ev['heldout']['rest_E_meV_atom']:.3f} F {ev['heldout']['rest_F_eV_A']:.4f} | mult "
                     + " ".join(f"{x:.3g}" for x in np.sqrt(w)) + _rep(ev["report"]))
            return S, G, rt

        def ev_of(w):
            return self.evaluate(self.state(dict(zip(spec.groups, np.sqrt(w))), spec.rows, spec.holdout))

        stop = "max_iter"
        if spec.grid:
            for k in spec.grid:                   # a dict point (groups not named stay x1) is recorded by its index
                if isinstance(k, dict):
                    bad = set(k) - set(spec.groups)
                    if bad:
                        raise ValueError(f"grid point keys {sorted(bad)} are not groups of {spec.name} "
                                         "(whole-cell multipliers W/W_<type> are not supported)")
                    m = np.array([float(k.get(g, 1.0)) for g in spec.groups])
                else:
                    m = np.full(len(gis), float(k))
                record(len(hist) if isinstance(k, dict) else k, m ** 2, ev_of(m ** 2))
            stop = "grid"
        else:
            w0 = np.ones(len(gis))
            lo, hi = (w0 if spec.one_sided else w0 / spec.cap), w0 * spec.cap
            w, best, since = w0.copy(), np.inf, 0
            for k in range(spec.max_iter + 1):
                S, G, rt = record(k, w, ev_of(w))
                if G > 1 + spec.guard_stop:
                    stop = "guard"
                    break
                if G <= 1 + spec.guard and S < best * (1 - spec.delta):
                    best, since = S, 0
                else:
                    since += 1
                if since >= spec.patience:
                    stop = "patience"
                    break
                if k == spec.max_iter:
                    break
                w_new = np.clip(w * rt ** spec.gamma, lo, hi)
                if np.max(np.abs(np.log(w_new / w))) < spec.tol_w:
                    stop = "stationary"
                    break
                w = w_new
        sel_min, sel_first = {}, {}
        for lim in spec.limits:
            adm = [h for h in hist if h["G"] <= 1 + lim]
            key = f"{lim:.2f}"
            sel_min[key] = min(adm, key=lambda h: h["S"])["index"] if adm else None
            feas = [h for h in adm if max(h["rho_heldout"].values()) <= 1]
            sel_first[key] = feas[0]["index"] if feas else sel_min[key]
        sel = sel_first if spec.select == "first_feasible" else sel_min
        primary = sel.get(f"{spec.guard:.2f}")
        self.log(f"{spec.name}: stopped by {stop}; selected ({spec.select}) {primary} at guard {spec.guard:.2f} ("
                 + ", ".join(f"{k}: {v}" for k, v in sel.items()) + f"; min_S {sel_min}, first_feasible {sel_first}) "
                 f"[{time.time() - self.t0:.0f} s]")
        return {"spec": dataclasses.asdict(spec), "stop": stop, "selected": sel, "primary": primary,
                "selected_min_S": sel_min, "selected_first": sel_first, "history": hist}, np.array(thetas)


def score_of(mt, groups, kinds, tol, target, floor_se):
    """S = sqrt(mean rho^2) over a set's groups, with each group's error e and ratio rho (Engine.ratio)."""
    rho = np.array([Engine.ratio(mt, nm, kd, target, floor_se, t) for nm, kd, t in zip(groups, kinds, tol)])
    e = np.array([Engine.err(mt, nm, kd, target) for nm, kd in zip(groups, kinds)])
    return float(np.sqrt(np.mean(rho ** 2))), e, rho


def specs_from(plan, bench_train, groups):
    """SetSpecs of a plan's sets (rule fields under each set's own).  A tolerance "x<f>" is f times the
    benchmark's training value of that group's metric (bench_train: Engine.bench_eval["train"])."""
    rule = plan.get("rule", {})
    kind = {g.name: g.kind for g in groups}
    fields = {f.name for f in dataclasses.fields(SetSpec)}
    out = []
    for s in plan["sets"]:
        target = s.get("target", rule.get("target", "intercept"))
        tol = {}
        for g, v in s["tol"].items():
            if isinstance(v, str) and v.startswith("x"):
                d = bench_train[g]
                tol[g] = float(v[1:]) * (d["mean_abs"] if (kind[g] == "V" or target == "mean_abs") else abs(d[target]))
            else:
                tol[g] = float(v)
        missing = set(s["groups"]) - set(tol)
        if missing:
            raise ValueError(f"set {s['name']}: no tolerance for groups {sorted(missing)}")
        kw = {k: v for k, v in {**rule, **s}.items() if k in fields}
        kw.update(tol=tol, target=target, limits=tuple(kw.get("limits", (0.05, 0.10, 0.15))))
        out.append(SetSpec(**kw))
    return out


def _short(d, target):
    if "intercept" in d:
        v = d[target] if target in d else d["mean_abs"]
        return f"{v:+.3f}" if target != "mean_abs" else f"{v:.3f}"
    return f"{d['mean_abs']:.3g}"


def _rep(rep):
    return (" | " + " ".join(f"{k} {v:.4g}" for k, v in rep.items())) if rep else ""
