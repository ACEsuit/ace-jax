"""Derived rows: fixed linear combinations of configuration energies, fitted as extra energy rows.

A derived row i is D_i = sum_k c_ik E_k over training configurations k, with target y_i = sum_k c_ik y_k
(the same combination of the energy labels), a weight w_i and a group name.  Defect - bulk difference
rows, formation energies, phase energy differences and binding energies all have this form.  They carry
the energy noise sigma_E and enter the energy factor of the QR statistics (`with_derived`): the
objective, posterior, ARD and PRESS see them as more energy rows and nothing else changes.

Each row belongs to one configuration, `cluster_cfg` (the file's "of"): a jackknife cluster that leaves
out that configuration also leaves out its derived rows, and an ARD hold-out subset keeps the rows of the
configurations it keeps.  The other configurations a row touches (the bulk reference of a difference row)
always stay available: the rows are evaluated once on the whole training set.

File format (`read_rows`, `write_rows`):

    {"id_key": "config_id" | null,
     "rows": [{"group": "E_vacancy", "of": <id>, "terms": [[<id>, c], ...], "weight": w}, ...],
     "sha256": "<of the training file>" (optional)}

Ids are info[id_key] values, or 0-based indices into the training file when id_key is null.  "weight"
defaults to the "of" configuration's own energy weight w_E.  A row whose one-body terms do not cancel
(sum_k c_ik N_k(Z) != 0 for some species Z) is an error unless the row sets "allow_e0": true."""
import dataclasses
import hashlib
import json
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp

ONE_BODY_TOL = 1e-9


@dataclasses.dataclass(frozen=True)
class DerivedRows:
    """Derived rows over the training configurations (load order): C (n_D, n_cfg) sparse coefficients,
    weight (n_D,), group (n_D,) names, cluster_cfg (n_D,) the index of the configuration each row
    belongs to."""
    C: sp.csr_matrix
    weight: np.ndarray
    group: np.ndarray
    cluster_cfg: np.ndarray

    def __len__(self):
        return self.C.shape[0]

    @property
    def groups(self):
        """Group names in order of first appearance."""
        return list(dict.fromkeys(self.group.tolist()))


def one_body_imbalance(C, configs):
    """(n_D, n_species) sum_k c_ik N_k(Z) per row and species of `configs` (0 when the rows' one-body
    terms cancel), and the species."""
    zs = sorted({int(z) for c in configs for z in np.unique(c.numbers)})
    N = np.array([[np.sum(np.asarray(c.numbers) == z) for z in zs] for c in configs], float)
    return np.asarray(C @ N), zs


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def training_ids(train, id_key):
    """info[id_key] of each frame of the training file `train`, as strings (KeyError naming the first
    frame without it)."""
    from .xyz import read_extxyz
    out = []
    for i, at in enumerate(read_extxyz(train)):
        if id_key not in at.info:
            raise KeyError(f"{train} config {i} has no info key {id_key!r} (derived-row id_key)")
        out.append(str(at.info[id_key]))
    return out


def read_rows(path, configs, train=None):
    """DerivedRows of the file `path` (module docstring) against the training configurations `configs`
    (load_configs order, the training file's).  train: the training file, needed for an id_key (its info
    values) and checked against the file's sha256 when it records one."""
    with open(path) as fh:
        spec = json.load(fh)
    n = len(configs)
    id_key = spec.get("id_key")
    if spec.get("sha256") is not None:
        if train is None:
            raise ValueError(f"{path} records the training file's sha256: pass the training file to check it")
        if file_sha256(train) != spec["sha256"]:
            raise ValueError(f"{path}: the training file {train} does not match the rows' sha256")
    if id_key is None:
        def index(x):
            if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or not 0 <= int(x) < n:
                raise ValueError(f"{path}: id {x!r} is not an index into the {n} training configurations")
            return int(x)
    else:
        if train is None:
            raise ValueError(f"{path} names configurations by info[{id_key!r}]: pass the training file")
        ids = training_ids(train, id_key)
        if len(ids) != n:
            raise ValueError(f"{train} has {len(ids)} frames but {n} training configurations were loaded")
        pos = {}
        for i, x in enumerate(ids):
            if x in pos:
                raise ValueError(f"{train}: info[{id_key!r}] = {x!r} is not unique (configs {pos[x]} and {i})")
            pos[x] = i

        def index(x):
            if str(x) not in pos:
                raise ValueError(f"{path}: no training configuration has {id_key} = {x!r}")
            return pos[str(x)]
    rows = spec["rows"]
    if not rows:
        raise ValueError(f"{path}: no rows")
    r, c, v, w, g, of, e0 = [], [], [], [], [], [], []
    for i, row in enumerate(rows):
        k = index(row["of"])
        for x, coef in row["terms"]:
            j = index(x)
            if configs[j].energy is None:
                raise ValueError(f"{path} row {i}: configuration {x!r} has no energy label")
            r.append(i); c.append(j); v.append(float(coef))
        w.append(float(row["weight"]) if row.get("weight") is not None else float(configs[k].w_E))
        g.append(str(row["group"])); of.append(k); e0.append(bool(row.get("allow_e0", False)))
    C = sp.csr_matrix((v, (r, c)), shape=(len(rows), n))
    C.sum_duplicates()
    w = np.asarray(w)
    if np.any(~np.isfinite(w)) or np.any(w < 0):
        raise ValueError(f"{path}: weights must be finite and >= 0")
    imb, zs = one_body_imbalance(C, configs)
    bad = np.flatnonzero((np.abs(imb).max(axis=1) > ONE_BODY_TOL) & ~np.asarray(e0))
    if len(bad):
        i = int(bad[0])
        raise ValueError(f"{path}: {len(bad)} rows whose one-body terms do not cancel, e.g. row {i} "
                         f"(group {g[i]}): sum_k c_k N_k = {dict(zip(zs, imb[i].tolist()))}; set "
                         f"\"allow_e0\": true on a row that is meant to keep them")
    return DerivedRows(C, w, np.array(g, dtype=object), np.array(of, np.int64))


def write_rows(path, C, group, of, weight=None, ids=None, id_key=None, allow_e0=None, train=None):
    """Write derived rows (module docstring): C (n_D, n_cfg) coefficients (sparse or dense), group (n_D,),
    of (n_D,) training indices of the configurations the rows belong to, weight (n_D,) or None (each row
    takes its configuration's w_E).  ids: per training configuration, the info[id_key] value to write in
    place of its index; train: the training file, whose sha256 is recorded."""
    C = sp.csr_matrix(C)
    name = (lambda j: int(j)) if ids is None else (lambda j: ids[int(j)])
    rows = []
    for i in range(C.shape[0]):
        lo, hi = C.indptr[i], C.indptr[i + 1]
        row = {"group": str(group[i]), "of": name(of[i]),
               "terms": [[name(j), float(c)] for j, c in zip(C.indices[lo:hi], C.data[lo:hi])]}
        if weight is not None:
            row["weight"] = float(weight[i])
        if allow_e0 is not None and allow_e0[i]:
            row["allow_e0"] = True
        rows.append(row)
    out = {"id_key": id_key if ids is not None else None, "rows": rows}
    if train is not None:
        out["sha256"] = file_sha256(train)
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)


# --------------------------------------------------------------------------- helpers to build rows

def knn_reference(query, pool, k, v_scale, site_offset=None, f2_scale="relative", n_cfg=None):
    """Bulk reference of difference rows: for each query cell, the mean per-atom energy of its k nearest
    pool cells, scaled to the query's atom count.  Returns C_ref (n_query, n_cfg) sparse with
    c_ij = N_i / (k N_j) on the k neighbours j, so sum_j c_ij N_j = N_i.

    query: (natoms, volume, f2) arrays of the query cells; pool: (index, natoms, volume, f2) of the
    candidate cells, index their training indices (in ascending order: ties go to the lower index).
    f2 is a thermal coordinate (e.g. the mean squared force component).  Distance
    |v_host - v_j| / v_scale + |f2_j - f2_i| / s with v_j the pool cell's volume per atom, v_host the
    query's volume per lattice site (natoms + site_offset sites: +1 for a vacancy, -1 for an
    interstitial), and s = max(f2_i, 1e-3) for f2_scale "relative" or the number f2_scale."""
    qn, qv, qx = (np.asarray(a, float) for a in query)
    pi, pn, pv, px = (np.asarray(a) for a in pool)
    pn, pv, px = pn.astype(float), pv.astype(float), px.astype(float)
    if len(pi) < k:
        raise ValueError(f"knn_reference: {len(pi)} pool cells, k = {k}")
    off = np.zeros(len(qn)) if site_offset is None else np.asarray(site_offset, float)
    vb = pv / pn
    rows, cols, vals = [], [], []
    for i in range(len(qn)):
        vq = qv[i] / (qn[i] + off[i])
        s = max(float(qx[i]), 1e-3) if f2_scale == "relative" else float(f2_scale)
        d = np.abs(vb - vq) / v_scale + np.abs(px - qx[i]) / s
        nn = np.argsort(d, kind="stable")[:k]
        rows += [i] * k
        cols += pi[nn].tolist()
        vals += (qn[i] / pn[nn] / k).tolist()
    n_cfg = int(pi.max()) + 1 if n_cfg is None else n_cfg
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(qn), n_cfg))


def difference_rows(defect_idx, C_ref):
    """C of the difference rows E_i - sum_j c_ij E_j: one row per defect_idx[i], C_ref (n_defect, n_cfg)
    its reference (e.g. `knn_reference`)."""
    C_ref = sp.csr_matrix(C_ref)
    n = len(defect_idx)
    E = sp.csr_matrix((np.ones(n), (np.arange(n), np.asarray(defect_idx))), shape=C_ref.shape)
    return (E - C_ref).tocsr()


def intercept_rows(C, x, groups, weight=None):
    """One row per group: the OLS intercept of its rows' residuals regressed on [1, x] (x the rows'
    thermal regressor, e.g. F_rms^2), as a combination of the rows, so it is itself a derived row:
    c_g = a_g @ C[rows of g] with a_g the intercept weights.  Returns (C_int (n_groups, n_cfg), names,
    weight_int): with weight, each intercept row takes its group's weight mass sqrt(sum w^2)."""
    C = sp.csr_matrix(C)
    x, groups = np.asarray(x, float), np.asarray(groups, dtype=object)
    names = list(dict.fromkeys(groups.tolist()))
    out, wz = [], []
    for g in names:
        r = np.flatnonzero(groups == g)
        A = np.stack([np.ones(len(r)), x[r]], 1)
        a = np.linalg.solve(A.T @ A, A.T)[0]
        out.append(sp.csr_matrix(a[None, :]) @ C[r])
        if weight is not None:
            wz.append(float(np.sqrt(np.sum(np.asarray(weight, float)[r] ** 2))))
    return sp.vstack(out).tocsr(), names, (np.asarray(wz) if weight is not None else None)


# --------------------------------------------------------------------------- the fit's rows

class DerivedDesign(NamedTuple):
    """Derived rows evaluated on a model: P (n_D, L) design rows, y (n_D,) targets, w (n_D,) weights,
    group (n_D,), cluster_cfg (n_D,) the position of each row's configuration among the live
    configurations of the dataset it is used with (`subset` moves it to a subset's)."""
    P: np.ndarray
    y: np.ndarray
    w: np.ndarray
    group: np.ndarray
    cluster_cfg: np.ndarray

    def subset(self, idx):
        """The rows of the configurations idx (training positions; a dataset built from
        [configs[i] for i in idx]), with cluster_cfg as positions in idx."""
        idx = np.asarray(idx, np.int64)
        pos = np.full(int(max(idx.max(initial=-1), self.cluster_cfg.max(initial=-1))) + 1, -1, np.int64)
        pos[idx] = np.arange(len(idx))
        new = pos[self.cluster_cfg]
        k = new >= 0
        return DerivedDesign(self.P[k], self.y[k], self.w[k], self.group[k], new[k])

    def weighted(self):
        """(w P, w y, yy, n, logw), as `linear.stats.weighted` of energy rows."""
        live = self.w > 0
        yw = self.y * self.w
        return (self.P * self.w[:, None], yw, float(yw @ yw), int(live.sum()),
                float(np.sum(2.0 * np.log(self.w[live]))))


def config_slots(ds):
    """(batch, slot) of each live configuration of ds, in order."""
    cm = np.asarray(ds.cfg_mask)
    b, s = np.nonzero(cm)
    return b.astype(np.int64), s.astype(np.int64)


def derived_design(model, cfg, ds, rows, log=print):
    """DerivedDesign of `rows` (DerivedRows over ds's live configurations) on `model`: one pass over the
    batches holding a configuration the rows touch, collecting those energy rows (n_touched, L) on the
    host, then P = C E_touched and y = C y_touched."""
    import jax
    from .rows import chunked_rows_fn
    C = sp.csr_matrix(rows.C)
    b, s = config_slots(ds)
    if C.shape[1] != len(b):
        raise ValueError(f"derived rows over {C.shape[1]} configurations, but the dataset has {len(b)}")
    touched = np.unique(C.indices)
    at = {int(j): k for k, j in enumerate(touched)}
    E = np.zeros((len(touched), cfg.len_basis))
    y = np.zeros(len(touched))
    fn = chunked_rows_fn(model, cfg)
    for i in np.unique(b[touched]):
        bt = jax.tree.map(lambda a, i=i: a[i], ds)
        rE, yE = np.asarray(fn(bt).E), np.asarray(bt.y_E)
        for j in touched[b[touched] == i]:
            E[at[int(j)]], y[at[int(j)]] = rE[s[j]], yE[s[j]]
    Ct = C[:, touched]
    log(f"derived rows: {len(rows)} rows in groups {rows.groups}, over {len(touched)} configurations")
    return DerivedDesign(np.asarray(Ct @ E), np.asarray(Ct @ y), np.asarray(rows.weight, float),
                         np.asarray(rows.group, dtype=object), np.asarray(rows.cluster_cfg, np.int64))


def with_derived(qs, design):
    """QRStats qs with the derived rows `design` merged into the energy factor (host tpqrt), and their
    yy, n and logw added to the energy scalars."""
    import jax.numpy as jnp
    from .linear.stats import _host_merge
    if design is None or len(design.y) == 0:
        return qs
    if qs.rho_E is not None:
        raise ValueError("derived rows need float64 QR statistics (row_precision float64)")
    Pw, yw, yy, n, logw = design.weighted()
    keep = design.w > 0
    R, c = _host_merge(np.asarray(qs.R_E, np.float64), np.asarray(qs.c_E, np.float64), Pw[keep], yw[keep])
    return qs._replace(R_E=jnp.asarray(R), c_E=jnp.asarray(c), yy_E=qs.yy_E + yy, n_E=qs.n_E + n,
                       logw_E=qs.logw_E + logw)


def group_report(group, w, r):
    """Per group of derived rows (in order of first appearance): rows, sum w^2, and the residuals r (label -
    model, in the rows' units: eV for energy combinations) as bias, rms and max |r|."""
    group, w, r = np.asarray(group, dtype=object), np.asarray(w, float), np.asarray(r, float)
    out = {}
    for g in dict.fromkeys(group.tolist()):
        k = group == g
        out[g] = {"n": int(k.sum()), "w2": float(np.sum(w[k] ** 2)), "bias": float(np.mean(r[k])),
                  "rms": float(np.sqrt(np.mean(r[k] ** 2))), "max_abs": float(np.max(np.abs(r[k])))}
    return out
