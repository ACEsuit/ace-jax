"""Sandwich cluster layout (math rev. 2): a configuration is one cluster unless it spans > ell in some
direction; then its force rows split into spatial blocks of side ~ell and its E+V rows form one more.
A group label (`row_clusters(groups=...)`: an info key's value, or `detect_runs`) puts every row of the
configurations that share it in one cluster, e.g. one MD run: frames of a trajectory are correlated, so
leaving out one frame at a time understates the spread of the fit."""
import numpy as np


def _widths_and_frac(cfg):
    cell, pos, pbc = np.asarray(cfg.cell, float), np.asarray(cfg.positions, float), np.asarray(cfg.pbc, bool)
    w, frac = np.zeros(3), np.zeros((len(pos), 3))
    vol = abs(np.linalg.det(cell)) if np.all(np.linalg.norm(cell, axis=1) > 0) else 0.0
    inv = np.linalg.inv(cell) if vol > 0 else None
    for a in range(3):
        cr = np.cross(cell[(a + 1) % 3], cell[(a + 2) % 3])
        ncr = np.linalg.norm(cr)
        if pbc[a] and inv is not None and ncr > 1e-12:
            w[a] = vol / ncr
            frac[:, a] = (pos @ inv)[:, a] % 1.0
        elif len(pos):
            # bounding box: along the cell-face normal when usable, else the Cartesian axis
            p = pos @ (cr / ncr) if ncr > 1e-12 else pos[:, a]
            w[a] = p.max() - p.min()
            frac[:, a] = (p - p.min()) / max(w[a], 1e-12)
    return w, frac


def config_blocks(cfg, ell):
    """Block id per atom, or None when the configuration is a single cluster."""
    if not np.isfinite(ell):
        return None
    w, frac = _widths_and_frac(cfg)
    n = np.maximum(1, np.floor(w / ell)).astype(int)
    if np.all(n == 1):
        return None
    idx = np.minimum(np.floor(frac * n).astype(int), n - 1)
    _, ids = np.unique(np.ravel_multi_index(idx.T, n), return_inverse=True)
    return ids.astype(np.int64)


def row_clusters(ds, configs, ell, groups=None):
    """Per batch {"E": (C,), "F": (Ncap,), "V": (C,)} int64 cluster ids (-1 = padding), and K.
    groups: an optional label per live configuration (ds order); configurations with the same label form
    one cluster (all their rows, never split spatially; it may span batches), a None label leaves the
    configuration to the ell rule."""
    n_live = int(np.asarray(ds.cfg_mask).sum())
    if np.isfinite(ell):
        if configs is None:
            raise ValueError("row_clusters: configs is required when ell is finite")
        if len(configs) != n_live:
            raise ValueError(f"row_clusters: {len(configs)} configs but {n_live} live configurations in ds")
    if groups is not None and len(groups) != n_live:
        raise ValueError(f"row_clusters: {len(groups)} group labels but {n_live} live configurations in ds")
    gid = {}
    out, k, gc = [], 0, 0
    for i in range(ds.n_batches):
        cm = np.asarray(ds.cfg_mask[i])
        ncfg = np.asarray(ds.node_cfg[i])
        C, N = len(cm), len(ncfg)
        E, F, V = np.full(C, -1, np.int64), np.full(N, -1, np.int64), np.full(C, -1, np.int64)
        for c in np.flatnonzero(cm):
            nodes = np.flatnonzero(ncfg == c)
            lab = None if groups is None else groups[gc]
            if lab is not None:
                if lab not in gid:
                    gid[lab] = k
                    k += 1
                E[c] = V[c] = gid[lab]
                F[nodes] = gid[lab]
                gc += 1
                continue
            blk = config_blocks(configs[gc], ell) if np.isfinite(ell) else None
            if blk is None:
                E[c] = V[c] = k
                F[nodes] = k
                k += 1
            else:
                F[nodes] = k + blk
                k += int(blk.max()) + 1
                E[c] = V[c] = k
                k += 1
            gc += 1
        out.append({"E": E, "F": F, "V": V})
    return out, k


def detect_runs(configs, block=10, types=None):
    """An MD-run label per configuration, for `row_clusters(groups=...)` when the data carry none.
    Consecutive configurations (file order) of one config_type and size with an identical cell form one run;
    a configuration whose cell differs from both neighbours (a variable-cell trajectory) is cut, with its
    neighbours of the same type and size, into blocks of `block` consecutive frames.  types: only
    configurations of these config_types are labelled (the others get None: their own clusters); the runs
    are found in the subsequence of those configurations.  Labels are "run<n>"."""
    idx = [i for i, c in enumerate(configs) if types is None or c.config_type in types]
    key = [(configs[i].config_type, len(configs[i].numbers),
            tuple(np.round(np.asarray(configs[i].cell, float).ravel(), 6))) for i in idx]
    out = [None] * len(configs)
    n, buf = 0, []

    def flush():
        nonlocal n, buf
        if buf:
            for q in buf:
                out[idx[q]] = f"run{n}"
            n += 1
            buf = []
    k = 0
    while k < len(idx):
        j = k
        while j + 1 < len(idx) and key[j + 1] == key[k]:
            j += 1
        if j > k:
            flush()
            for q in range(k, j + 1):
                out[idx[q]] = f"run{n}"
            n += 1
        else:
            if buf and (key[buf[-1]][:2] != key[k][:2] or len(buf) >= block):
                flush()
            buf.append(k)
        k = j + 1
    flush()
    return out


def cluster_labels(configs, by, types=None, block=10):
    """Group labels for row_clusters: None (by None), detect_runs (by "runs"), else each configuration's
    `group` (load_configs(group_key=by))."""
    if by is None:
        return None
    if by == "runs":
        return detect_runs(configs, block=block, types=types)
    return [c.group for c in configs]
