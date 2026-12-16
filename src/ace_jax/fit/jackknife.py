"""The jackknife of the E/F/V fit: PRESS scores of its row clusters and the committee form of the force
shape, on `ace_jax.uq.jackknife` (whose names are re-exported here)."""
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..uq.jackknife import (ATOM_CHUNK, _MU_FLOOR, _solve_sym, atom_chunk, atom_shape, press_scores_rows,  # noqa: F401
                            shape_factor, truncate_shape_factor)


def _batch_rows(r, bt, ids, sig):
    """Whitened rows Psi (n, L), targets y~ (n,), cluster id (n,), row-block id (n,) of one batch's live rows,
    sorted (stably) by cluster id.  r: the batch's linear rows (.E, .F, .V).
    Row blocks (for mode="block"): an energy row, an atom's 3 force rows, a config's 6 virial rows."""
    C, L = r.E.shape
    N = r.F.shape[0]
    P = np.concatenate([np.asarray(r.E), np.asarray(r.F).reshape(-1, L), np.asarray(r.V).reshape(-1, L)])
    y = np.concatenate([np.asarray(bt.y_E), np.asarray(bt.y_F).reshape(-1), np.asarray(bt.y_V).reshape(-1)])
    w = np.concatenate([np.asarray(bt.w_E) / sig[0], np.repeat(np.asarray(bt.w_F), 3) / sig[1],
                        np.repeat(np.asarray(bt.w_V), 6) / sig[2]])
    k = np.concatenate([np.asarray(ids["E"]), np.repeat(np.asarray(ids["F"]), 3), np.repeat(np.asarray(ids["V"]), 6)])
    blk = np.concatenate([np.arange(C), C + np.repeat(np.arange(N), 3), C + N + np.repeat(np.arange(C), 6)])
    live = np.flatnonzero((k >= 0) & (w > 0))
    live = live[np.argsort(k[live], kind="stable")]
    return P[live] * w[live, None], y[live] * w[live], k[live], blk[live]


def spanning_clusters(clusters):
    """Ids of the clusters whose rows come in more than one batch of `clusters` (row_clusters' layout)."""
    seen = [np.unique(np.concatenate([np.asarray(a).ravel() for a in b.values()])) for b in clusters]
    ids, n = np.unique(np.concatenate([s[s >= 0] for s in seen] or [np.zeros(0, np.int64)]), return_counts=True)
    return ids[n > 1]


def _with_derived(out, derived, slot, ids, sig):
    """_batch_rows' output with the derived rows of this batch (`slot`: their configurations' slots) added:
    each in its configuration's energy cluster, whitened at sig[0], a row block of its own."""
    Pw, yw, k, blk = out
    kd = np.asarray(ids["E"])[slot]
    w = derived.w / sig[0]
    live = (kd >= 0) & (w > 0)
    if not live.any():
        return out
    b0 = (blk.max() + 1) if len(blk) else 0
    Pw = np.concatenate([Pw, derived.P[live] * w[live, None]])
    yw = np.concatenate([yw, derived.y[live] * w[live]])
    k = np.concatenate([k, kd[live]])
    blk = np.concatenate([blk, b0 + np.arange(int(live.sum()))])
    o = np.argsort(k, kind="stable")
    return Pw[o], yw[o], k[o], blk[o]


def fit_batches(prob, ds, clusters, sig, rows_fn=None, derived=None, tap=None):
    """Per batch of ds, `_batch_rows` of its E/F/V rows whitened at the noise scales sig (E, F, V) with
    clusters[i] their cluster ids, and the derived rows (`derived.DerivedDesign` over ds's configurations)
    of the configurations in that batch, each in its configuration's energy cluster: the rows of
    `press_scores` and `leave_cluster_out`.  rows_fn: the joint (ard-gp) rows, default the linear rows.
    tap(i, bt, r): called with each batch, its raw rows first (a caller collecting other rows in the same pass)."""
    from .rows import chunked_rows_fn
    rows = chunked_rows_fn(prob.model, prob.cfg) if rows_fn is None else rows_fn
    if derived is not None and len(derived.y):
        if rows_fn is not None:
            raise ValueError("derived rows are linear-arm rows: not with the joint (ard-gp) rows")
        from .derived import config_slots
        b, s = config_slots(ds)
        if len(derived.cluster_cfg) and derived.cluster_cfg.max() >= len(b):
            raise ValueError(f"derived rows of configuration {derived.cluster_cfg.max()}, but ds has {len(b)}")
        db, ds_ = b[derived.cluster_cfg], s[derived.cluster_cfg]
    else:
        derived = None
    for i in range(ds.n_batches):
        bt = jax.tree.map(lambda a, i=i: a[i], ds)
        r = rows(bt)
        if tap is not None:
            tap(i, bt, r)
        out = _batch_rows(r, bt, clusters[i], sig)
        if derived is not None and np.any(db == i):
            m = db == i
            out = _with_derived(out, derived._replace(**{f: getattr(derived, f)[m] for f in derived._fields}),
                                ds_[m], clusters[i], sig)
        yield out


def press_scores(post, prob, ds, clusters, K, sig, mode="exact", rows_fn=None, max_span_gib=16.0, derived=None):
    """`uq.jackknife.press_scores_rows` of the E/F/V rows of ds, whitened at the noise scales sig (E, F, V),
    with clusters[i] the cluster ids of batch i's rows (`uq.clusters.row_clusters`):
    G (L, K) with g~_k = Psi_k^T (I - H_kk)^-1 rho_k (rho_k = y~_k - Psi_k c), and lambda_max(H_kk).

    mode: "exact" (n_k x n_k solve of I - W^T W; push-through when n_k > L), "pushthrough" (always the
    L x L form: S_k = L (I - W W^T) L^T, so g~_k = L (I - W W^T)^-1 W rho_k / dinv), or "block"
    (block-diagonal approximation of I - H_kk over E rows, per-atom F triples and per-config V sextets).
    Only the stored Cholesky factor is used (S is never formed).  Clusters are processed batch by batch,
    so memory scales with one batch's rows.  A cluster whose rows come in several batches (a group of
    configurations, `row_clusters(groups=...)`) is accumulated over them in the push-through form, one
    (L, L) accumulator each (press_scores_rows; max_span_gib caps their total).
    rows_fn (ard.rows_fn_for): the joint rows [B | k(B, B_M)] of an ard-gp posterior; default the linear
    rows.  The prior root R0 (post.prior_root) stands in for D: W = L^-1 (Psi_k R0^-1)^T and, push-through,
    g~_k = R0^T L z (M = 0: the diagonal D, evaluated as before).
    derived (`derived.DerivedDesign` over ds's configurations): its rows join their configuration's energy
    cluster, in that configuration's batch, so they add no spanning cluster."""
    return press_scores_rows(post, fit_batches(prob, ds, clusters, sig, rows_fn, derived), K, mode, span=spanning_clusters(clusters), max_span_gib=max_span_gib)


def committee_coefs(R, dinv, cfg):
    """C = D^-1 R split into the compact per-species blocks of the design layout (`rows._place`):
    (CB (NZ, n_B, r), CP (NZ, n_pair, r)).  Rows of R past the readout (joint-E0 columns) are dropped:
    they are zero on every force row."""
    NZ, nB, nP = cfg.NZ, cfg.n_B, cfg.n_pair
    L0 = (nB + nP) * NZ
    C = jnp.asarray(dinv, jnp.float64)[:L0, None] * jnp.asarray(R, jnp.float64)[:L0]
    return C[:NZ * nB].reshape(NZ, nB, -1), C[NZ * nB:].reshape(NZ, nP, -1)


COMMITTEE_NODE_CHUNK = 64     # centre nodes per pass of committee_forces (bounds (nc, n_B, n_A) and (nc, n_B, r))


def _committee_body(model, batch, CB, CP, nc):
    Ncap, K = batch.nbr.shape
    r = CB.shape[-1]
    n_chunks = -(-Ncap // nc)
    pad = n_chunks * nc - Ncap
    Np = Ncap + pad
    rij = jnp.concatenate([batch.rij, jnp.broadcast_to(batch.rij[-1:], (pad, K, 3))])
    nbr = jnp.concatenate([batch.nbr, jnp.zeros((pad, K), batch.nbr.dtype)])
    msk = jnp.concatenate([batch.nbr_mask, jnp.zeros((pad, K), bool)])
    node_z = jnp.concatenate([batch.node_z, jnp.zeros(pad, batch.node_z.dtype)])
    sl = lambda a, s0: jax.lax.dynamic_slice_in_dim(a, s0, nc)

    def body(i, P):
        s0 = i * nc
        r_c, nb_c, m_c, z_c = sl(rij, s0), sl(nbr, s0), sl(msk, s0), sl(node_z, s0)
        T = model.committee_edge_grad_dense(r_c, jnp.broadcast_to(z_c[:, None], (nc, K)), node_z[nb_c], m_c,
                                            z_c, CB, CP)                              # (nc, K, r, 3)
        P = P - jax.ops.segment_sum(T.reshape(nc * K, r, 3), nb_c.reshape(-1), num_segments=Np)   # receivers
        return jax.lax.dynamic_update_slice_in_dim(P, sl(P, s0) + T.sum(1), s0, 0)               # senders

    P = jax.lax.fori_loop(0, n_chunks, body, jnp.zeros((Np, r, 3)))
    return jnp.swapaxes(P[:Ncap], 1, 2)


_committee_jit = eqx.filter_jit(_committee_body)


def committee_forces(model, cfg, batch, CB, CP, node_chunk=None):
    """P (Ncap, 3, r): the forces of the r-output linear model (CB, CP) on every node of one batch, i.e.
    phi_a^T C per atom without the design rows phi (Ncap, 3, L) or the edge Jacobian (E, D, 3)."""
    nc = int(min(node_chunk or COMMITTEE_NODE_CHUNK, batch.nbr.shape[0]))
    return _committee_jit(model, batch, jnp.asarray(CB), jnp.asarray(CP), nc)


def committee_shape(model, cfg, batch, R, dinv, node_chunk=None):
    """The shape V (Ncap, 3, 3) = P P^T of `atom_shape(R, dinv, rows.F)` from `committee_forces` with
    C = D^-1 R: equal to roundoff (tests/test_shape_committee.py), with memory O(Ncap r) not O(Ncap L)."""
    CB, CP = committee_coefs(R, dinv, cfg)
    P = committee_forces(model, cfg, batch, CB, CP, node_chunk)
    return np.asarray(jnp.einsum("nar,nbr->nab", P, P))


def leave_cluster_out(post, prob, ds, clusters, sig, n_var=None, complement_below=2000, derived=None, rest=None,
                      **kw):
    """`fit.linear.refit.LeaveClusterOut` of an ARD posterior's fit, in its prior-scaled coordinates u = R0 theta:
    the fixed rows are the E/F/V rows of ds whitened at the noise scales sig (`fit_batches`: the rows and
    clusters of `press_scores`), derived rows (a `fit.derived.DerivedDesign`) with their configurations'
    clusters as there, and the prior rows diag(sqrt(lambda)) (`uq.ard.scaled_prior`).  clusters: row_clusters'
    per-batch ids.  Variable rows are then given, and theta returned, in the original coordinates.
    Linear arm only (not ard-gp).  The rest as `leave_cluster_out_rows`."""
    from ..uq.ard import scaled_prior
    return leave_cluster_out_rows(scaled_prior(post), post.prior_root, fit_batches(prob, ds, clusters, sig, derived=derived),
                                  n_var, complement_below, rest, **kw)


def leave_cluster_out_rows(lam, root, batches, n_var=None, complement_below=2000, rest=None, **kw):
    """`fit.linear.refit.LeaveClusterOut` of the prior rows diag(sqrt(lam)) and the whitened rows of `batches`
    (`fit_batches`' (P, y, cluster, block) per batch), in the coordinates u = R0 theta of `root` (a PriorRoot:
    rows enter as P R0^-1, theta = R0^-1 u; lam is the prior precision in those coordinates).

    A cluster goes by complement when its fixed rows plus n_var[k] variable rows plus 2 exceed L, or every
    cluster does when L < complement_below (each factor is then small); otherwise by Woodbury.  Its rows are
    held as rows until they reach that size, then merged into a factor as further batches come.  rest: a
    cluster id whose rows are never left out: they join the base factor.
    kw: LeaveClusterOut's (check, directory, max_gib, log)."""
    from .linear.refit import Factor, LeaveClusterOut
    L = len(lam)
    n_var = dict(n_var or {})

    def big(k, m):
        return k == rest or L < complement_below or m + n_var.get(k, 0) + 2 > L
    acc = {}                                  # k -> Factor, or a list of (P, y) while small
    for out in batches:
        P, y, kid = np.asarray(root.rows(jnp.asarray(out[0]))), np.asarray(out[1]), np.asarray(out[2])
        ids, starts = np.unique(kid, return_index=True)
        for k, a, b in zip(ids.tolist(), starts, np.r_[starts[1:], len(kid)]):
            cur = acc.get(k, [])
            if isinstance(cur, list):
                cur = cur + [(P[a:b], y[a:b])]
                if big(k, sum(len(t) for _, t in cur)):
                    f = Factor.empty(L)
                    for Pc, yc in cur:
                        f = f.add(Pc, yc)
                    cur = f
            else:
                cur = cur.add(P[a:b], y[a:b])
            acc[k] = cur
    base = Factor.empty(L).add(np.diag(np.sqrt(np.asarray(lam, np.float64))), np.zeros(L))
    if rest is not None and rest in acc:
        base = base.merge(acc.pop(rest))
    leaves = {k: v for k, v in acc.items() if not isinstance(v, list)}
    small = {k: (np.concatenate([p for p, _ in v]), np.concatenate([t for _, t in v]))
             for k, v in acc.items() if isinstance(v, list)}
    return LeaveClusterOut(base, leaves, small, root=root, **kw)
