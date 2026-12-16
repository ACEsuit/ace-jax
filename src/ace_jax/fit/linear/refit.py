"""Exact leave-one-cluster-out refits of a linear fit in which some rows change weight between solves
(IRLS reweighting of derived-row groups).

The rows split into fixed rows (a fit's E/F/V rows at their weights, and the prior rows) and variable rows
(U, t), given anew at every solve.  The normal equations are A theta = b with A = R^T R, R from the QR of
every weighted row [P | y].  Under an ARD prior cond(R) reaches ~1e10, so nothing here forms a Gram
matrix or subtracts one: A - X_k^T X_k loses most of its digits there (a Cholesky failure on the Si o3d12
fit, and 3-70 % errors on a d6 model, in the reweighting study this ports).  Two exact routes give the
refit without cluster k:

complement  R_(-k), the factor of every fixed row outside cluster k, from prefix/suffix merges of the
            clusters' own factors (3n merges of triangles, LAPACK tpqrt), kept between solves; at each
            solve the variable rows outside k are merged on top.  For clusters with many rows (a whole MD
            run).  This is the memory driver: one (L, L) triangle per such cluster.
woodbury    for small clusters (m rows, m << L), from the full fit's factor R and c: Z = R^-T U_k^T,
            theta' = R^-1 (y - Z M^-1 Z^T y), M = S + Z^T Z, y = c + Z S t_k, S = diag(+-1) (-1 removes a
            row, +1 adds one).  O(L^2 m) per cluster.  `check_routes` compares it with the complement
            route on the first `check` small clusters.

Coordinates are those of the rows given; with a prior root (`root`), the factors are in prior-scaled
coordinates u = R0 theta and variable rows and theta are mapped from and to the original ones.  Nothing
here knows a model: `fit.jackknife.leave_cluster_out` builds one for an ARD posterior's E/F/V fit."""
import os
from typing import NamedTuple

import numpy as np
import scipy.linalg as sla

from .stats import _host_merge


class Factor(NamedTuple):
    """The QR factor of weighted rows [P | y]: R (n, n) upper triangular, c = Q^T y (n,)."""
    R: np.ndarray
    c: np.ndarray

    @staticmethod
    def empty(n):
        return Factor(np.zeros((n, n)), np.zeros(n))

    def add(self, P, y):
        """The factor with the rows (P (m, n), y (m,)) merged in."""
        P = np.asarray(P, np.float64).reshape(-1, len(self.c))
        if not len(P):
            return self
        return Factor(*_host_merge(self.R, self.c, P, np.asarray(y, np.float64).reshape(-1)))

    def merge(self, other):
        """The factor of both factors' rows (tpqrt skips the zeros of the triangle)."""
        return Factor(*_host_merge(self.R, self.c, np.asarray(other.R), np.asarray(other.c), upper=True))

    def solve(self):
        return sla.solve_triangular(self.R, self.c, check_finite=False)


def complements(base, leaves, store=None):
    """[the factor of base and every leaf but leaf i, for each i], and that of base and all of them: prefix
    and suffix merges, 3n merges of two triangles.  store: a `_Slots` that holds slot i (prefix i, then
    complement i in its place), so the peak is the store plus a few factors; None keeps a list."""
    n = len(leaves)
    slots = store if store is not None else _Slots(n, len(base.c))
    f = base
    for i, leaf in enumerate(leaves):
        slots[i] = f
        f = f.merge(leaf)
    full, suf = f, None
    for i in range(n - 1, -1, -1):
        if suf is not None:
            slots[i] = slots[i].merge(suf)
        suf = leaves[i] if suf is None else leaves[i].merge(suf)
    return slots, full


class _Slots:
    """n factors of width L, in memory or memmapped under a directory (np.save format)."""

    def __init__(self, n, L, directory=None):
        shape_R, shape_c = (n, L, L), (n, L)
        if directory is None:
            self.R, self.c = np.empty(shape_R), np.empty(shape_c)
        else:
            os.makedirs(directory, exist_ok=True)
            fmt = np.lib.format
            self.R = fmt.open_memmap(os.path.join(directory, "complement_R.npy"), "w+", np.float64, shape_R)
            self.c = fmt.open_memmap(os.path.join(directory, "complement_c.npy"), "w+", np.float64, shape_c)

    def __len__(self):
        return len(self.c)

    def __getitem__(self, i):
        return Factor(np.asarray(self.R[i]), np.asarray(self.c[i]))

    def __setitem__(self, i, f):
        self.R[i], self.c[i] = f.R, f.c


def memory_gib(n_complement, L, n_small_rows=0):
    """Bytes (GiB) LeaveClusterOut keeps: one (L, L) + (L,) factor per complement-route cluster and the
    small clusters' fixed rows (L + 1 values each)."""
    return 8.0 * (n_complement * (L * L + L) + n_small_rows * (L + 1)) / 2 ** 30


def woodbury(R, c, U, t, s):
    """theta' of A' = A + U^T S U, b' = b + U^T S t (A = R^T R, b = R^T c, S = diag(s), s = +-1): the
    module docstring's update, by triangular solves (no inverse, no Gram)."""
    Z = sla.solve_triangular(R, np.asarray(U).T, trans="T", check_finite=False)          # (n, m)
    s = np.asarray(s, np.float64)
    y = c + Z @ (s * np.asarray(t))
    M = np.diag(s) + Z.T @ Z
    return sla.solve_triangular(R, y - Z @ np.linalg.solve(M, Z.T @ y), check_finite=False)


class LeaveClusterOut:
    """The full fit and every leave-one-cluster-out refit of fixed rows plus variable rows.

    base: the Factor of the prior rows and of every fixed row outside the clusters.  leaves: {k: Factor} of
    the clusters on the complement route.  small: {k: (P, y)}, the weighted fixed rows of the clusters on
    the Woodbury route.  check: how many small clusters (the first, by id) also get a complement factor,
    for `check_routes`.  directory: memmap the complement factors there (np.save files) instead of holding
    them in memory.  max_gib: an error before any merge when `memory_gib` of the request exceeds it.
    root: a prior_root.PriorRoot when the factors are in prior-scaled coordinates (`fit.jackknife.leave_cluster_out`):
    variable rows are then given, and theta returned, in the original coordinates.

    Variable rows: U (m, n) weighted rows, t (m,) weighted targets, cluster (m,) the cluster of each row
    (-1: none, never left out).  A cluster may have variable rows and no fixed rows."""

    def __init__(self, base, leaves=None, small=None, check=2, directory=None, max_gib=None, root=None,
                 log=print):
        leaves, small = dict(leaves or {}), dict(small or {})
        both = set(leaves) & set(small)
        if both:
            raise ValueError(f"LeaveClusterOut: clusters {sorted(both)[:5]} are both leaves and small")
        self.n, self.root, self.log = len(base.c), root, log
        self.small = {int(k): (np.asarray(P, np.float64), np.asarray(y, np.float64)) for k, (P, y) in small.items()}
        self.checks = sorted(self.small)[:max(int(check), 0)]
        ids = sorted(int(k) for k in leaves) + self.checks
        n_rows = sum(len(y) for _, y in self.small.values())
        gib = memory_gib(len(ids), self.n, n_rows)
        if max_gib is not None and gib > max_gib:
            raise MemoryError(f"LeaveClusterOut: {len(ids)} complement factors at L = {self.n} and {n_rows} "
                              f"small-cluster rows need {gib:.1f} GiB > max_gib = {max_gib}")
        rest = base
        for k in sorted(set(self.small) - set(self.checks)):
            rest = rest.add(*self.small[k])
        lf = [leaves[k] for k in sorted(leaves)] + [Factor.empty(self.n).add(*self.small[k]) for k in self.checks]
        self._comp, self.full = complements(rest, lf, _Slots(len(ids), self.n, directory))
        self._slot = {k: i for i, k in enumerate(ids)}
        self.gib = gib
        log(f"leave-cluster-out: {len(leaves)} clusters by complement, {len(self.small)} by Woodbury "
            f"({len(self.checks)} checked), {gib:.2f} GiB" + (f" under {directory}" if directory else ""))

    @property
    def clusters(self):
        return sorted(set(self._slot) | set(self.small))

    def route(self, k):
        return "woodbury" if (k in self.small or k not in self._slot) else "complement"

    def _rows(self, U, t):
        if U is None:
            return np.zeros((0, self.n)), np.zeros(0)
        U = np.asarray(U, np.float64).reshape(len(np.atleast_1d(t)), -1)
        if self.root is not None:
            U = np.asarray(self.root.rows(U))
        return U, np.asarray(t, np.float64).reshape(-1)

    def _theta(self, u):
        return u if self.root is None else np.asarray(self.root.primal(u))

    def solve(self, U=None, t=None):
        """(theta, factor) of the fixed rows plus the variable rows."""
        f = self.full.add(*self._rows(U, t))
        return self._theta(f.solve()), f

    def without(self, k, U=None, t=None, cluster=None, swap=None, fit=None, route=None):
        """theta of the refit without cluster k: its fixed rows and its variable rows (cluster == k) dropped.
        swap (idx, U_new, t_new): for this refit, the variable rows idx are replaced by the rows U_new (e.g.
        a group's intercept row rebuilt without cluster k).  fit: solve(U, t)'s result, reused by the
        Woodbury route.  route: force "complement" (a leaf or checked cluster) or "woodbury"."""
        k = int(k)
        route = route or self.route(k)
        Uu, tt = self._rows(U, t)
        cl = np.full(len(tt), -1) if cluster is None else np.asarray(cluster).reshape(-1)
        drop = cl == k
        Un, tn = np.zeros((0, self.n)), np.zeros(0)
        if swap is not None:
            idx, Un, tn = swap
            drop[np.asarray(idx, int)] = True
            Un, tn = self._rows(Un, tn)
        if route == "complement":
            if k not in self._slot:
                raise ValueError(f"cluster {k} has no complement factor")
            f = self._comp[self._slot[k]].add(np.concatenate([Uu[~drop], Un]), np.concatenate([tt[~drop], tn]))
            return self._theta(f.solve())
        if fit is None:
            fit = self.solve(U, t)
        f = fit[1]
        Pk, yk = self.small.get(k, (np.zeros((0, self.n)), np.zeros(0)))
        Ud = np.concatenate([Uu[drop], Pk, Un])
        td = np.concatenate([tt[drop], yk, tn])
        s = np.concatenate([-np.ones(int(drop.sum()) + len(yk)), np.ones(len(tn))])
        if not len(s):
            return self._theta(f.solve())
        return self._theta(woodbury(f.R, f.c, Ud, td, s))

    def check_routes(self, U=None, t=None, cluster=None, tol=1e-2):
        """|theta_W - theta_C| / |theta_C - theta| of the two routes on the checked clusters (theta the full
        fit), logged; an error above tol (the Woodbury update is then inaccurate at this conditioning)."""
        fit = self.solve(U, t)
        out = {}
        for k in self.checks:
            a = self.without(k, U, t, cluster, fit=fit, route="woodbury")
            b = self.without(k, U, t, cluster, route="complement")
            out[k] = float(np.linalg.norm(a - b) / max(np.linalg.norm(b - fit[0]), 1e-300))
            self.log(f"route check, cluster {k}: Woodbury vs complement, relative difference {out[k]:.1e}")
            if out[k] > tol:
                raise RuntimeError(f"leave-cluster-out: the Woodbury refit of cluster {k} is inaccurate here "
                                   f"({out[k]:.1e} > {tol}); route every cluster by complement")
        return out
