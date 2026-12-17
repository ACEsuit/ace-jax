"""Radial embedding: transform, envelope, and the splined Rnl.

Mirrors ACEpotentials' SplineRnlrzzBasis, which evaluates

    Rnl(r, zi, zj) = spline_{zi,zj}(x) * envelope(r, x),   x = T_{zi,zj}(r)

The transform and envelope stay analytic in Julia too; only x -> Wnlq*polys(x)
is splined.  Exporting Julia's own spline coefficients means we reproduce what
Julia evaluates rather than re-approximating it.

No module-level jax.config here, or anywhere in this package: precision is the
caller's to choose.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np


def agnesi_normalized(r, params):
    """NormalizedTransform(GeneralizedAgnesiTransform); params = (p,q,a,rin,r0,yin,ycut).

    y = 1                                   for r <= rin
      = 1 / (1 + a s^q / (1 + s^(q-p)))     otherwise,  s = (r-rin)/(r0-rin)
    x = clamp(-1 + 2 (y - yin)/(ycut - yin), -1, 1)
    """
    p, q, a, rin, r0, yin, ycut = [params[..., i] for i in range(7)]
    s = (r - rin) / (r0 - rin)
    # guard s=0: s**(q-p) is fine but s**q/(1+s^(q-p)) is 0/1 -> y=1, matching r<=rin
    s_safe = jnp.where(s > 0, s, 1.0)
    y_gen = 1.0 / (1.0 + a * s_safe**q / (1.0 + s_safe ** (q - p)))
    y = jnp.where(r > rin, y_gen, 1.0)
    x = -1.0 + 2.0 * (y - yin) / (ycut - yin)
    return jnp.clip(x, -1.0, 1.0)


def env_poly2sx(x, params):
    """PolyEnvelope2sX; params = (x1, x2, p1, p2, s).  s (x-x1)^p1 (x2-x)^p2 on (x1,x2)."""
    x1, x2, p1, p2, s = [params[..., i] for i in range(5)]
    inside = (x > x1) & (x < x2)
    a = jnp.where(inside, x - x1, 1.0)
    b = jnp.where(inside, x2 - x, 1.0)
    return jnp.where(inside, s * a**p1 * b**p2, 0.0)


def env_ace1_poly1sr(r, params):
    """ACE1_PolyEnvelope1sR; params = (rcut, r0, p).

    s^-p - sc^-p + p sc^(-p-1) (s - sc),  s = r/r0, sc = rcut/r0;  0 for r > rcut.
    """
    rcut, r0, p = params[..., 0], params[..., 1], params[..., 2]
    inside = r <= rcut
    s = jnp.where(inside & (r > 0), r / r0, 1.0)
    sc = rcut / r0
    val = s ** (-p) - sc ** (-p) + p * sc ** (-p - 1.0) * (s - sc)
    return jnp.where(inside, val, 0.0)


def _bspline_rows(x, x0, h, n):
    """The 4 coefficient rows each x reads, (..., 4), and their cubic weights."""
    k = (x - x0) / h + 1.0                       # Julia 1-based grid coordinate
    ix = jnp.clip(jnp.floor(k).astype(jnp.int32), 1, n - 1)
    t = k - ix
    ct = 1.0 - t
    w = jnp.stack([ct**3 / 6.0,
                   (4.0 - 6.0 * t**2 + 3.0 * t**3) / 6.0,
                   (4.0 - 6.0 * ct**2 + 3.0 * ct**3) / 6.0,
                   t**3 / 6.0], axis=-1)          # (..., 4)
    # Julia coefs[ix-1 .. ix+2] with OffsetArray base 0 -> rows ix-1 .. ix+2
    return ix[..., None] + jnp.arange(-1, 3), w


def spline_eval(x, coefs, x0, h, n, poly=False):
    """Uniform cubic B-spline, matching Interpolations.cubic_spline_interpolation.

    `coefs` has shape (ncoef, F) with ncoef = n + 2: one pad coefficient at each
    end, laid out so that Julia's OffsetArray index 0..n+1 is row 0..n+1 here.
    Evaluation is a 4-coefficient gather and a cubic, as the plan anticipated.
    Or `spline_local`'s (n - 1, 4, F), the float32 form (`with_dtype`); with
    `poly`, `spline_poly`'s (n - 1, 4, F), a cubic in t per interval (Horner).
    """
    if poly:
        k = (x - x0) / h + 1.0
        ix = jnp.clip(jnp.floor(k).astype(jnp.int32), 1, n - 1)
        t = (k - ix)[..., None]
        g = coefs[ix - 1]                         # (..., 4, F): one row per x
        return ((g[..., 3, :] * t + g[..., 2, :]) * t + g[..., 1, :]) * t + g[..., 0, :]
    idx, w = _bspline_rows(x, x0, h, n)
    if coefs.ndim == 3:                           # local: c_ix + sum_k w_k (c_k - c_ix), sum_k w_k = 1
        g = coefs[idx[..., 1] - 1]                # (..., 4, F): one row per x
        return g[..., 1, :] + sum(w[..., k, None] * g[..., k, :] for k in (0, 2, 3))
    g = coefs[idx]                                # (..., 4, F)
    return jnp.einsum("...k,...kf->...f", w, g)


def spline_local(coefs):
    """A B-spline table (..., n + 2, F) in local form (..., n - 1, 4, F): row ix - 1 holds the
    four coefficients interval ix reads (`_bspline_rows`, ix in 1..n-1) as [c_ix-1 - c_ix, c_ix,
    c_ix+1 - c_ix, c_ix+2 - c_ix].  Form it in float64, then cast: S' = sum_k w'_k(t) c_k / h
    then reads only the differences, at their own relative precision, where float32 c_k carry
    ~6e-8 |c| each and S' ~6e-8 |c| / h of noise -- which grows with the grid and which a
    cancelling readout amplifies (tests/test_spline_float32.py).  Same value, 4x the table."""
    c = jnp.asarray(coefs)
    rows = jnp.arange(c.shape[-2] - 3)[:, None] + jnp.arange(4)
    g = c[..., rows, :]                           # (..., n - 1, 4, F)
    base = g[..., 1:2, :]
    return jnp.concatenate([g[..., :1, :] - base, base, g[..., 2:, :] - base], axis=-2)


def spline_poly(coefs):
    """A B-spline table (..., n + 2, F) as its cubic per interval, (..., n - 1, 4, F): row ix - 1 holds
    [a0, a1, a2, a3] with S = a0 + a1 t + a2 t^2 + a3 t^3 on interval ix (`_bspline_rows`' ix and t).
    Form it in float64, then cast: every derivative in t is then a sum of terms at their own relative
    precision, S'' = (2 a2 + 6 a3 t) / h^2 included.  `spline_local`'s differences keep S' that way, but
    S'' reads their second differences, ~|c'| h^2 from terms ~|c'| h: ~6e-8 |c'| / h of float32 noise,
    which grows with the grid (a 3,360-atom silicon slab with a linear ACE, Hessian-vector products
    against float64: 6.5e-3 at 4000 intervals and 2.5e-2 at 16384 in that form, 5e-4 in this one, where
    the product basis sets it).  Read with `spline_eval(poly=True)`."""
    c = jnp.asarray(coefs)
    rows = jnp.arange(c.shape[-2] - 3)[:, None] + jnp.arange(4)
    g = c[..., rows, :]                           # (..., n - 1, 4, F)
    c0, c1, c2, c3 = (g[..., k, :] for k in range(4))
    return jnp.stack([(c0 + 4.0 * c1 + c2) / 6.0, (c2 - c0) / 2.0, (c0 - 2.0 * c1 + c2) / 2.0,
                      (c3 - c0 + 3.0 * (c1 - c2)) / 6.0], axis=-2)


def _pairs(x, coefs, zi, zj, x0, h, n, poly=False):
    return jax.vmap(lambda xx, c: spline_eval(xx, c, x0, h, n, poly))(x, coefs[zi, zj])


_pairs_jit = jax.jit(_pairs, static_argnames=("x0", "h", "n", "poly"))


def spline_eval_pairs(x, coefs, zi, zj, x0, h, n, poly=False):
    """`spline_eval` per edge on its own species pair's table: x, zi, zj (E,),
    coefs (NZ, NZ, ncoef, F) -> (E, F), as `vmap(spline_eval)(x, coefs[zi, zj])`.

    Under a trace (inside the caller's jit / grad / vmap) that expression is
    inlined as is, so the caller's program -- its fusion, hence its rounding --
    is exactly what it was before this helper existed; XLA fuses it into a
    4-row gather per edge.  Called eagerly (op by op, e.g. an un-jitted
    `model.radial`), the same expression would materialise the (E, ncoef, F)
    per-edge table first -- 32 GB for 20k edges on a 2000-interval `to_spline`
    table -- so the eager call goes through a jitted copy instead.  Wrapping
    the traced call in its own jit too is NOT equivalent: the nested jit
    changes the outer program's fusion, which moved the bit-exact
    run_linear_pops_auto pipeline golden at 1e-12.  Explicit row gathers
    measured 1-12% slower on an A100 (bench/perf/results/learned_radial_8192_gather_*.json)."""
    if any(isinstance(a, jax.core.Tracer) for a in (x, coefs, zi, zj)):
        return _pairs(x, coefs, zi, zj, x0, h, n, poly)
    return _pairs_jit(x, coefs, zi, zj, x0=x0, h=h, n=n, poly=poly)


def env_poly1sr(r, params):
    """PolyEnvelope1sR; params = (rcut, p).  ((r/rcut)^-p - 1)(1 - r/rcut), 0 beyond rcut.

    Distinct from ACE1_PolyEnvelope1sR: `ace_model`'s pair basis uses this one,
    `ace1_model`'s uses the ACE1 form.
    """
    rcut, p = params[..., 0], params[..., 1]
    inside = r < rcut
    s = jnp.where(inside & (r > 0), r / rcut, 1.0)
    return jnp.where(inside, (s ** (-p) - 1.0) * (1.0 - s), 0.0)


def poly_recursion(y, A, B, C):
    """OrthPolyBasis1D3T: P0 = A0, P1 = A1 y + B1, Pk = (Ak y + Bk) P_{k-1} + Ck P_{k-2}.

    Three coefficient vectors are the whole basis, which is why the analytic
    branch exports so little.  Validated against Julia in earlier at 1.4e-15.
    """
    n = A.shape[0]
    out = [jnp.broadcast_to(A[0], y.shape), A[1] * y + B[1]]
    for k in range(2, n):
        out.append((A[k] * y + B[k]) * out[k - 1] + C[k] * out[k - 2])
    return jnp.stack(out, axis=-1)                       # (..., n_polys)


# ---------------------------------------------------------------------------
# The tensor radial R_nl of the ACE basis as functions of its arrays.  `f` is any object with the
# radial's fields under ACEModel's names: an ACEModel, or a `TensorRadial` (those fields alone).

def radial_one(r, zi, zj, kind, trans, coefs, grid, Wnlq, ABC, env):
    """One radial basis, either branch.  `env` is the already-evaluated
    envelope; both branches multiply by it identically."""
    x = agnesi_normalized(r, trans[zi, zj])
    if kind == "spline":
        x0, h, n = grid
        val = spline_eval_pairs(x, coefs, zi, zj, x0, h, n)     # never coefs[zi, zj]
    elif kind == "analytic":
        P = poly_recursion(x, *ABC)                        # (E, n_q)
        if Wnlq.shape[:2] == (1, 1):
            # one species: a plain (E, q) x (q, n) dot.  The per-edge gathered contraction becomes a
            # reduce fusion whose fusion-autotuner candidates took ptxas ~580 s on an A100 under vmap
            # (docs/dev/batched-evaluation-results.md); the dot is also ~3% faster
            val = P @ Wnlq[0, 0].T
        else:
            val = jnp.einsum("eq,enq->en", P, Wnlq[zi, zj])    # (E, n_rnl)
    else:
        raise ValueError(f"unknown radial_kind {kind!r}")
    return val * env[:, None]


def rnl_basis_values(f, r, zi, zj):
    """(E, n_q) the analytic tensor radial's basis per edge, R_nl = sum_q basis_q W_nlq:
    env(x) P_q(x) ("poly"), or PACE's g_k(r) ("sbessel", `pace_radial._sbessel` on [0, rc]
    with rc the pair cutoff, zero from rc on)."""
    n_q = f.rnl_Wnlq.shape[-1]
    if f.rnl_basis == "sbessel":
        from .pace_radial import _sbessel
        rc = f.pair_envelope[zi, zj, 0]
        inside = r < rc
        g = _sbessel(jnp.where(inside, r, 0.5 * rc), rc, n_q)
        return jnp.where(inside[:, None], g, 0.0)
    if f.rnl_basis != "poly":
        raise ValueError(f"unknown rnl_basis {f.rnl_basis!r}")
    x = agnesi_normalized(r, f.rnl_transform[zi, zj])
    env = env_poly2sx(x, f.rnl_envelope[zi, zj])
    return env[:, None] * poly_recursion(x, f.polys_A, f.polys_B, f.polys_C)


def tensor_radial(f, r, zi, zj, one=radial_one):
    """R_nl (E, n_rnl) at distances r (E,) for species index pairs zi, zj: the envelope in transformed
    coordinates times the spline, the polynomials, the factorised table with its species embedding, or
    the spherical Bessel basis, by `f.radial_kind` / `f.rnl_basis`.  A radial table in r (`rtab_grid`,
    the lean evaluation form) is not read here.  `one`: the spline / analytic branch (`radial_one`;
    ACEModel passes its method, which a subclass may override)."""
    # many-body envelope is applied in transformed coordinates
    env = env_poly2sx(agnesi_normalized(r, f.rnl_transform[zi, zj]),
                      f.rnl_envelope[zi, zj])
    if f.radial_kind == "analytic" and f.rnl_basis == "sbessel":
        Rnl = jnp.einsum("eq,enq->en", rnl_basis_values(f, r, zi, zj), f.rnl_Wnlq[zi, zj])
    elif f.radial_kind == "spline_factorised":
        # Rnl[e, i] = P[e, n'(i)] * emb[zj[e], k(i)]
        # The spline table is species-independent, so there is no
        # (E, ncoef, n_rnl) gather here at all -- that gather is what makes
        # many-element models memory-bandwidth bound.
        x = agnesi_normalized(r, f.rnl_transform[zi, zj])
        x0, h, nsp = f.rnl_grid
        P = jax.vmap(lambda xx: spline_eval(xx, f.rnl_coefs_single,
                                            x0, h, nsp))(x)          # (E, n1)
        Rnl = (P[:, f.rnl_emb_nidx]
               * f.rnl_embedding[zj][:, f.rnl_emb_kidx]) * env[:, None]
    else:
        Rnl = one(r, zi, zj, f.radial_kind, f.rnl_transform,
                  f.rnl_coefs, f.rnl_grid, f.rnl_Wnlq,
                  (f.polys_A, f.polys_B, f.polys_C), env)
    return Rnl


class TensorRadial(eqx.Module):
    """The tensor radial of an ACE basis without its model: the fields `tensor_radial` reads, under
    ACEModel's names (categorical species, or an element embedding: the "spline_factorised" kind).
    `TensorRadial.of(model)` takes them from a full model; calling it gives R_nl (E, n_rnl)."""
    rnl_transform: jax.Array
    rnl_envelope: jax.Array
    pair_envelope: jax.Array                         # [..., 0]: the pair cutoffs (sbessel; `rcut`)
    rnl_coefs: jax.Array
    rnl_Wnlq: jax.Array
    polys_A: jax.Array
    polys_B: jax.Array
    polys_C: jax.Array
    rnl_coefs_single: jax.Array = None
    rnl_embedding: jax.Array = None
    rnl_emb_nidx: jax.Array = None
    rnl_emb_kidx: jax.Array = None
    radial_kind: str = eqx.field(static=True, default="spline")
    rnl_basis: str = eqx.field(static=True, default="poly")
    rnl_grid: tuple = eqx.field(static=True, default=())

    @classmethod
    def of(cls, model):
        return cls(**{k: getattr(model, k) for k in cls.__dataclass_fields__})

    @property
    def n_rnl(self):
        return int(self.rnl_emb_nidx.shape[0] if self.radial_kind == "spline_factorised"
                   else self.rnl_coefs.shape[-1] if self.radial_kind == "spline" else self.rnl_Wnlq.shape[-2])

    def rcut(self):
        """The largest pair cutoff (where every radial vanishes; padded edges are parked there)."""
        return jnp.max(self.pair_envelope[..., 0])

    def __call__(self, r, zi, zj):
        return tensor_radial(self, r, zi, zj)


def cubic_bspline_coefs(y, end_d2=None):
    """Interpolations.jl `cubic_spline_interpolation` coefficients on a uniform
    grid: BSpline(Cubic(Line(OnGrid()))).  y (n, m) nodal values -> (n+2, m)
    coefficients (one pad each side): interior rows (c[i-1] + 4 c[i] + c[i+1])/6
    = y[i], boundary rows c0 - 2 c1 + c2 = 0 (y'' = 0 at the end knots).

    end_d2 = (lo, hi), each (m,): prescribe h^2 y'' at the two end knots
    instead (clamped second derivative).  Line(OnGrid()) is then the lo = hi = 0
    case.  Interpolating a smooth f with its true end curvature makes the error
    O(h^4) up to the ends, where y'' = 0 leaves an O(h^2) boundary layer
    (`eval.splinify.to_spline`).  That path is a banded (2, 2) solve, O(n), so
    fine grids are cheap.  end_d2=None keeps the original dense solve, so the authored and
    Julia-matching tables stay bit-for-bit what they were."""
    from scipy.linalg import solve_banded
    y = np.asarray(y, dtype=np.float64)
    squeeze = y.ndim == 1
    y = y[:, None] if squeeze else y
    n = y.shape[0]
    if end_d2 is None:
        M = np.zeros((n + 2, n + 2))
        M[0, :3] = (1.0, -2.0, 1.0)
        M[-1, -3:] = (1.0, -2.0, 1.0)
        i = np.arange(1, n + 1)
        M[i, i - 1] = 1.0 / 6.0; M[i, i] = 2.0 / 3.0; M[i, i + 1] = 1.0 / 6.0
        rhs = np.zeros((n + 2, y.shape[1])); rhs[1:-1] = y
        c = np.linalg.solve(M, rhs)
        return c[:, 0] if squeeze else c
    ab = np.zeros((5, n + 2))                    # ab[2 + i - j, j] = M[i, j]
    ab[2, 1:-1] = 2.0 / 3.0
    ab[1, 2:] = 1.0 / 6.0                        # M[i, i+1], rows 1..n
    ab[3, :-2] = 1.0 / 6.0                       # M[i, i-1], rows 1..n
    ab[2, 0], ab[1, 1], ab[0, 2] = 1.0, -2.0, 1.0            # row 0: c0 - 2 c1 + c2
    ab[4, -3], ab[3, -2], ab[2, -1] = 1.0, -2.0, 1.0         # row n+1: c[n-1] - 2 c[n] + c[n+1]
    rhs = np.zeros((n + 2, y.shape[1])); rhs[1:-1] = y
    rhs[0], rhs[-1] = end_d2
    c = solve_banded((2, 2), ab, rhs)
    return c[:, 0] if squeeze else c
