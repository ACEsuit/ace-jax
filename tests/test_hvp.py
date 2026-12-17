"""Hessian-vector products in the positions (`batch.hvp_fn`, `BatchNeighbours.hvp_fn`) and the float32
model they can be taken through (`ACECalculator.hvp_model("mixed")`).

H w is jax.jvp of jax.grad of the batched energy, so the float64 one is exact; it is checked against a
central difference of forces and for symmetry.  "mixed" evaluates the model in float32 on float64 edge
vectors.  That needs the radial as a table held as a cubic per interval (`radial.spline_poly`): the second
derivative of `spline_local`'s form is a second difference of float32 numbers, with noise ~eps |S'| / h
that grows with the grid.
"""
import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from ace_jax.batch import BatchCalculator
from ace_jax.calc.point import ACECalculator
from ace_jax.eval import load
from ace_jax.eval.model import lean
from ace_jax.eval.radial import spline_eval, spline_local, spline_poly
from test_batch_md import MODEL, structures
from test_lean import _efv, _structure


def _table(n, F=3):
    """B-spline coefficients (n + 2, F) of smooth columns on x in [-1, 1], and the grid."""
    x = np.linspace(-1.0 - 2.0 / n, 1.0 + 2.0 / n, n + 2)
    return np.stack([np.sin(3 * x + k) for k in range(F)], -1), (-1.0, 2.0 / n, n)


def _d2(c, grid, xs, poly=False):
    f = lambda x: spline_eval(x, c, *grid, poly=poly)
    return np.asarray(jax.vmap(jax.jacfwd(jax.jacfwd(f)))(xs), np.float64)


def test_poly_form_is_the_spline_in_float64():
    c, grid = _table(512)
    c = jnp.asarray(c)
    xs = jnp.linspace(-0.999, 0.999, 3001)
    ev = lambda cc, poly, d: np.asarray(jax.vmap(d(lambda x: spline_eval(x, cc, *grid, poly=poly)))(xs))
    for d, tol in ((lambda f: f, 1e-14), (jax.jacfwd, 1e-12), (lambda f: jax.jacfwd(jax.jacfwd(f)), 1e-10)):
        ref, got = ev(c, False, d), ev(spline_poly(c), True, d)
        err = np.abs(got - ref).max() / np.abs(ref).max()
        print(f"\n  relative difference {err:.1e} (tolerance {tol:.0e})")
        assert err <= tol              # observed 2e-16, 4e-14, 1e-11: the differences' rounding over h, h^2


def test_float32_second_derivative_does_not_grow_with_the_grid():
    """S'' in float32: `spline_local`'s form ~eps |S'| / h, the cubic per interval ~eps |S''|."""
    out = {}
    for n in (1024, 8192):
        c, grid = _table(n)
        xs = jnp.linspace(-0.999, 0.999, 3001)
        ref = _d2(jnp.asarray(c), grid, xs)
        xs32 = xs.astype(jnp.float32)
        local = _d2(spline_local(jnp.asarray(c)).astype(jnp.float32), grid, xs32)
        poly = _d2(spline_poly(jnp.asarray(c)).astype(jnp.float32), grid, xs32, poly=True)
        out[n] = [np.abs(a - ref).max() / np.abs(ref).max() for a in (local, poly)]
        print(f"\n  n {n}: S'' error / max|S''|  local {out[n][0]:.1e}  poly {out[n][1]:.1e}")
    # observed (local, poly): 1024 (5.5e-5, 3.0e-7), 8192 (4.0e-4, 3.0e-7)
    assert out[8192][0] > 5 * out[1024][0]
    assert all(e[1] <= 2e-6 for e in out.values())


def test_model_with_poly_table_is_the_tabulated_model():
    model, meta, _ = load(MODEL)
    tab = lean(model, radial_table=True)
    pol = tab.spline_poly()
    assert pol.rtab_poly and pol.rtab_coefs.ndim == 5 and pol.spline_poly() is pol
    assert not pol.without_radial_table().rtab_poly
    at = _structure(meta)
    for a, b in zip(_efv(tab, meta, at, "dense"), _efv(pol, meta, at, "dense")):
        assert np.abs(a - b).max() <= 1e-12 * max(np.abs(a).max(), 1.0)
    with pytest.raises(ValueError, match="radial table"):
        lean(model).spline_poly()
    from ace_jax.eval import ffi
    with pytest.raises(ValueError, match="spline_poly"):
        ffi.kernel_inputs(pol)


def _setup(**kw):
    ats = structures()
    bc = BatchCalculator(MODEL, **kw)
    nb = bc.neighbour_lists(ats, skin=1.0)
    nl = nb.allocate()
    rng = np.random.default_rng(0)
    w = jnp.asarray(np.where(np.asarray(nb.live)[..., None], rng.standard_normal(nb.positions.shape), 0.0))
    return bc, nb, nl, w


def _grad(energy, nl):
    return jax.jit(lambda R: jax.vmap(jax.grad(lambda r, n: energy(r, neighbor=n)))(R, nl))


def _hvp(f, nl):
    return jax.jit(lambda R, w: jax.vmap(f)(R, w, nl))


def _rel(a, b):
    """Per structure: |a - b| / |b| (Frobenius)."""
    a, b = np.asarray(a), np.asarray(b)
    return np.linalg.norm((a - b).reshape(len(a), -1), axis=1) / np.linalg.norm(b.reshape(len(b), -1), axis=1)


def test_hvp_float64_is_the_derivative_of_the_gradient():
    bc, nb, nl, w = _setup()
    R = nb.positions
    hvp = _hvp(nb.hvp_fn(nl, precision="float64"), nl)
    Hw = hvp(R, w)
    assert Hw.dtype == jnp.float64 and Hw.shape == R.shape
    assert np.all(np.asarray(Hw)[~np.asarray(nb.live)] == 0)           # padding atoms: no row
    G = _grad(nb.energy_fn(nl), nl)
    # a difference of gradients, for comparison, needs its step chosen: at 1e-4 it is within 3e-7 on four
    # of these cells and 2.5e-4 on the slab (H jumps where a pair crosses the cutoff: the envelopes are C1)
    h = 1e-5
    fd = (G(R + h * w) - G(R - h * w)) / (2 * h)
    err = _rel(Hw, fd)
    print(f"\n  H w against a central difference of gradients, per structure: {err}")
    assert err.max() <= 2e-8                                           # observed 2e-10 to 2.3e-9 (rounding / h)
    w2 = jnp.roll(w, 1, axis=1) * jnp.asarray(nb.live)[..., None]
    a, b = (w2 * Hw).sum((1, 2)), (w * hvp(R, w2)).sum((1, 2))         # H is symmetric
    assert np.abs(np.asarray(a - b)).max() <= 1e-10 * np.abs(np.asarray(a)).max()
    # the same through BatchCalculator.hvp_fn (every list slot, one block), in blocks, and linear in w
    for f in (bc.hvp_fn(precision="float64"), nb.hvp_fn(nl, chunk=4, precision="float64")):
        assert _rel(_hvp(f, nl)(R, w), Hw).max() <= 1e-11
    assert _rel(hvp(R, -2.0 * w), -2.0 * Hw).max() <= 1e-12


def test_hvp_mixed_against_float64():
    """The float32 model on float64 edge vectors: float64 in and out; H w and the gradient of the same
    energy within 1e-5 of float64 on this model (float32 rounding, which a readout with cancelling terms
    amplifies: observed 0.7e-6 to 1.9e-6 and 0.5e-6 to 1.7e-6, CPU and GPU).  With the table in
    `spline_local`'s form, what `with_dtype` gives a float32 model otherwise, H w is 20 times further off
    (2.8e-5 to 2.4e-4)."""
    bc, nb, nl, w = _setup()
    R = nb.positions
    ref = _hvp(nb.hvp_fn(nl, precision="float64"), nl)(R, w)
    Hw = _hvp(nb.hvp_fn(nl), nl)(R, w)                                          # precision="mixed"
    assert Hw.dtype == jnp.float64
    assert np.all(np.asarray(Hw)[~np.asarray(nb.live)] == 0)
    err = _rel(Hw, ref)
    print(f"\n  mixed H w against float64, per structure: {err}")
    assert err.max() <= 1e-5
    e32 = nb.energy_fn(nl, precision="mixed")
    e64 = nb.energy_fn(nl)
    E = jax.jit(jax.vmap(lambda r, n: e32(r, neighbor=n)))(R, nl)
    E64 = jax.jit(jax.vmap(lambda r, n: e64(r, neighbor=n)))(R, nl)
    assert E.dtype == jnp.float64
    dE = np.abs(np.asarray(E - E64)) / np.asarray(nb.live).sum(1)
    print(f"  mixed energy against float64, eV/atom: {dE}")
    assert dE.max() <= 5e-5                                            # observed 0.3e-6 to 8.3e-6
    gerr = _rel(_grad(e32, nl)(R), _grad(e64, nl)(R))
    print(f"  mixed gradient against float64, per structure: {gerr}")
    assert gerr.max() <= 1e-5
    from ace_jax import batch
    from ace_jax.eval.model import with_radial_table
    local = bc.calc._jax_form(with_radial_table(lean(bc.model), True)[0], jnp.float32)   # no spline_poly
    f = batch.hvp_fn(batch.energy_fn(local, nb.cutoff, edge_dtype=np.float32))
    lerr = _rel(_hvp(f, nl)(R, w), ref)
    print(f"  the same with the table in spline_local's form: {lerr}")
    assert lerr.max() >= 5 * err.max()
    m = bc.calc.hvp_model("mixed")
    assert m.E0.dtype == jnp.float32 and m.rtab_poly and bc.calc.hvp_model("mixed") is m
    assert bc.calc.hvp_info("mixed")["tol_met"] and bc.calc.hvp_info("float64") is None
    assert bc.calc.hvp_model("float64") is bc.eval_model


def test_hvp_in_a_compiled_loop_beside_the_kernel():
    """A calculator on the kernel (first derivatives only) gives H w through the JAX model, inside
    lax.scan: the tangent of a few steepest-descent steps, d(R_n)/d(R_0) w, against a difference."""
    import os
    import shutil

    from ace_jax.eval import ffi as kernel
    if (shutil.which("c++") if jax.default_backend() == "cpu" else kernel.cuda_compiler()) is None:
        (pytest.fail if os.environ.get("ACEJAX_REQUIRE_OPTIONAL") else pytest.skip)("no compiler for the kernel")
    bc, nb, nl, w = _setup(ffi=True)
    assert bc.ffi is not None
    energy = nb.energy_fn(nl)
    grad = lambda R: jax.vmap(jax.grad(lambda r, n: energy(r, neighbor=n)))(R, nl)
    a, steps = 1e-3, 5

    @jax.jit
    def flow(R):
        return jax.lax.scan(lambda R, _: (R - a * grad(R), R), R, None, length=steps)

    def tangent(precision):
        hvp = jax.vmap(nb.hvp_fn(nl, precision=precision))
        return jax.jit(lambda Rs, w: jax.lax.scan(lambda w, R: (w - a * hvp(R, w, nl), None), w, Rs)[0])

    R = nb.positions
    _, Rs = flow(R)
    h = 1e-5
    fd = (flow(R + h * w)[0] - flow(R - h * w)[0]) / (2 * h)
    t64, t32 = tangent("float64")(Rs, w), tangent("mixed")(Rs, w)
    err, err32 = _rel(t64, fd), _rel(t32, t64)
    print(f"\n  float64 tangent of {steps} steps against a difference of flows: {err}\n  mixed against it: {err32}")
    # observed 3e-8 to 6e-8, the slab 1.3e-6: the reference's limit (the kernel's flow reads a radial table,
    # the float64 model here the analytic radial; on the slab a pair crosses the cutoff within the step)
    assert err.max() <= 1e-5
    assert err32.max() <= 1e-6                                         # observed 2e-8 to 1.3e-7: steps * a * |H| * 1e-6


def test_hvp_refusals():
    with pytest.raises(ValueError, match="precision is one of"):
        BatchCalculator(MODEL).hvp_fn(precision="float32")
    with pytest.raises(ValueError, match="float64 calculator"):
        BatchCalculator(MODEL, dtype=np.float32).hvp_fn()
    with pytest.raises(ValueError, match="float64 calculator"):
        ACECalculator(MODEL, dtype=np.float32).hvp_model("float64")
