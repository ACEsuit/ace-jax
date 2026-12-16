"""ASE calculator: energies, forces, stress and site descriptors.

Builds the neighbour list with matscipy-neighbours, evaluates the edge-vector
core, and returns energy, forces and stress.  Nothing here knows about cells
beyond handing them to the neighbour list -- the strain derivative acts on edge
vectors, so the same code path serves LAMMPS, where there is no cell at all.
"""

import math
import os

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

from ..eval.edge_model import calibrate_edge_a
from ..eval.product import LAYOUTS, check_edge_a_kind, with_edge_a_kind
from ..eval.model import highest_precision
from ..eval.model import lean as lean_form
from ..eval.model import splining, with_radial_table
from ..eval.splinify import AUTO
from ..eval.nlist import backend as nlist_backend
from ..eval.nlist import dense_from_sparse, dense_graph, have_matscipy_neighbours, sparse_graph
from . import skin as skin_list

ENERGY_REFERENCES = ("absolute", "E0")
HVP_PRECISIONS = ("mixed", "float64")      # `ACECalculator.hvp_model`
from .skin import round_k as _round_k

# Below this many edges "auto" keeps the gather form: compile time dominates and
# the forms differ little.  Above it, the adjoint of the gather (an atomic
# scatter) and the one-hot matmul trade places by backend and dtype -- on an
# A4500 the matmul is 3x faster for f32 forces and 1.7x slower for f64.
AUTO_MIN_EDGES = 20_000

# layout="auto": the dense (n, K) layout -- A per node by a batched outer product,
# 3-13x faster forces on A4500/A100/H100 -- when the neighbour padding is
# efficient (edges / (n * K) >= MIN_DENSE_FILL); otherwise the sparse edge list.
# Memory is not a criterion: the dense model runs in blocks of `default_chunk()` rows,
# so its peak is bounded per block.  (dense_budget_bytes is for export_lammps,
# whose layout="auto" sizes one bundle block against it.)
MIN_DENSE_FILL = 0.5
DENSE_BUDGET_FRACTION = 0.5
CPU_DENSE_BUDGET_BYTES = 4 * 2**30


def _edge_bucket(n_edges, floor=64):
    """Sparse edge-list length: the next power of two (at least `floor`), so the
    compiled shape changes only when the edge count crosses a doubling."""
    return max(floor, 1 << max(0, int(n_edges) - 1).bit_length())


def device_memory_bytes():
    """Bytes XLA may allocate on this process's first device (its `bytes_limit`),
    or None where the backend reports none (CPU)."""
    import jax
    stats = jax.devices()[0].memory_stats() or {}
    return stats.get("bytes_limit")


def dense_budget_bytes():
    """Bytes the dense layout may use: a fraction of the accelerator's limit, or
    CPU_DENSE_BUDGET_BYTES where the backend reports none."""
    limit = device_memory_bytes()
    return DENSE_BUDGET_FRACTION * limit if limit else CPU_DENSE_BUDGET_BYTES


POSTERIOR_PROPS = ("forces_std", "forces_cov", "forces_q", "forces_q_mahal", "forces_group",
                   "forces_support")       # uq.force.PROPS (not imported here: ase-free import path)


def _kernel_runs(attrs):
    """`eval.ffi.describe` of a KernelModel's attributes: the kernel's product-basis form and radial."""
    from ..eval import ffi as kernel
    return kernel.describe(attrs)


class ACECalculator(Calculator):
    implemented_properties = ["energy", "free_energy", "forces", "stress",
                              "site_descriptors", *POSTERIOR_PROPS]

    def __init__(self, model, meta=None, cutoff=None, dtype=None, edge_a_kind="auto",
                 layout="auto", skin=1.0, lean=True, spline_tol=AUTO,
                 spline_intervals=None, radial_table=None, aa_dag="auto", posterior=None,
                 forces_std_every_call=False, energy_reference="absolute", shape_path="rows",
                 shape_tau=1.0, shape_rank=None, ffi=False, ffi_threads=0, ffi_precision="float64",
                 **kw):
        """`ACECalculator("si_fitted.npz")` is the intended form: cutoff,
        species and dtype all come from the file.  A pre-loaded (model, meta)
        pair is still accepted, which is what the validation tests use.

        `edge_a_kind` picks the A-basis form (see `EdgeSiteModel.edge_a`):
        "gather", "matmul", or "auto" (default), which calibrates both on the
        actual neighbour list once per power-of-two edge-count bucket and keeps
        the faster, using the gather below `AUTO_MIN_EDGES` edges.  It does not
        apply to a pool-first model (PACE, `uses_edge_a` False), which is used
        as given and reports `last_edge_a_kind` None.

        `layout` picks the neighbour layout: "sparse" (edge list), "dense" (padded
        (n, K) per-node blocks; A by a batched outer product), or "auto" (default):
        dense when the padding is efficient (see MIN_DENSE_FILL), else sparse.
        `edge_a_kind` applies to the sparse layout.

        `skin` (A, default 1.0) is the Verlet skin of the dense layout (see
        `calc.skin`): the neighbour list is built for cutoff + skin and reused,
        one compiled step per call, until an atom has moved skin / 2 or the
        cell, pbc or species change.  skin=0 rebuilds the list every call.
        `last_timing["rebuilds"]` counts the calls that built a neighbour list,
        and `last_timing["nlist_s"]` is this call's build time (0 on reuse).

        `lean` (default True) evaluates energies, forces and stress with
        `ace_jax.eval.model.lean(model)`: exact to roundoff, with the per-edge
        work the energy never reads removed (docs/dev/ace-vs-pace-gap.md).
        spline_tol="auto" (default) first splines a learned analytic tensor
        radial (`radial_learned`, set by the radial learner) at 1e-10
        (`to_spline`).  That is not roundoff: energies agree with lean=False to
        up to ~1e-9 relative and forces to up to ~2.3e-8 of max|F| on the
        benchmark models (docs/dev/learned-radial-splining.md).  Other analytic
        models -- ACEpotentials `ace_model` exports, built bases -- stay
        exact; a float spline_tol (e.g. 1e-10) opts them in, None never
        splines.  spline_intervals pins the grid.  `calc.splined` (and `last_timing["spline_tol"]`) says
        what was splined, None when nothing was.  The spline is cached on the
        radial's content, and its grid is bucketed, so radial swaps usually
        keep the compiled step.  It is
        `eval_model`; `model` stays the model as given, and descriptors use it.
        A PACE or unfolded model is evaluated as given either way.  Setting
        `calc.model` recomputes the lean form on the host (a device-to-host copy
        of the model's arrays): negligible for MD, but a per-step cost if the
        model is swapped every step.

        `radial_table` (None, the default: off; True: sized to a 1e-9 value
        error, from 4000 intervals up; a float: that tolerance; an int: that
        many intervals) tabulates the evaluation model's radial stage in r
        (`eval.model.with_radial_table`, after `lean`; ACE: R_nl with its
        transform and envelope, and the pair radial; PACE: g_k), one cubic
        B-spline per species pair on [0.5 A, rcut], exactly zero beyond each
        pair's cutoff.  A CPU speed-up (1.1-1.4x on one core), and an
        approximation: with True energies agree to ~1e-11 relative and forces
        to ~1e-8 of max|F| (tests/test_radial_table.py).  Applies with
        lean=False too (to the model as given).  `calc.radial_table` is the
        table's info (n_intervals, r_min, r_max, max_rel_err,
        max_rel_deriv_err), None when off; `last_timing["radial_table"]` its
        n_intervals.  Cached on the radial's content, so a readout-only
        `calc.model` swap does not rebuild it.

        `aa_dag` ("auto", the default; None: the chain form; "greedy" or "prefix")
        evaluates the product basis as a DAG of one multiply per monomial
        (`eval.aa_dag.with_aa_dag`, applied to the evaluation model last).  Exact
        to roundoff; "prefix" keeps every AA monomial bitwise.  "auto" takes
        "greedy" from `eval.aa_dag.AUTO_MIN_CHAIN_MUL` chain-form multiplies per
        site, where it is faster on CPU and GPU, and the chain form below (a tie;
        bitwise as before).  `calc.aa_dag` is the mode used.  ("cueq", NVIDIA
        cuequivariance, was removed: on a CUDA GPU, ffi=True is faster.)

        `ffi` (False, the default: the JAX model; True; "auto"; a library path) evaluates energies,
        forces and stress with the kernel of `eval.ffi` (its `AceEdges` entry point, `KernelModel`) in
        place of the JAX evaluation model: the C++ kernel on the CPU backend, the CUDA one
        (`AceEdgesGpu`) on a CUDA GPU.  Same neighbour lists (the dense layout, the skin list), with
        forces and the virial assembled by JAX from the kernel's dE/drij.  It needs lean=True, a linear
        ACEModel (categorical or species embedding) and float64 (float32 too on a GPU), and turns the
        radial table on (radial_table=None -> True; energies ~1e-12 relative, forces ~1.5e-8 of
        max|F|).  The kernel is compiled on first use (`eval.ffi.library`: a C++17 compiler, or nvcc --
        a toolkit's, or the `cuda13` extra's -- on a GPU; cached).  True raises ValueError (or `eval.ffi.FFIUnavailable`)
        when it cannot run; "auto" then keeps the JAX model and `calc.ffi_reason` says why.  `calc.ffi`
        is {"library", "threads", "platform"}, None when off.  On the CPU, rows run in parallel on XLA's
        intra-op thread pool; `ffi_threads` > 0 caps the threads.  `ffi_precision="mixed"` (off by
        default; a float64 model) runs the kernel's product basis in float32 and the rest in float64
        (`eval.ffi.kernel_inputs`): faster for large models (o4d20: 1.6x on a CPU), forces within
        ~1e-5 eV/A, but the energy carries ~0.1 meV of noise in 200 atoms, so relax with an optimiser
        that uses forces only (FIRE, ODE12r), not an energy line search.  The
        kernel differentiates in positions only: derivatives in the model's parameters, or second
        derivatives, need the JAX model (ffi=False; `calc.model` and `eval_model` there).

        `posterior` (a `posterior.npz` from `fit --uq ard`, with `model` the matching
        `model.npz` FILE) adds the per-atom force uncertainty.  For a revision-2 (schema-3)
        posterior, each atom has a 3x3 shape V -- the centred delete-one-cluster (PRESS)
        jackknife covariance of its force (`--ard-variance kappa`: phi A^-1 phi^T) -- and a
        Mondrian group g that selects the calibrated scales: `forces_std` = lam_rms[g] sqrt(tr V),
        (N,); `forces_cov` = lam_rms[g]^2 V, (N, 3, 3); `forces_q`, the conformal radius at the
        fit's coverage (q[g] sqrt(tr V / 3) iso, the ellipsoid's largest semi-axis aniso);
        `forces_q_mahal` = q[g] (aniso); `forces_group` = g; and `forces_support` (on request).
        Schema-1/2 posteriors serve only the scalar `forces_std` (kappa times the epistemic std,
        or lambda times an uncentred configuration-clustered sandwich std).  Energy and stress
        carry no uncertainty.  By default the uncertainty is computed only when requested
        (`calc.get_property("forces_std", atoms)` or any of the above, which reuses the cached
        E/F/stress): a design-row rebuild plus an L^2 solve per step is not a silent MD cost.
        `forces_std_every_call=True` adds it to every calculation.  posterior= requires
        `jax.config.update("jax_enable_x64", True)` (RuntimeError otherwise).

        `shape_path` picks how a schema-3 jackknife shape V is evaluated: "rows" (default) builds the
        whole cell's force design rows (N, 3, L) and contracts them with R; "committee" evaluates the
        forces of the r-output linear ACE with coefficients D^-1 R (`uq.jackknife.committee_shape`),
        equal to roundoff, in memory O(N r) instead of O(N L) and without the edge Jacobian.
        `shape_tau` < 1 truncates R to the smallest rank holding that fraction of its sum sigma^2, and
        `shape_rank` (an int) caps the rank, on either path -- an approximation whose ranking and
        coverage loss against rank is measured in bench/defect_uq; the defaults keep R exact.

        `energy_reference` is "absolute" (default: the model's energy, isolated-atom
        energies E0 included) or "E0": the energy relative to the isolated atoms,
        sum_i (E_i - E0[z_i]).  With "E0" the per-atom constant (~-160 eV for Si) is
        never added to the site energies, so the total of a large cell stays small and
        keeps resolution: an energy-based line search (ASE PreconLBFGS's Armijo test)
        otherwise stops resolving energy decreases once they fall below the ulp of
        |E| ~ 160 eV x N, at fmax ~ 1e-4..1e-5 eV/A on 10^4-10^5 atoms
        (docs/dev/energy-sum-results.md).  Forces and stress are unchanged.
        `results["e0_offset"]` is sum_i E0[z_i] (math.fsum; 0.0 for "absolute"), so the
        absolute energy is `energy + e0_offset`.

        Memory: forces_std builds the force design rows of the WHOLE cell, about N*3*L*8 bytes
        (N atoms padded, L = (n_B + n_pair) * NZ columns) -- 7 GB for N = 100k at L = 3k -- on
        the JAX device, besides the posterior's L^2 factor.  The edge Jacobian is node-chunked
        (`linear_rows_chunked`), the rows themselves are not: size cells to fit them.  The rows come
        from the FULL `model` (never the energy-only `eval_model`), whatever `lean` is."""
        model_path = model
        if posterior is not None:
            import jax
            if not jax.config.jax_enable_x64:
                # A^-1 at cond(S) ~ 1e13 is meaningless in float32; enabling x64 here would silently
                # change every other JAX computation in the process
                raise RuntimeError("posterior= (forces_std) needs float64: call "
                                   "jax.config.update('jax_enable_x64', True) before creating the calculator")
        if edge_a_kind != "auto":
            check_edge_a_kind(edge_a_kind)
        if layout != "auto" and layout not in LAYOUTS:
            raise ValueError(f"layout must be 'auto' or one of {LAYOUTS}, got {layout!r}")
        if not skin >= 0:
            raise ValueError(f"skin must be >= 0, got {skin!r}")
        if energy_reference not in ENERGY_REFERENCES:
            raise ValueError(f"energy_reference must be one of {ENERGY_REFERENCES}, "
                             f"got {energy_reference!r}")
        super().__init__(**kw)
        self._energy_reference = energy_reference   # fixed: the evaluation model is built for it
        import jax
        from ..eval.api import _resolve
        # under x64 the file is read in float64 and only the evaluation model is cast to dtype
        # (the model setter), so lean's splines and tables are computed in float64
        model, meta = _resolve(model, meta, None if jax.config.jax_enable_x64 else dtype)
        self._eval_dtype = dtype              # before the model setter, which casts to it
        self._skin_jit = None                 # (static model part, cutoff, compiled step)
        self._lean = bool(lean)
        self._spline_tol = spline_tol
        self._spline_intervals = spline_intervals
        self._radial_table_opt = radial_table
        from ..eval.aa_dag import check_not_cueq
        check_not_cueq(aa_dag)
        self._aa_dag = aa_dag                 # recursive product basis (`eval.aa_dag`); "auto" picks per model
        if not (ffi is False or ffi is True or ffi == "auto"
                or (isinstance(ffi, (str, os.PathLike)) and os.path.isfile(ffi))):
            raise ValueError(f"ffi must be False, True, 'auto' or the path of a built kernel library, got {ffi!r}")
        from ..eval.ffi import check_precision
        if check_precision(ffi_precision) and ffi is False:
            raise ValueError("ffi_precision='mixed' is the kernel's: pass ffi=True or 'auto'")
        if check_precision(ffi_precision) and dtype is not None and np.dtype(dtype) != np.float64:
            raise ValueError(f"ffi_precision='mixed' is for float64, got dtype={dtype!r}")
        self._ffi_precision = ffi_precision or "float64"
        self._ffi_opt, self._ffi_threads, self._ffi_layout = ffi, int(ffi_threads), layout
        self.model = model                    # (the setter resets what derives from it)
        self.meta = meta
        self.edge_a_kind = edge_a_kind
        self.last_edge_a_kind = None
        self.layout = layout
        self.last_layout = None
        self.cutoff = float(cutoff if cutoff is not None else meta["rcut"])
        self._z2i = {int(z): i for i, z in enumerate(meta["elements"])}
        self.dtype = dtype
        self.last_timing = None
        self._k_hint = None                   # dense row capacity, learnt from the first call
        self._nl_gpu = True                   # build the dense graph on the GPU when possible
        self.skin = skin                      # (the setter drops any skin list)
        self._rebuilds = 0                    # calls that built a neighbour list
        self._lut = skin_list.species_lut(meta["elements"])
        # compiled entry points: run eagerly, a call dispatches thousands of ops
        # one by one (a flat ~0.6 s per call on an A100).  The model is an
        # argument, so each edge_a form is its own cache entry; n_nodes is static.
        import equinox as eqx
        self._efv_dense = eqx.filter_jit(
            lambda m, rij, zi, zj, idx, mask, nz: m.energy_forces_virial_dense(
                rij, zi, zj, idx, mask, nz))
        self._efv_sparse = eqx.filter_jit(
            lambda m, rij, zi, zj, s, r, n, nz, emask: m.energy_forces_virial(
                rij, zi, zj, s, r, n, nz, emask))
        self.uq = None                # the force UQ of posterior= (uq.force.ForceUQ); `posterior` reads it
        self.forces_std_every_call = bool(forces_std_every_call)
        if posterior is not None:
            from ..eval import load as _load_fit_model
            from ..fit.design import ForceDesign
            from ..uq.force import ForceUQ
            if not isinstance(model_path, (str, bytes)) and not hasattr(model_path, "__fspath__"):
                raise ValueError("posterior= needs the model FILE path (the design rows use the fit model)")
            # design rows from the full model as given (calc.model; the lean eval_model is energy-only);
            # a non-float64 dtype would degrade sigma, so the fit model is then re-read in float64
            fit_model = (self.model if dtype is None or np.dtype(dtype) == np.float64
                         else _load_fit_model(model_path)[0])
            self.uq = ForceUQ.load(posterior, ForceDesign(fit_model, meta, model_path), shape_path=shape_path,
                                   shape_tau=shape_tau, shape_rank=shape_rank)

    @property
    def posterior(self):
        """The ARD posterior of posterior= (None without one)."""
        return None if getattr(self, "uq", None) is None else self.uq.posterior

    @property
    def shape_path(self):
        return "rows" if self.uq is None else self.uq.shape_path

    @property
    def energy_reference(self):
        """"absolute" or "E0", fixed at construction (see __init__)."""
        return self._energy_reference

    @property
    def model(self):
        return self._model

    @model.setter
    def model(self, model):
        """A new model takes effect on the next call: what was derived from the
        old one (its edge_a forms, the skin list and the step bound to its
        weights) is dropped.  The compiled step is kept while the structure
        (the static part) is unchanged, so new weights do not retrace.  ASE's
        cached results are cleared too, as they are for a parameter change.

        Refused when a posterior is attached: the posterior, its design-row model and the device
        factors belong to the model FILE given at construction, so forces_std would silently
        describe the old model.  Build a new ACECalculator(model, posterior=...) instead."""
        if hasattr(self, "_model") and getattr(self, "posterior", None) is not None:
            raise ValueError("cannot swap calc.model on a calculator with posterior=: forces_std "
                             "would still describe the model it was built with; build a new "
                             "ACECalculator(model_file, posterior=posterior_file) instead")
        # built into locals and assigned at the end: a refused model (e.g. one the kernel cannot evaluate)
        # leaves the calculator exactly as it was
        ffi_lib, ffi_reason = self._ffi_choice(model)
        try:
            eval_model, splined, radial_table, aa_dag_used = self._eval_form(model, ffi_lib)
        except (ValueError, OSError) as e:        # the kernel could not take this model (e.g. lean did not fold it)
            if not ffi_lib or self._ffi_opt != "auto":
                raise
            ffi_lib, ffi_reason = None, str(e)
            eval_model, splined, radial_table, aa_dag_used = self._eval_form(model, None)
        if hasattr(self, "_model"):
            self.reset()
        gpu = "target" in dict(getattr(eval_model, "attrs", ()))   # KernelModel.of(..., gpu=True)
        self._ffi = ({"library": str(ffi_lib), "threads": self._ffi_threads, "platform": "cuda" if gpu else "cpu",
                      "precision": self._ffi_precision, **_kernel_runs(eval_model.attrs)}
                     if ffi_lib else None)
        self._ffi_reason = ffi_reason
        self._model, self._eval_model, self._splined = model, eval_model, splined
        self._radial_table, self._aa_dag_used = radial_table, aa_dag_used
        self._e0 = np.asarray(model.E0, np.float64)
        self._by_kind = {}                    # form -> model in that form
        self._by_bucket = {}                  # edge bucket -> calibrated form
        self._skin_state = None               # the skin list in use (calc.skin.SkinState)
        self._skin_step = None                # f(u, arrays, K), bound to this model's weights
        self._hvp_models = {}                 # precision -> (model, radial table info) of `hvp_model`

    def hvp_model(self, precision="mixed"):
        """The JAX model that second derivatives in the positions are taken through (`batch.hvp_fn`): the
        kernels have none, and on a GPU with slow float64 the float64 JAX model costs a Hessian-vector
        product 2.2 force calls of the kernel.  Needs x64 and a float64 calculator; built once per
        `calc.model`.

        "mixed": the evaluation form in float32, to be given float64 EDGE VECTORS cast to float32
        (`batch.energy_fn(edge_dtype=)`), with the radial as a table in r held as a cubic per interval
        (`radial_table=True` unless the calculator has its own setting; `ACEModel.spline_poly`).  What
        each stage needs was measured on a 3,360-atom silicon slab with a linear ACE on an RTX A4500,
        as the relative error of H w against float64 with only that stage in float32: harmonics 4e-7,
        sums over neighbours 3e-5, product basis 4e-4 to 8e-4, analytic radial 6e-2 to 9e-2.  The radial
        is the one stage that cannot be float32 as it stands: the polynomial recursion in the transformed
        distance loses 1e-6 to 5e-6 of R_nl there, which the readout's cancelling terms amplify.  A table
        in r read in float32 keeps R and R' (`spline_local`) but its R'' only as a cubic per interval.  So
        nothing per edge or per atom is left in float64; float64 are the positions, the edge vectors and
        the table's fit.  ACEModel only.

        "float64": the float64 JAX model, `eval_model` itself without the kernel.

        `hvp_info(precision)` gives the radial table used (None without one)."""
        return self._hvp_form(precision)[0]

    def hvp_info(self, precision="mixed"):
        """The radial table of `hvp_model(precision)`: `splinify.radial_table`'s info, None without one."""
        return self._hvp_form(precision)[1]

    def _hvp_form(self, precision):
        if precision not in HVP_PRECISIONS:
            raise ValueError(f"precision is one of {HVP_PRECISIONS}, got {precision!r}")
        if precision in self._hvp_models:
            return self._hvp_models[precision]
        import jax
        import jax.numpy as jnp
        if not jax.config.jax_enable_x64 or (self._eval_dtype is not None and np.dtype(self._eval_dtype) != np.float64):
            raise ValueError("hvp_model is for a float64 calculator (float64 positions): enable jax_enable_x64 "
                             "and leave dtype at float64")
        mixed = precision == "mixed"
        if not mixed and self._ffi is None:
            out = (self._eval_model, self._radial_table)
        else:
            opt = self._radial_table_opt
            if mixed and (opt is None or opt is False):
                opt = True
            m, info = with_radial_table(lean_form(self._model, self._spline_tol, self._spline_intervals)
                                        if self._lean else self._model, opt)
            if mixed:
                if not hasattr(m, "spline_poly"):
                    raise ValueError(f"hvp_model('mixed') needs an ACEModel, got {type(m).__name__}: use 'float64'")
                m = m.spline_poly()
            out = (self._jax_form(m, jnp.float32 if mixed else None), info)
        self._hvp_models[precision] = out
        return out

    def _jax_form(self, eval_model, dtype):
        """`eval_model` (lean, tabulated) as the JAX model evaluates it: the product basis form of
        `aa_dag`, E0 by the energy reference, then `dtype`."""
        from ..eval.aa_dag import resolve_aa_dag, with_aa_dag
        aa_dag_used = resolve_aa_dag(eval_model, self._aa_dag)
        if aa_dag_used is not None:
            eval_model = with_aa_dag(eval_model, aa_dag_used)
        if self._energy_reference == "E0":
            import equinox as eqx
            import jax.numpy as jnp
            eval_model = eqx.tree_at(lambda m: m.E0, eval_model, jnp.zeros_like(eval_model.E0))
        if dtype is not None:
            from ..eval.api import with_dtype
            eval_model = with_dtype(eval_model, dtype)
        return eval_model

    def _eval_form(self, model, ffi_lib):
        """(eval_model, splined, radial_table, aa_dag) for `model`: lean, splines, the radial table, the
        product basis form, E0 and dtype, then (ffi_lib) the kernel in place of the JAX model."""
        eval_model = (lean_form(model, self._spline_tol, self._spline_intervals) if self._lean else model)
        splined = splining(model, eval_model, self._spline_tol)
        eval_model, radial_table = with_radial_table(
            eval_model, True if ffi_lib and self._radial_table_opt is None else self._radial_table_opt)
        from ..eval.aa_dag import resolve_aa_dag, with_aa_dag
        aa_dag_used = "greedy" if ffi_lib else resolve_aa_dag(eval_model, self._aa_dag)   # the kernel: its own plan
        if aa_dag_used is not None and not ffi_lib:
            eval_model = with_aa_dag(eval_model, aa_dag_used)
        if self._energy_reference == "E0":        # site energies without the isolated atoms
            import equinox as eqx
            import jax.numpy as jnp
            eval_model = eqx.tree_at(lambda m: m.E0, eval_model, jnp.zeros_like(eval_model.E0))
        if self._eval_dtype is not None:         # a float64 model traced with float32 inputs promotes to f64
            from ..eval.api import with_dtype
            eval_model = with_dtype(eval_model, self._eval_dtype)
        if ffi_lib:                               # the kernel in place of the JAX evaluation model
            import jax
            from ..eval import ffi as kernel
            gpu = jax.default_backend() == "gpu"
            (kernel.register_gpu if gpu else kernel.register)(ffi_lib)
            eval_model = kernel.KernelModel.of(eval_model, self._ffi_threads, gpu=gpu,
                                               precision=self._ffi_precision)
        return eval_model, splined, radial_table, aa_dag_used

    def _ffi_choice(self, model):
        """(library, reason) for the `ffi` option on `model`: the compiled kernel's path, or None and why
        "auto" keeps the JAX model.  ffi=True (or a path) raises when the kernel cannot run here."""
        opt = self._ffi_opt
        if opt is False:
            return None, None
        import jax
        from ..eval.model import ACEModel
        f64 = jax.config.jax_enable_x64 and (self._eval_dtype is None or np.dtype(self._eval_dtype) == np.float64)
        backend = jax.default_backend()
        gpu = backend == "gpu" and "cuda" in jax.devices()[0].client.platform_version.lower()   # not ROCm
        why = (f"the JAX backend is {backend!r} (the kernels are for the CPU and CUDA GPUs)"
               if backend != "cpu" and not gpu
               else "not float64 (the CPU kernel is float64: enable jax_enable_x64)" if not (f64 or gpu)
               else "lean=False" if not self._lean
               else "layout='sparse' (the kernel reads the dense layout)" if self._ffi_layout == "sparse"
               else "radial_table switched off" if self._radial_table_opt is not None and not self._radial_table_opt
               else f"{type(model).__name__} is not a linear ACEModel" if not isinstance(model, ACEModel) else None)
        if why:
            if opt == "auto":
                return None, why
            raise ValueError(f"ffi={opt!r}: the {'CUDA' if gpu else 'C++'} kernel cannot run here: {why}")
        if opt is not True and opt != "auto":
            return opt, None                      # a prebuilt library
        from ..eval import ffi as kernel
        try:
            return kernel.library(gpu=gpu), None
        except kernel.FFIUnavailable as e:
            if opt == "auto":
                return None, str(e)
            raise

    @property
    def ffi(self):
        """The kernel in use: {"library", "threads", "platform", "precision", "form", "radial"} ("cpu": the
        C++ kernel; "cuda": the CUDA kernel, where threads does not apply; form "coupled" or "dag" and radial
        "analytic" or "table": `eval.ffi.describe`); None for the JAX model."""
        return self._ffi

    @property
    def ffi_reason(self):
        """Why ffi="auto" kept the JAX model (None otherwise)."""
        return self._ffi_reason

    @property
    def splined(self):
        """What the lean form splined, None when nothing: {"spline_tol",
        "radials", "n_intervals"} (`eval.model.splining`)."""
        return self._splined

    @property
    def aa_dag(self):
        """The product basis form in use: a DAG plan mode ("greedy" / "prefix"), or None for the
        chain form (what `aa_dag="auto"` resolved to on this
        model)."""
        return self._aa_dag_used

    @property
    def radial_table(self):
        """The radial table's info (`splinify.radial_table`), None when off."""
        return self._radial_table

    @property
    def eval_model(self):
        """The model energies, forces and stress are evaluated with: `lean(model)`
        (or `model` itself with lean=False).  Energy only: no descriptors."""
        return self._eval_model

    @property
    def skin(self):
        return self._skin

    @skin.setter
    def skin(self, skin):
        if not skin >= 0:
            raise ValueError(f"skin must be >= 0, got {skin!r}")
        self._skin = float(skin)
        self._skin_state = None               # built for the old skin (or none)

    def _step(self):
        """The skin step bound to the current model's weights, compiled once per
        (model structure, cutoff) and built on first use."""
        if self._skin_step is None:
            import equinox as eqx
            params, static = eqx.partition(self.eval_model, eqx.is_array)
            key = (static, self.cutoff)
            if self._skin_jit is None or not bool(self._skin_jit[:2] == key):
                self._skin_jit = (*key, skin_list.jitted_step(static, self.cutoff))
            f = self._skin_jit[2]
            self._skin_step = lambda u, arrays, K: f(params, u, arrays, K=K)
        return self._skin_step

    def _species_index(self, numbers):
        try:
            return np.array([self._z2i[int(z)] for z in numbers], np.int32)
        except KeyError as e:
            raise ValueError(
                f"element Z={e.args[0]} not in model elements {self.meta['elements']}") from e

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        if (self.posterior is not None and not system_changes and "forces" in self.results
                and set(properties) <= set(POSTERIOR_PROPS)):
            super().calculate(atoms, properties, system_changes)   # E/F/stress cached: posterior only
            self.results.update(self._posterior_quantities(set(properties)))
            return
        super().calculate(atoms, properties, system_changes)
        import jax.numpy as jnp

        pos, cell, pbc = (self.atoms.get_positions(), self.atoms.get_cell().array,
                          self.atoms.get_pbc())
        dtype = np.dtype(self.dtype or jnp.zeros(()).dtype)
        out = None
        if self.skin > 0 and self.layout != "sparse":
            out = self._skin_calculate(pos, cell, pbc, self.atoms.get_atomic_numbers(), dtype)
        if out is None:
            out = self._rebuild_calculate(pos, cell, pbc, dtype)
        E, F, V, timing = out
        self.last_timing = {**timing, "rebuilds": self._rebuilds, "ffi": self._ffi is not None,
                            "spline_tol": self._splined["spline_tol"] if self._splined else None,
                            "radial_table": (self._radial_table["n_intervals"]
                                             if self._radial_table else None)}
        E = float(E)
        self.results["energy"] = E
        self.results["free_energy"] = E
        self.results["e0_offset"] = (
            math.fsum(self._e0[self._species_index(self.atoms.get_atomic_numbers())])
            if self._energy_reference == "E0" else 0.0)
        self.results["forces"] = np.asarray(F)
        vol = abs(float(np.linalg.det(self.atoms.get_cell().array)))   # get_volume raises on a cluster's zero cell
        if vol > 0:
            # ASE stress is -virial/volume, Voigt-ordered
            s = -np.asarray(V) / vol
            self.results["stress"] = np.array(
                [s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]])
        if self.posterior is not None:
            want = {p for p in properties if p in POSTERIOR_PROPS}
            if self.forces_std_every_call:
                want.add("forces_std")
            if want:
                self.results.update(self._posterior_quantities(want))

    def _skin_calculate(self, pos, cell, pbc, numbers, dtype):
        """E, F, V from the skin list (built or reused), or None when
        layout="auto" prefers sparse for this structure."""
        import time

        import jax

        t_nl = 0.0
        st = self._skin_state
        rebuilt = not skin_list.valid(st, pos, cell, pbc, numbers, self.skin)
        if rebuilt:
            st, dt = self._skin_build(pos, cell, pbc, numbers, dtype, st)
            t_nl += dt
        if self.layout == "auto" and self._layout_from(
                len(pos), st.n_edges, max(st.k_max, 1), dtype) == "sparse":
            return None                        # the rebuild path counts this call
        n = len(pos)
        t0 = time.perf_counter()
        u = jax.device_put(st.displacements(pos, dtype))
        E, F, V, drift, overflow, k_max, n_edges = skin_list.unpack(
            self._step()(u, st.arrays, K=st.K), n)
        if drift or overflow:
            # an atom moved skin / 2 (valid() checked in float64; this is the
            # model dtype), or gained neighbours inside the cutoff past K
            t1 = time.perf_counter()
            K_hint = _round_k(k_max + 4) if overflow else st.K
            st, dt = self._skin_build(pos, cell, pbc, numbers, dtype, st, K_hint=K_hint)
            t_nl += dt
            rebuilt = True
            t0 += time.perf_counter() - t1
            u = jax.device_put(st.displacements(pos, dtype))       # zero: the list is new
            E, F, V, drift, overflow, k_max, n_edges = skin_list.unpack(
                self._step()(u, st.arrays, K=st.K), n)
            if drift or overflow:
                raise RuntimeError("skin list invalid straight after a rebuild")
        t_model = time.perf_counter() - t0
        self._rebuilds += rebuilt
        self.last_layout = "dense"
        self.last_n_edges = n_edges
        # nlist_s: skin list builds this call (0 on reuse); model_s: the compiled
        # step, with the displacements' H2D and the packed result's D2H
        return E, F, V, {"nlist_s": t_nl, "model_s": t_model, "nlist_backend": st.backend}

    def _skin_build(self, pos, cell, pbc, numbers, dtype, prev, K_hint=None):
        """A new SkinState (kept on self), reusing the capacities learnt by
        `prev` so the compiled shapes stay put; returns (state, seconds)."""
        import time

        import jax
        t0 = time.perf_counter()
        gpu = jax.default_backend() == "gpu" and self._nl_gpu and have_matscipy_neighbours()
        kw = dict(dtype=dtype, K_hint=max(K_hint or 0, prev.K if prev else 0))
        args = (pos, cell, pbc, numbers, self._lut, self.cutoff, self.skin,
                prev.K_skin if prev else None)
        try:
            st = skin_list.build(*args, device="cuda" if gpu else None, **kw)
        except Exception as e:                          # no CUDA backend in this build
            if not gpu or isinstance(e, ValueError):
                raise
            self._nl_gpu = False
            st = skin_list.build(*args, device=None, **kw)
        jax.block_until_ready(st.arrays)
        self._skin_state = st
        return st, time.perf_counter() - t0

    def _rebuild_calculate(self, pos, cell, pbc, dtype):
        """E, F, V with a neighbour list built for this call (skin=0, sparse)."""
        import time

        import jax
        import jax.numpy as jnp

        self._rebuilds += 1
        t0 = time.perf_counter()
        n = len(pos)
        node_z = jnp.asarray(self._species_index(self.atoms.get_atomic_numbers()))
        dg, g, backend = self._native_dense(pos, cell, pbc, n, dtype), None, "neighbour_matrix"
        if dg is None:                                  # sparse list (also learns K)
            g = sparse_graph(pos, cell, pbc, self.cutoff)
            backend = nlist_backend()
            layout = self._layout_for(g, dtype)
            if layout == "dense":
                counts = np.bincount(np.asarray(g.senders), minlength=n)
                self._k_hint = _round_k(int(counts.max(initial=0)))
                dg = dense_from_sparse(g, self.cutoff, max_neighbours=self._k_hint)
        layout = "dense" if dg is not None else "sparse"
        self.last_layout = layout
        if layout == "dense":
            self.last_n_edges = int(np.asarray(dg.count).sum())
            # one dtype whichever builder ran (regroup vs neighbour_matrix): no retrace
            idx = jnp.asarray(dg.idx, dtype=jnp.int32)
            count = jnp.asarray(dg.count, dtype=jnp.int32)
            args = (jnp.asarray(dg.rij, dtype=dtype), jnp.broadcast_to(node_z[:, None], idx.shape),
                    node_z[idx], idx, jnp.arange(idx.shape[1])[None, :] < count[:, None], node_z)
            jax.block_until_ready(args)
            t1 = time.perf_counter()
            with highest_precision():
                E, F, V = jax.block_until_ready(self._efv_dense(self.eval_model, *args))
        else:
            # pad the edge list to a power-of-two bucket: MD changes the edge
            # count every few steps, and each new length was a new compiled shape
            n_e = len(g.senders)
            bucket = _edge_bucket(n_e)
            park = np.array([float(self.eval_model.pad_cutoff()), 0.0, 0.0])
            rij = jnp.asarray(np.concatenate([np.asarray(g.rij), np.tile(park, (bucket - n_e, 1))]),
                              dtype=dtype)
            send = jnp.asarray(np.concatenate([np.asarray(g.senders), np.zeros(bucket - n_e, int)]),
                               dtype=jnp.int32)
            recv = jnp.asarray(np.concatenate([np.asarray(g.receivers), np.zeros(bucket - n_e, int)]),
                               dtype=jnp.int32)
            emask = jnp.arange(bucket) < n_e
            self.last_n_edges = n_e
            model = self._model_for(rij, node_z[send], node_z[recv], send, g.n_nodes, node_z)
            args = (rij, node_z[send], node_z[recv], send, recv)
            jax.block_until_ready(args)
            t1 = time.perf_counter()
            with highest_precision():
                E, F, V = jax.block_until_ready(
                    self._efv_sparse(model, *args, int(g.n_nodes), node_z, emask))
        t2 = time.perf_counter()
        # nlist_s: neighbour list + layout + host->device; model_s: the compiled call
        return E, F, V, {"nlist_s": t1 - t0, "model_s": t2 - t1, "nlist_backend": backend}

    def _posterior_quantities(self, which):
        """Posterior-served per-atom properties as a dict (`uq.force.ForceUQ.quantities`)."""
        return self.uq.quantities(self.atoms, which)

    def support_descriptors(self, atoms):
        """(X, Z) site descriptors and species indices of the live atoms; for `aj calibrate`."""
        return self.uq.support_descriptors(atoms)

    def _native_dense(self, pos, cell, pbc, n, dtype):
        """The dense graph straight from matscipy_neighbours' neighbour_matrix,
        on the GPU when JAX runs there (zero-copy via DLPack), with the K learnt
        by an earlier call.  None when that path does not apply: no
        matscipy_neighbours, sparse layout, K not learnt yet, an atom outgrew K
        (the sparse list then re-learns it), or auto-layout now prefers sparse."""
        if self.layout == "sparse" or not self._k_hint or not have_matscipy_neighbours():
            return None
        import jax
        device = "cuda" if (jax.default_backend() == "gpu" and self._nl_gpu) else None
        try:
            dg = dense_graph(pos, cell, pbc, self.cutoff, self._k_hint, device=device)
        except ValueError:                              # capacity exceeded
            return None
        except Exception:                               # no CUDA backend in this build
            if device is None:
                raise
            self._nl_gpu = False
            return self._native_dense(pos, cell, pbc, n, dtype)
        if self.layout == "auto":
            count = np.asarray(dg.count)
            K = max(int(count.max(initial=0)), 1)
            if self._layout_from(n, int(count.sum()), K, dtype) == "sparse":
                return None
        return dg

    def _layout_for(self, g, dtype):
        """"dense" or "sparse" for this neighbour list (see `layout`)."""
        if self.layout != "auto":
            return self.layout
        n, n_edges = g.n_nodes, len(g.senders)
        K = max(int(np.bincount(np.asarray(g.senders), minlength=n).max(initial=0)), 1)
        return self._layout_from(n, n_edges, K, dtype)

    def _layout_from(self, n, n_edges, K, dtype):
        if self.layout != "auto":
            return self.layout
        if self._ffi is not None:                 # the kernel reads the dense layout
            return "dense"
        return "sparse" if n_edges / (n * K) < MIN_DENSE_FILL else "dense"

    def _in_form(self, kind):
        if kind not in self._by_kind:
            self._by_kind[kind] = with_edge_a_kind(self.eval_model, kind)
        return self._by_kind[kind]

    def _model_for(self, rij, zi, zj, send, n_nodes, node_z):
        """The model in the A-basis form to use for this neighbour list."""
        if not self.eval_model.uses_edge_a:   # pool-first (PACE): the form is inert
            self.last_edge_a_kind = None
            return self.eval_model
        n_edges = int(rij.shape[0])
        if self.edge_a_kind != "auto":
            kind = self.edge_a_kind
        elif n_edges < AUTO_MIN_EDGES:
            kind = "gather"
        else:
            bucket = 1 << max(n_edges - 1, 0).bit_length()
            if bucket not in self._by_bucket:
                with highest_precision():
                    best, _ = calibrate_edge_a(self.eval_model, rij, zi, zj, send, n_nodes,
                                               node_z, reps=3)
                self._by_bucket[bucket] = best.edge_a_kind
                self._by_kind.setdefault(best.edge_a_kind, best)
            kind = self._by_bucket[bucket]
        self.last_edge_a_kind = kind
        return self._in_form(kind)

    def get_site_descriptors(self, atoms=None, domain=None):
        """Per-site descriptors for `atoms`, alongside energy/forces/stress.

        Computed on demand rather than in `calculate`, since a plain energy call
        should not pay for them."""
        from ..eval.api import site_descriptors
        at = atoms if atoms is not None else self.atoms
        return site_descriptors(self.model, at.get_positions(),
                                at.get_atomic_numbers(), at.get_cell().array,
                                at.get_pbc(), meta=self.meta, cutoff=self.cutoff,
                                dtype=self.dtype, domain=domain)
