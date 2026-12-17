# Changelog

## Unreleased

### Changed

- **Credits for the coupled product basis.** The coupled form of the product basis in the C++ and CUDA
  kernels (#182), and many of the GPU methods in them, come from Chuck Witt's linear ACE pair style in
  Symmetrix (`symmetrix/ace`). The README, the Credits page, the kernel sources and `CITATION.cff` now say
  so. The benchmark page now gives the speed of `symmetrix/ace` for linear ACE. It is not released, so it
  is in a note and not in the table.

## 0.8.1 (2026-12-17)

### Added

- **Uncertainty of a reweighted fit (`aj reweight export DIR SET:i --out RUN2 --uq ard`)** (#198). The export runs
  the ARD stage of `aj fit --uq ard` on the iterate's own rows: the virial weights of its `V_<type>` groups
  and its derived rows, at their multipliers. The run's hyperparameters stay fixed (`ard_prior fixed`), so
  the posterior mean is the iterate (checked to 1e-8 in the fit's metric) and the shape factor in
  `posterior.npz` is the jackknife of the reweighted fit, stored in float64 (`aj fit` stores float32, which is
  enough for force uncertainties but not for energy-like predictions). The jackknife clusters are whole configurations
  by default (`--ard-cluster-size`), or `--ard-cluster-by KEY|runs`. Other `--ard-*` options of `aj fit`
  are accepted.

### Fixed

- **The jackknife shape factor of an ARD posterior is exact when there are more clusters than coefficients**
  (#198). `shape_factor` (tau 1, the default) kept only the singular directions that hold all but 1e-12 of the total
  variance. The dropped directions are the ones the data fix best, and predictions lie along them: on a
  real fit the energy-row sigma changed by 2% at the median and up to 40%. It now keeps every column of
  the factor (at most L). `--ard-shape-tau` below 1 still truncates. Posteriors written by `aj fit --uq ard`
  with more jackknife clusters than coefficients change; refit to get the exact shape.

## 0.8.0 (2026-12-17)

### Changed

- **`aj eval` scores a Hamiltonian model without an overlap with the S of the data.** The eigenvalues of
  the model's H and of the reference H are now both from the generalised problem with the reference S,
  when the reference structures have one. Before, both used S = 1, and the band metrics were not those of
  the physical spectrum (bulk gold, default model: 2.19 meV with S = 1, 2.14 meV with the reference S).
  The command prints which overlap it uses, and `--metrics-out` records it. `aj ham calibrate` records it
  too: `HamiltonianCalculator.eigenvalue_half_widths` refuses such a calibration, because the eigenvalues
  of the calculator use S = 1.

- **`aj ham fit` has a larger default bond environment: `--env 5 8 4 6 4` (was `5 6 4 4 4`).** Fits with
  the default options change. With 32 training structures the band error from own Fermi levels decreased
  from 2.15 to 1.41 meV on bulk gold, and from 18.8 to 6.9 meV on bulk aluminium (34 structures, H and S).
  The cost increased: 17.2 against 14.3 ms per atom for the blocks on one CPU core, and 1.5 to 2.2 times
  the fit time. `--env 5 6 4 4 4` gives the basis of 0.7.2. `BondBasis` in Python has no bond environment
  unless given one, and does not change.

- **`--prior evidence`, `loo` and `press`: the limit on the prior is part of the selection.** In 0.7.1
  the fit added the ridge to the prior after the selection, so the coefficients were not those of the
  model that the evidence was calculated for. The selection now has a lower limit on the ratio of the
  noise to the prior scale, such that the prior is at least the ridge on each coefficient. The results
  of such fits change slightly from 0.7.1.

- **Hamiltonian models: block prediction on a GPU is approximately 2.8 times faster.** The features of
  the atoms near a bond are now calculated for 16 atoms at a time on a GPU, not for one atom at a time.
  `HamiltonianPredictor.prepare_device` now builds one neighbour list, at the largest cutoff, and gets the
  other lists from it on the device. For bulk gold (64 atoms, default basis, RTX 4000 Ada, float32) the
  time from the positions to all blocks decreases from 26.5 ms to 9.5 ms. `aj ham predict`, `aj ham bands`
  and the `hamiltonian` property of `HamiltonianCalculator` use this path when JAX runs on a GPU and
  matscipy-neighbours is built with CUDA. The new methods are `HamiltonianPredictor.blocks`,
  `prepare_auto` and `device_lists`. Predictions on a CPU do not change.

- **Hamiltonian eigenvalues on a CPU come from LAPACK on the host.** `HamiltonianPredictor.bands`,
  `block_bands` and the band energy (`band_energy`, `band_energy_fn`, `HamiltonianCalculator`) now
  solve H(k) c = e S(k) c with `potrf`, `hegst` and `heevr` (blocked workspace) through a host
  callback when JAX runs on a CPU. The compiled XLA solve took 4 times as long for eigenvalues at
  2,304 functions on one core. `spectrum_fn` and `bands_fn`, which differentiate the eigenvalues,
  and every GPU path are unchanged.

- The documentation gives the gain of mixed precision with the kernels of 0.7.2: 1.1 to 1.2 times for the
  silicon model o4d20 (1.4 times before 0.7.2, when the product basis used more of the time), and no gain
  from o4d14 down. The kernel row of the five-element alloy table is timed again and did not change.

- **The alloy speed table uses a linear ACE model that ace-jax builds.** The model has polynomial radial
  functions, and the CUDA kernel calculates them with no table. The kernel then costs 0.064 µs/atom-step on an
  A100 for the five-element alloy (0.15 with the model of splined radials that the table used before). The
  CPU row did not change. `bench/scaling/models.py ace-poly` builds the model.
- The alloy speed table has a row for grace-runtime (`pace/runtime`) on the PACE model: 0.27 µs/atom-step on
  an A100 and 0.25 on 128 CPU cores.

### Fixed

- **Hamiltonian models on a GPU: some off-site blocks were wrong for some sizes of structure.** The block
  prediction on a GPU gave some blocks a wrong bond environment when the number of atoms of an element and
  their number of bonds had particular values. The affected blocks were wrong by electron-volts. Predictions on a CPU were correct. The cause was the batched loop over atoms in the compiled
  program. The loop now makes its batches in a different way.

- `HamiltonianCalculator` and `aj eval` now refuse an electron count that does not fit in the orbitals of
  the model. For a model with valence orbitals only, give the valence electrons (`--nelectrons 79:11`).
  Before, the Fermi level was above the last band and the band metrics were wrong, with no message.

### Added

- **Hessian-vector products of the batched energy, in mixed precision (`BatchNeighbours.hvp_fn`).**
  `hvp = nb.hvp_fn(nl)` gives `hvp(R, w, neighbor)` = H w for one structure, where H is the matrix of second
  derivatives of the energy with respect to the positions. The forces change by -H w along w. The function has
  the form of `nb.energy_fn(nl)` and operates in `jax.jit`, `jax.vmap` and `jax.lax.scan`. It is an exact
  derivative (forward over reverse), for tangent and Newton-Krylov methods in place of a finite difference of
  forces. It always uses the JAX model, also for a calculator with `ffi=True`, because the kernels give no
  second derivatives. `precision="mixed"` (the default) calculates the model in float32 and keeps the positions,
  the bond vectors and the result in float64. `precision="float64"` is the reference. For a silicon slab of
  3,360 atoms with a linear ACE model on an RTX A4500, one product uses 16 ms in mixed precision
  and 51 ms in float64 (one float64 force calculation of the CUDA kernel: 23 ms). These times are with
  JAX 0.12.1. With JAX 0.11.2 the mixed product uses 18 ms. The relative error of
  H w is 4e-4 to 7e-4. The error depends on the model: compare the two precisions on your structure. Also new:
  `BatchCalculator.hvp_fn`, `batch.hvp_fn(energy)`, `energy_fn(..., precision=)`,
  `ACECalculator.hvp_model(precision)`, and `ACEModel.spline_poly()`: the radial table as one cubic for each
  interval, the form in which a float32 table keeps the precision of its second derivative. User page:
  `docs/user/howto/batch.md`, 'Hessian-vector products'.
- **Reweight groups of rows of a finished fit (`aj reweight RUN --derived rows.json --plan plan.json`).**
  The command starts from a finished linear `aj fit` run and keeps its hyperparameters. It changes the
  weights of groups of rows by iteratively reweighted least squares: derived-row groups, and the virial
  rows of one config_type (`V_<type>`). Each iteration refits without each validation fold exactly
  (`LeaveClusterOut`): the folds are the runs of the reweighted configurations (`--cluster-by runs` or an
  info key). A guard of other training configurations (`--n-guard`, default 200) stops the weights when
  their held-out E or F error grows too much. A plan file gives the sets, the tolerances, the stopping
  rule and the selection rule. Its sha256 is recorded in `reweight.json`, with the full history of each
  set. `aj reweight export DIR SET:i --out RUN2` writes the model of one iterate.

- **Exact leave-one-cluster-out refits under changing weights (Python).** `fit.linear.refit.LeaveClusterOut`
  gives the full fit and every refit without one cluster when some rows change weight between solves, as
  in iteratively reweighted fits. Rows that do not change are factorised once. A cluster with many rows
  keeps the factor of all the other fixed rows. A small cluster uses a Woodbury update of the full fit.
  Neither route forms or subtracts a Gram matrix, so the refits stay accurate under an ARD prior.
  `fit.jackknife.leave_cluster_out(post, prob, ds, clusters, sig)` builds it for an ARD fit. With no
  changing rows it gives the same refits as `press_scores`.

- **Derived rows: fit energy differences (`aj fit --derived rows.json`).** A derived row is a fixed linear
  combination of training energies, sum_k c_k E_k, fitted as one more energy row with its own weight and a
  group name: defect - bulk differences, formation energies, phase energy differences. The rows enter the
  energy factor of the QR statistics, so the evidence, MAP, posterior, `--uq ard` and its PRESS jackknife
  all see them. A row belongs to one configuration (`"of"`), whose jackknife cluster and ARD hold-out
  subset it follows. Rows whose one-body terms do not cancel are refused unless marked `allow_e0`.
  `derived.json` reports each group's residuals. Linear arm, QR solver, float64 rows, one device. In
  Python: `ace_jax.fit.derived` (`read_rows`, `write_rows`, `knn_reference`, `difference_rows`,
  `intercept_rows`, `derived_design`, `with_derived`), `linear_qr_statistics(derived=)`,
  `press_scores(derived=)`, `Problem.derived`. User page: `docs/user/howto/derived-rows.md`.

- **Jackknife clusters of whole MD runs (`aj fit --uq ard --ard-cluster-by KEY|runs`).** The frames of
  one trajectory are correlated, so leaving out one frame at a time understates how much the fit depends
  on that run. With `--ard-cluster-by KEY`, the configurations that share the value of `info[KEY]` form
  one jackknife cluster; `runs` finds runs from the data (consecutive configurations of one config_type
  and size with the same cell; variable-cell trajectories in blocks of 10 frames). The default, one
  cluster per configuration, does not change. `press_scores`
  now takes clusters whose rows lie in several batches: each is accumulated in the push-through form,
  one L x L matrix per such cluster (`max_span_gib`, default 16, bounds the total; `--ard-press block`
  refuses them). In Python: `row_clusters(..., groups=)`, `detect_runs`, `cluster_labels`
  (`ace_jax.uq.clusters`), `load_configs(group_key=)` and `Config.group`.

- **Electron-density models (`aj density`).** A model that predicts the electron density of a structure
  as the coefficients of auxiliary functions on the atoms. Each coefficient vector is a linear function of
  the site features of the atom, as the on-site blocks of a Hamiltonian model. `aj density fit` fits the
  model to density files, `aj density predict` writes the predicted coefficients, and `aj eval` gives
  the errors of a density model. The default fit minimises the L2 norm of the density error and uses
  the overlap matrix of the auxiliary functions of each training structure. Each prediction is corrected
  to the electron count and gives the count error before the correction. See
  `docs/user/howto/density.md`. In Python: `ace_jax.ham.density`,
  `ace_jax.operators.centred` and `ace_jax.operators.fit.fit_centred`. The interface can change.

- `fit_onsite`, `fit_offsite` and `fit_centred` have `jackknife=True`. The statistics of the fit then contain
  the change of the coefficients when one training structure is left out (`DesignStats.jack`), calculated in
  closed form for the prior of the fit. Before, only `sigma_c="loo"` and `"press"` kept the data for it.

- `OrbitalBasis` can contain the radial functions of its shells (`radials`), and the model file stores
  them. No calculation uses them at this time. Two bases with the same shells are equal.

- `build_site_basis(..., natural_parity=True)` builds only the features of parity $(-1)^L$.

- **`aj ham calibrate` gives calibrated intervals for the eigenvalues of a Hamiltonian model.** The command
  uses structures with reference blocks that the fit did not use. It stores a half-width for each energy
  band and each level (0.68, 0.9 and 0.95 by default) in the model file. `aj eval` then prints the coverage
  of the intervals, and `HamiltonianCalculator.eigenvalue_half_widths` returns the half-widths. The intervals
  are correct only for structures that are similar to the calibration set.

- **`aj ham calibrate` also gives calibrated intervals for the matrix elements.** It stores a half-width for
  each channel, species pair, distance band (`--distance-bands`, 6 by default; on-site blocks apart) and
  pair of shells, and a half-width for the largest element error of a block. `aj eval` prints their
  coverage. `HamiltonianCalculator.block_half_widths` returns them for the blocks of a structure.

- **`--overlap-threshold X` for `aj eval`, `aj ham fit --validation` and `aj ham bands`.** The option removes
  the combinations of orbitals with an overlap eigenvalue below X at a k-point, then calculates the bands.
  It applies to the model and to the reference. A large diffuse basis has such combinations, and an error
  of a few meV in H then moves states by electron-volts into the bands. In Python: `block_bands`,
  `eigvals` and `HamiltonianPredictor.bands` take `overlap_threshold`. The band energy, the forces and
  the stress do not use the option.

- `aj ham fit --noise-floor SIGMA` (`noise=` of `fit_onsite` and `fit_offsite`) sets the smallest noise
  of H that `--prior evidence` can select, in the unit of the data. The difference of H between SCF
  calculations of the same structure is a measured value for it: approximately 1e-7 eV for off-site blocks
  and 3e-6 eV for on-site blocks (FHI-aims, `sc_accuracy_rho 1e-5`, aluminium).

## 0.7.2 (2026-11-21)

**Highlights.** The C++ and CUDA kernels for linear ACE are faster for models of correlation order 4. For
the silicon model o4d20, LAMMPS is 3 times faster on an A100 (0.75 to 0.25 µs/atom-step in float64) and on
128 CPU cores (1.53 to 0.49). On the A100, this model is now the lowest-cost model that reaches the accuracy
target of the silicon benchmark. `aj export --format symmetrix` writes a model for the Symmetrix pair style.

**Upgrading from 0.7.1.** Saved models and the output files are unchanged. No setting is necessary to get
the speed-up in `ACECalculator`, `BatchCalculator` and JAX-MD. Export a LAMMPS bundle again to get the
speed-up in LAMMPS. Energies and forces of the kernels agree with 0.7.1 to roundoff, with one exception:
on a GPU, a model with analytic radials now uses those radials and not a table, so its forces change by
the error of the table (approximately 1e-8 of the largest force). Set `ACEJAX_FFI_RADIAL=table` to get the
table, and `ACEJAX_FFI_FORM=dag` to get the product basis of 0.7.1. The CUDA kernel compiles again on first
use.

### Changed

- **Faster product basis in the C++ and CUDA kernels** (#182). For correlation order 4, the kernels now
  calculate the product basis from coupled pairs of one-particle functions, and no longer from one node for
  each product. The silicon model o4d20 has 68,335 nodes in the old form and 1,879 pair values in the new
  form. The kernels select the form by operation count: the new form from o4d12 on the silicon ladder,
  and the old form for order 3 and for orders above 4. LAMMPS on 128 cores of an EPYC 7742 (4,096 Si
  atoms): o4d20 goes from 1.53 to 0.49 µs/atom-step in float64, and from 1.09 to 0.35 in mixed precision.
  `calc.ffi` and the bundle's `ace_jax.ffi` record the form (`form`) and the radial (`radial`). The coupled
  form comes from Chuck Witt's linear ACE pair style in Symmetrix (`symmetrix/ace`).
- **The CUDA kernel uses analytic radials** (#182). For a model with a polynomial radial basis that is not
  splined (maximum l of 8), the CUDA kernel calculates the radial functions and the harmonics in registers,
  with no radial table. On an A100 with 32,768 Si atoms in LAMMPS, in µs/atom-step, float64 then float32:
  o4d20 goes from 0.75 to 0.25 and from 0.45 to 0.15; o4d16 from 0.19 to 0.11 and from 0.13 to 0.07; o3d8
  from 0.043 to 0.036 and from 0.043 to 0.028. Models with learned (splined) radials keep the table. The
  kernel also does not sort the atoms by species when the model has one species.
- The benchmark page and its cost-accuracy figure show the new timings (`docs/user/benchmarks.md`).

### Added

- **Export to Symmetrix** (#182). `aj export --format symmetrix` and
  `ace_jax.export.symmetrix.export_symmetrix` write a linear ACE model as the JSON file that the
  `symmetrix/ace` pair style of [Symmetrix](https://github.com/wcwitt/symmetrix) reads. ace-jax calls the
  converter of the installed Symmetrix package and has no copy of the format. The command stops with a
  message if the installed Symmetrix has no converter for ace-jax models. See
  `docs/user/howto/lammps.md`.

## 0.7.1 (2026-11-20)

**Highlights.** Two corrections to Hamiltonian models. The features of the atoms near a bond are now
smooth at the bond midpoint, which makes the blocks of a perfect crystal obey its symmetry and decreases
the errors. A prior that `--prior evidence`, `loo` or `press` selects can no longer be weaker than no prior.

**Upgrading from 0.7.0.** A Hamiltonian model file from 0.7.0 loads and gives the same predictions as
before. Fit the model again to get the corrections. Potentials are not affected.

### Fixed

- **Hamiltonian models: the features of the atoms near a bond are smooth at the bond midpoint.** These
  features use spherical harmonics about the midpoint of the bond, and a harmonic with l > 0 has no value
  at the origin. Thus the features changed abruptly when an atom was near the midpoint, and bonds of a
  perfect crystal that are equivalent by symmetry got different blocks (up to 2.5 meV for bulk gold) when
  an atom was exactly at the midpoint. The features now use `rho = sqrt(x^2 + a^2)` for an atom at `x`
  from the midpoint: the radial variable is `rho - a` and the harmonics are regular solid harmonics of
  `x / rho`. The new setting is `BondBasis.env_core` (`a`, 1 Å by default). This also decreases the
  errors: for bulk gold with the default basis and 4 training structures, the band error decreases from
  3.0 meV to 2.1 meV. A model file from 0.7.0 gives the same predictions as before; fit the model again
  to get the correction.
- **`--prior evidence`, `loo` and `press` cannot give a weaker prior than `--prior none`.** For a pair of
  species with few bonds in the training set, the fit can go through the data exactly, and the prior
  that the evidence selected was then many orders of magnitude weaker than the ridge of a fit with no
  prior. Coefficients of 1e13 were the result (Ti-Ti blocks of a Ti-doped half-Heusler), with no message.
  The fit now adds the ridge to the selected prior.
- A fit of a Hamiltonian model on a CPU releases compiled programs also while it assembles the rows of
  large structures (see 0.7.0, "Hamiltonian models of several elements on a CPU").

### Added

- `ace_jax.eval.harmonics.regular_solid_harmonics` gives the solid harmonics as polynomials, with exact
  values and derivatives at the origin.

## 0.7.0 (2026-11-19)

**Highlights.** ace-jax can now fit and use Hamiltonian models: linear ACE models of the Hamiltonian
matrix H and the overlap matrix S of a structure in a basis of atomic orbitals, fitted to DFT matrices in
closed form from a small number of structures. `aj ham fit`, `aj ham predict` and `aj ham bands` are the
commands, and `HamiltonianCalculator` is the ASE calculator. This part is new, and its commands, options
and model file can change in the next releases. The fitting and uncertainty code is in a new package
structure, with no change of behaviour.

**Upgrading from 0.6.0.** Saved potentials and the output files are unchanged, and the results of fits are
bit-identical. The dependency `ace-jax-coupling` is now 0.3.0. Modules that moved in `ace_jax.fit` still
import under their old names, with a `DeprecationWarning`, until 0.8. Hamiltonian models need the new
`ham` extra: `pip install "ace-jax[ham]"`.

### Added

- **Hamiltonian models (`ace_jax.ham`, the `ham` extra).** A model predicts the blocks of H and S between
  the orbitals of each atom and of each pair of atoms. The fit is linear least squares, with no training
  loop.
  - `aj ham fit --data DIR --out model.npz` fits a model to structures with blocks, in the DeepH file
    layout or as ace-jax cache files. `--prior` sets a smoothness prior: a number, `evidence`, `loo` or
    `press`. `--validation DIR` gives the errors of the fitted model.
  - `aj ham predict` writes the H and S blocks of structures in the DeepH layout.
  - `aj ham bands` gives the bands on a high-symmetry path and the density of states, as arrays and as a
    figure, with the bands of the reference if the structure has blocks.
  - `aj eval --model model.npz` gives the errors of a Hamiltonian model: the blocks, the bands at a common
    energy zero and from the Fermi level of each spectrum, the Fermi level, the band energy and the
    density of states (`ace_jax.ham.metrics`).
  - `ace_jax.ham.calculator.HamiltonianCalculator` is an ASE calculator: eigenvalues, Fermi level, H and S
    blocks, and the band energy with its forces and stress. The band energy is not a total energy.
  - Collinear spin is two Hamiltonian channels (`H_up`, `H_dn`). There is no spin-orbit coupling.
  - `docs/user/howto/hamiltonians.md` has the procedure and an example on bulk gold.
- **`ace_jax.operators`**: equivariant block models of operators in a basis of atomic orbitals, which the
  Hamiltonian models use. `fit_onsite` and `fit_offsite` fit them on `ace_jax.fit.linear`;
  `operators.io.save` and `load` write and read one self-contained `.npz` model file.
- **Equivariant couplings.** `ace_jax.basis.coupling.couple_equivariant` gives the coupling of features
  that transform as a vector of angular momentum L (L ≤ 6) of each parity, from `ace-jax-coupling` 0.3.0.
  `ace_jax.basis.cg` has the real Clebsch-Gordan tables.
- **Leave-one-block-out for linear fits.** `ace_jax.fit.linear.loo` gives the residuals of a Bayesian
  linear fit with one block of rows left out, in closed form, for many right-hand sides.
- **A generic linear fit, `ace_jax.fit.linear`.** A row generator gives `(Phi, Y, w)` for each quantity of
  a batch, with one or more right-hand sides `Y`. `stats.qr_statistics` and `stats.gram_statistics` stream
  it into one `Factor` or `Gram` for each quantity (on the host with checkpoints and MPI, or on a device).
  `objective.log_evidence_qr`, `objective.posterior_qr` and `lml_host.HostQREvidence` give the evidence
  and the posterior. `ace_jax.uq.ard.ARDEvidence` and `ace_jax.uq.jackknife.press_scores_rows` take any
  labelled quantities. The energy, force and virial fit uses these functions; its results are bit-identical.
- **`ace_jax.eval.features`** has the `SiteFeatures` protocol for equivariant site features, and `pooled_a`,
  which gives the one-particle basis of a linear ACE from a radial and index arrays.
  `ace_jax.eval.radial.TensorRadial` is the tensor radial of a model without the model.
- **`ace_jax.uq.force.ForceUQ`** gives the force uncertainty of a posterior for one structure. It takes the
  design rows of the model from an object such as `ace_jax.fit.design.ForceDesign`.
  `ACECalculator(posterior=...)` uses it (`calc.uq`); the results are the same.

### Changed

- **`ace_jax.fit` is split by role, and uncertainty quantification is `ace_jax.uq`.** No behaviour changes.
  `ace_jax.fit.linear` and `ace_jax.uq` are generic: they take rows of any quantities and know no model.
  `ace_jax.fit.{stats, objective, solve, ard, jackknife}` keep their names and are the energy, force and
  virial fit on top of them. Modules that moved still import under the old name, with a
  `DeprecationWarning`, until 0.8; names with a leading underscore do not.
  `docs/dev/specs/2026-11-17-package-structure-design.md`.

  | Before | Now |
  |---|---|
  | `fit.{lml_host, lml_svd, prior_root, block_lbfgs, newton, multistart, varpro, progress}` | `fit.linear.*` (`prior_root.prior_root` is in `fit.ard`) |
  | `fit.{conformal, pops, support, clusters}` | `uq.*` |
  | `fit.{kernels, inducing, ladder, predict, feature, density, hostcache, loo, sharding}` | `fit.gp.*` |
  | `fit.radial_learn`, `fit.radial_model`, `fit.embedding` | `fit.radial.learn`, `fit.radial.model`, `fit.radial.embedding` |
  | `fit.rowcheck` | `fit.pipeline.rowcheck` |
- **`ace_jax.eval.product`** holds the A basis and its products as functions of arrays (`pool_sparse`,
  `edge_a`, `product_basis`, `estimate_a_bytes`, ...). `ace_jax.eval.edge_model` and `ace_jax.eval.model`
  still give these names. `compact` is in `ace_jax.eval.dense`, `cubic_bspline_coefs` in
  `ace_jax.eval.radial` and `ace_ctilde_tree` in `ace_jax.eval.pace_ace`; their old modules still give them.

### Removed

- `ace_jax.eval.ACECalculator`. Use `ace_jax.ACECalculator`.

### Fixed

- **Hamiltonian models of several elements on a CPU.** A fit or an evaluation of a model with four
  elements stopped with `LLVM compilation error: Cannot allocate memory` when memory was free: the
  compiled programs of the process reached the limit of the kernel on memory mappings
  (`vm.max_map_count`). ace-jax now releases compiled programs before that limit.

## 0.6.0 (2026-11-13)

**Highlights.** The C++ kernel for linear ACE on CPUs needs no compiler on Linux and on macOS (arm64): the
wheels for these platforms now include it compiled. The C++ and CUDA kernels are faster (approximately 2x
for LAMMPS on CPUs, and up to 1.7x in float64 or 2.4x in float32 on an A100), and they have an optional
mixed-precision mode. The documentation says which papers to cite.

**Upgrading from 0.5.3.** Saved models and the output files are unchanged. On Linux and on macOS (arm64),
`ffi=True` and `ffi="auto"` now use the kernel that the wheel includes (x86-64-v3 on x86_64), not a kernel
compiled on your machine with `-march=native`. In our tests the two have the same speed, to 5%. To compile
the kernel on your machine as before, set `ACEJAX_FFI_FLAGS="-O3 -march=native"`. On a machine with no
compiler, `ffi="auto"` used the JAX model before, and now uses the kernel.

### Added

- **Platform wheels with the compiled C++ kernel.** The ace-jax wheels for Linux (x86_64 and aarch64) and
  for macOS (arm64) now include the compiled CPU kernel, so `ACECalculator(ffi=True)` or `ffi="auto"`,
  `BatchCalculator`, JAX-MD and CPU LAMMPS bundles need no C++ compiler there, and there is no compile on
  first use. Before, `ffi="auto"` used the slower JAX model on a machine without a compiler. The x86_64
  kernel uses AVX2 (x86-64-v3): within 5% of `-march=native` on a Xeon Silver 4216 and 2% on an EPYC 7742;
  CPUs without AVX2 get a baseline build. Other platforms take the pure wheel and compile the kernel on
  first use, as before. To compile with your own flags, set `ACEJAX_FFI_FLAGS` (for example
  `-O3 -march=native`); `ACEJAX_FFI_PREBUILT=0` turns the included kernel off. `aj native` reports which
  kernel is in use. The CUDA kernel is still compiled on first use. `docs/dev/kernel-wheels.md`.
- **Mixed precision for the kernels** (`ffi_precision="mixed"`, `aj export --ffi-precision mixed`; off by
  default). The C++ and CUDA kernels for linear ACE can calculate the product basis in float32 and all
  other quantities in float64. For the silicon model o4d20, LAMMPS on 128 cores is 1.4 times faster and an
  A100 is 1.4 times faster. Smaller models gain less, and order-3 models gain nothing. Forces differ from
  float64 by approximately 0.05 meV/Å for o4d20. The energy has noise of approximately 0.1 meV in 200
  atoms, so optimisers with an energy line search can fail: use a force-only optimiser. See
  `docs/user/howto/precision.md`.
- **Citations.** `CITATION.cff` and the "Licence and citation" page give the papers to cite: the atomic
  cluster expansion and ACEpotentials for all use, and the papers for the calibrated force uncertainty
  (`--uq ard`), POPS, species-embedded bases and PACE `.yace` models when you use them. (#153)

### Changed

- **Faster C++ and CUDA kernels** (#157). The C++ kernel takes four sites and four neighbours at a time in
  SIMD lanes. The CUDA kernel's product-basis pass gathers instead of scattering, so it has no atomic adds
  and is deterministic. LAMMPS on 128 cores of an EPYC 7742 (4,096 Si atoms) is 2.0 to 2.4 times faster
  (o4d20: 3.52 to 1.52 µs/atom-step). On an A100 (32,768 Si atoms), o4d20 goes from 1.23 to 0.75 µs/atom-step
  in float64 and from 1.08 to 0.44 in float32; the order-3 models change little.
- The `native` extra's matscipy-neighbours has binary wheels from version 1.1, so installing the extra needs
  no compiler on Linux, macOS (arm64) and Windows. The wheels are for CPUs: a neighbour list built on the GPU
  needs matscipy-neighbours compiled with CUDA (`docs/user/installation.md`). (#161)

### Fixed

- **Fast species-embedded basis build.** `aj basis --embedding` and `build_embedding_model` with the default
  `ace1` block rule enumerated the full categorical body set for all S elements and then kept only the
  z' = 1 channel, a 1/S fraction of the radial indices. The search now enters only those indices. The basis
  is unchanged (same bodies, same order). For S = 12, order 4, degree 14 the spec takes 1.7 s instead of
  hours; the cost no longer grows with S.

### Testing

- The lock takes matscipy-neighbours 1.1.0 (the `native` extra; its floor stays `>=1.0`). A test that
  compared three evaluations of one structure bitwise now allows 16 ulp: on a GPU the order of a sum can
  change between calls.
- The `gpu` CI job also runs `tests/test_calc_jit.py`, with matscipy-neighbours built with its CUDA backend,
  so the neighbour list built on the GPU is tested.

## 0.5.3 (2026-11-05)

**Highlights.** Large linear fits are much faster. The training statistics are approximately 6x faster per
batch and can be spread over the nodes of a cluster with MPI. The MAP can use one SVD (shared noise), and on
the CPU each QR evidence step is 8-20x cheaper. A new how-to, `docs/user/howto/large-fits.md`, shows the
workflow.

**Upgrading from 0.5.2.** Saved models and the output files are unchanged. A linear fit can give
hyperparameters and coefficients that differ from 0.5.2 at round-off level (approximately 1e-9 relative in
theta on the pipeline goldens): the QR factors are merged and the evidence is evaluated in a different order.

### Added

- **MAP by one SVD** (`aj fit --lml-solver svd`). With shared noise, the linear arm's evidence and its
  gradient are computed from one SVD of the merged QR factor scaled by the prior, so each MAP evaluation
  costs O(L) instead of a QR of the whole system. It is as accurate as the QR form, and the posterior and
  the saved model are computed as before. For approximately L = 50,000 this replaces about a day of MAP
  evaluations with one decomposition. Jointly fitted reference energies (`--e0 lsq`) are supported. At the
  MAP the QR evidence is evaluated once as a check; if the two disagree, the MAP continues on the QR form.
  Independent noises and float32 rows use the QR form, with a warning. (#143)
- **MPI-sharded training statistics** (`aj fit --mpi`, the new `[mpi]` extra: mpi4py). Run under `srun` or
  `mpirun` with one rank per node. Each rank streams every N-th batch into its own QR factors. A binary tree
  merges the factors onto rank 0, which runs the rest of the fit. The statistics pass is limited by memory
  bandwidth, so it scales with nodes, not with ranks on one node. It works with `--checkpoint`. (#142)
- **Two-job large fits** (`aj fit --stats-only`, needs `--checkpoint DIR`): stop after the training statistics.
  With `--mpi`, rank 0 also saves the merged factors as one serial checkpoint, so the same command without
  `--mpi` and `--stats-only`, as a dependent one-node job, runs only the MAP and the N statistics nodes are
  released. See `docs/user/howto/large-fits.md`. (#142)
- `aj fit --uq ard --ard-prior fixed` (`FitConfig.ard_prior = "fixed"`) runs the calibrated per-atom force
  stage on the BLR posterior: the hold-out fits, the transfer fit and the served posterior keep the MAP's
  own prior (a_k = -2 log sigma_c for every body order) instead of fitting the ARD scales by evidence. The
  served mean is the `--uq blr` fit's. Needs `--ard-solver qr` (the default for `--uq ard`): the BLR prior
  can sit below the evidence fit's floor. `ard.json` records `"prior"` and whether the prior is below the
  floor. The default, `fit`, is unchanged. (#145)

### Changed

- **Faster training statistics** (#146). The design rows scatter every centre species in one pass instead of
  one masked pass per species (11.5 s to 1.7 s per batch at L = 47,000, the same rows bit for bit), and the
  host QR merges use LAPACK `tpqrt`, which keeps R triangular (approximately 5x faster at L = 8,000).
- **Faster MAP for large linear fits on the CPU.** The QR evidence is now evaluated with its structure on the
  host: triangular merges of the per-quantity factors, one triangular inverse, and the gradient and exact
  Hessian in the four scales written out, instead of a dense QR of the stacked matrix with autodiff through it.
  Same evidence to roundoff; less memory. GPU statistics keep the dense form (`objective.QR_EVAL`). (#147)

### Fixed

- **SVD MAP for L > 46,340** (#148). SciPy's LAPACK uses 32-bit indices and refused the full SVD; such fits now
  use NumPy's 64-bit-index LAPACK (divide and conquer). An L = 47,448 fit then completed.
- **MAP refinement stopped short** (#146). The Newton refinement now accepts a full Newton step that halves the
  projected gradient without raising the objective beyond its round-off, where the line search failed on that
  round-off.

## 0.5.2 (2026-11-03)

**Highlights.** POPS uncertainty (`aj fit --uq pops`) is numerically defined on fits that nearly
interpolate their data, and its defaults follow the reference package POPSRegression. Fits can be
resumed after an interruption.

**Upgrading from 0.5.1.** Saved models and posteriors are unchanged. An `aj fit --uq pops` run can give
a different, narrower POPS box than in 0.5.1:

- The box is built from the rows at or above the median leverage (`FitConfig.pops_leverage_pct = 50`,
  POPSRegression's `leverage_percentile` default). 0.5.1 used every row, and on the silicon
  accuracy-cost fits the low-leverage rows made the box unphysical. Set `pops_leverage_pct=0` in
  Python for the 0.5.1 behaviour.
- The ridge selection stops at a relative ridge of `1e-10` (`predict.POPS_MIN_RIDGE`). The 0.5.1 grid
  went down to `1e-14`, where the box is set by round-off.

### Fixed

- **POPS numerics** (#141). On the silicon o3d12 fit (condition number 5e16, with sigma_c on its
  bound), the Cholesky of the ridge system was not finite. The BLR mean, the test predictions and every
  ridge-selection score were then NaN, and the selection silently returned the first grid value.
  - The POPS mean now falls back, with a warning, to the streamed QR (`solve.posterior_qr`). The QR
    does not square the condition number.
  - Ridge selection raises `FloatingPointError` when every score of a quantity is non-finite.
  - `POPS_MIN_RIDGE = 1e-10`: below it the box is set by the round-off of the eigendecomposition. Four
    equivalent evaluations of one box at `1e-14` gave bulk-energy spreads from 1.6 to 78 meV/atom. A
    smaller ridge warns, and the default grid stops at it.
  - The default leverage cut is 50 % (see Upgrading). With the same rows, mean, ridge and cut,
    POPSRegression's own hypercube step agrees with a stable evaluation of the port.

### Added

- **Resumable fits** (`aj fit --checkpoint DIR`, `--checkpoint-every MIN`, default 45). The training
  statistics pass saves its QR factors to DIR at that interval, and the MAP saves its best
  hyperparameters after each evaluation. Run the same command again to resume. A complete statistics pass
  is kept, so a fit stopped later does not repeat it. The statistics checkpoint applies on the CPU
  backend. It needs 8 L^2 bytes per quantity on disk (approximately 9 GB at L = 20,000).

## 0.5.1 (2026-11-02)

**Highlights.** ARD force uncertainty is reliable on fits that nearly
interpolate their data. The evidence is now computed by QR, so the prior
scales no longer stop at a numerical floor, and a fit whose scales all reach
the floor stops with an error.

**Upgrading from 0.5.0.** Saved models and posteriors are unchanged. An
`aj fit --uq ard` run can give a different, more accurate posterior than in
0.5.0, because the prior scales are now fitted past the old floor. Use
`--ard-solver cholesky --ard-cond-max 1e14` for the 0.5.0 behaviour.

### Fixed

- **ARD evidence by QR** (#137, issue #136). The sequential ARD evidence, its
  gradient and Hessian, and the posterior come from a QR factor whose
  condition number is the square root of that of the scaled system. The prior
  floor is lowered to a condition number of 1e22 for `qr` (1e14 for
  `cholesky`). On the silicon accuracy-cost fits the 0.5.0 evidence stopped
  every prior scale on the floor and gave a less accurate posterior than the
  BLR fit; with QR, o3d12's test energy RMSE is 15.8 meV/atom (0.5.0: 22.0),
  equal to the BLR fit.
  - New options: `--ard-solver {auto,qr,cholesky}` (`auto`: `qr` for
    `--uq ard`, `cholesky` for `--uq ard-gp`), `--ard-cond-max`, and
    `--ard-allow-degenerate`.
  - A fit where every prior scale ends on the floor, with the gradient
    pointing below it, is degenerate: the stage warns and stops unless
    `--ard-allow-degenerate` is set. `ard.json` and `metrics.csv` record
    `ard_degenerate`.
- **Large MAP fits** (#135). The QR statistics are passed to the compiled
  evidence, gradient and Hessian-vector product as arguments, not embedded as
  constants. This removes a second copy of the statistics (43 GB at 42,324
  coefficients) and a lowering error above 2^32 elements.

### Changed

- **PACE radial functions** (#134) are implemented from a specification of
  the published equations (`docs/dev/pace-radial-spec.md`), not from ML-PACE's
  source. Public names and model output are unchanged.
- Licence notes for the PACE reference tools, and sources cited for
  `pace_radial` (#132).
- Shorter test suite and refreshed test durations (#129, #131, #133); macOS
  arm64 CI on macos-15 (#138).

## 0.5.0 (2026-10-27)

**Highlights.** Linear ACE runs on CUDA GPUs with a CUDA kernel: in LAMMPS,
in the ASE calculator and in batches. In LAMMPS on an A100 it is 2.9 to 8.0
times faster than the compiled JAX program, and linear ACE o4d20 costs 1.23
µs/atom-step. The C++ kernel is now the default for CPU LAMMPS bundles, and
it also runs in the ASE calculator and in JAX-MD. `BatchCalculator` evaluates
many small structures in a few compiled calls, and batched MD runs with
JAX-MD. Learned radials are approximately 3 times faster.

**Upgrading from 0.4.1.** Saved models are unchanged.
- A CPU bundle of a linear ACE model now uses the C++ kernel by default.
  LAMMPS then needs `LAMMPS_JAX_FFI_HANDLERS`, which `aj export` prints.
  Export with `--no-ffi` (`ffi=False`) for the previous bundle, which needs no
  variable.
- `aj fit --learn-radial` runs 300 steps by default (was 40), with a new gate
  score, so the same command gives a different fit. Set `--radial-steps 40`
  for the previous number of steps.
- The `fast-neighbours` extra is now `native`. The old name works until the
  next release but one.
- For an NVIDIA driver 580 or later, the `cuda13` extra installs `nvcc` for
  the CUDA kernel. With the `cuda` extra, load a CUDA toolkit or module.

### Changed

- **Learned radials: longer runs and a force-aware gate.** `--radial-steps`
  now defaults to 300 (was 40), and the new `--radial-reprofile-every`
  (default 100; was fixed at 10) sets how often the hyperparameters are fitted
  again. The gate score now weights energies and forces as the learning
  objective does, so the force errors count. The previous score was a mean
  for each quantity, so the energies decided it. The fit log and
  `radial_info.json` give the polynomial span that is used.
- **Learned radials are approximately 3 times faster.** The residual pass uses the
  model's own energies and forces at the coefficients, not the full design
  rows. The hyperparameters are fitted again by L-BFGS, not by 300 Adam steps.
  The L-BFGS fit is also better converged.
- **A `cuda13` extra.** For an NVIDIA driver 580 or later, it installs
  `jax[cuda13]` and NVIDIA's `nvcc` wheel, which compiles the CUDA kernel. The
  `cuda` extra is unchanged (`jax[cuda12]`): the kernel then uses the `nvcc` of
  a CUDA toolkit or module.
- **The radial table is sized to an accuracy.** `radial_table=True` (and the
  C++ and CUDA kernels, which turn it on) now uses 4000 intervals or more: enough for
  an error of 1e-9 in the radial values. Most models keep 4000 intervals. A
  species-embedded SiGe model gets 11585, and its force error goes from
  2.7e-7 to 1.4e-8 of the largest force, at the same speed. The search stops
  when more intervals give no smaller error in the derivative of the table:
  past that point, float64 noise in the sampled radial grows with the number
  of intervals. A float sets another tolerance; an int still sets the number
  of intervals.
- **`fast-neighbours` is now `native`.** The `native` extra installs the same
  packages; `fast-neighbours` remains as an alias until the next release but one.
- **The C++ kernel is the default for CPU bundles.** `export_lammps` and
  `aj export` take `ffi="auto"`: a CPU bundle of a linear ACE model (categorical
  or species embedding) uses the kernel when it is float64, lean, has the
  matrix layout, lammps-jax is 0.2.1 or later and a C++17 compiler compiles
  the kernel. Otherwise the bundle uses the XLA program, `aj export` prints the
  reason, and the bundle records it as `ace_jax.ffi_reason`. A missing compiler
  no longer stops the export. `--ffi` (`ffi=True`) requires the kernel and
  `--no-ffi` (`ffi=False`) turns it off. GPU bundles are unchanged.
- **Faster GPU compiles for single-species ACE models.** The analytic radial
  is now a matrix multiply when the model has one species. For batched MD on
  an A100, the compile now takes approximately 5 seconds, not 10 minutes.
  Multi-species models are unchanged.

### Added

- **A CUDA kernel for linear ACE.** On a CUDA GPU, `ffi=True` runs a CUDA
  kernel in float64 or float32: in `ACECalculator`, `BatchCalculator`, and
  LAMMPS bundles (`export_lammps(ffi=True)`, `aj export --ffi`). It supports
  categorical models with any number of species and species-embedded models.
  On an RTX 4000 Ada with 4096 Si atoms, it is 3.4 to 4.8 times faster than
  the XLA program in float64, and 2.7 to 3.4 times faster in float32. In
  LAMMPS on an A100 with 32,768 Si atoms, it is 2.9 to 8.0 times faster in
  float64 (o3d8 to o4d20) and 2.3 to 5.3 times in float32; linear ACE o4d20
  costs 1.23 µs/atom-step, against 2.42 with patched ML-PACE. `nvcc` compiles
  it the first time; `aj native --build` compiles it before use.
- **Batched evaluation.** `ace_jax.batch.BatchCalculator(model).calculate(structures)`
  gives the energy, forces and stress of many structures in a small number of
  compiled calls: structures of similar size are padded into one batch, and
  the neighbour lists of a batch are made in one step. It accepts the
  evaluation options of `ACECalculator` and agrees with it to roundoff. On a
  GPU, 1024 Si cells of 2 or 8 atoms are 35 to 72 times faster than
  `ACECalculator` one structure per call, 64-atom cells 6 to 11 times. On a
  CPU it needs the C++ kernel (`ffi=True`): 25 to 35 times for 2 and 8
  atoms, 3.5 times for 64 (with matscipy-neighbours' batched build; 19 to 52
  and 2.4 times without it). `aj eval` uses it when no posterior or GP model is
  given. Guide: "Evaluate many structures".
- **Batched MD and relaxation with JAX-MD.** JAX-MD's integrators and
  optimisers run over a batch of structures with `jax.vmap`:
  `BatchCalculator.neighbour_lists(structures, skin)` gives the padded batch
  and its neighbour lists (any cell size, rebuilt by `update` when an atom
  moves skin / 2), `BatchCalculator.energy_fn()` the energy of one structure,
  and `ace_jax.batch.initial_momenta`, `zero_padding` and `temperature` keep
  the padding atoms out of the dynamics and the temperatures. With `ffi=True`
  the C++ kernel runs under `jax.vmap` (the batch becomes one threaded kernel
  call): on 32 cores, MD of 64 Si cells of 8 or 64 atoms is 37 to 48 times
  faster than with the JAX model. `BatchNeighbours.update_fn()` rebuilds the
  lists inside the compiled loop (one batched build, under `lax.cond`).
  Give `initial_momenta` the positions' `dtype` for a float32 batch.
  On an A100, batches of 64 to 216 atom cells are 18 to 21 and 8.5 to 9 times
  faster than `ACECalculator`; a GPU call holds up to 262144 atoms
  (`max_batch_atoms`), approximately 1 GB in float64 for the Si model.
- **The C++ kernel in the JAX-MD adapter.** `jaxmd.potential(..., ffi=True)`
  runs the kernel on a CPU: 10 to 18 times faster MD than the JAX model for
  216 to 1728 Si atoms on 32 cores. The adapter and the batched path now share
  one energy core, so the batched path also compacts the neighbour slots
  (`BatchNeighbours.energy_fn`), evaluates rows in blocks, and gives NaN, not a
  truncated list, when a structure outgrows its neighbour lists.
- **The C++ kernel in the ASE calculator.** `ACECalculator(..., ffi=True)`
  calculates energy, forces and stress of a linear ACE model with the C++
  kernel on CPUs, on all cores (XLA's thread pool; `ffi_threads` sets fewer).
  On 32 cores it is approximately 17 times faster than the JAX model at 1,700
  to 4,100 atoms (linear ACE o4d20). It uses the calculator's neighbour lists
  and skin, and the radial table. `ffi="auto"` uses it when possible and gives
  the reason in `calc.ffi_reason` when not. The default stays the JAX model,
  which also gives derivatives with respect to the coefficients and second
  derivatives; the kernel gives position derivatives only.
- **`aj export --print-env BUNDLE` for kernel bundles.** It prints the
  `LAMMPS_JAX_FFI_HANDLERS` line on the machine that runs LAMMPS. If the kernel
  library is not on that machine, the command compiles it there.

- **The `native` extra and `aj native`.** `pip install "ace-jax[native]"`
  installs the C++ neighbour list (matscipy-neighbours). Its compiler also
  builds the C++ kernel. `aj native` shows the compiler, flags, CPU, kernel
  cache and neighbour list; `aj native --build` compiles the kernel now (on a
  cluster: on a compute node).

### Fixed

- `ACECalculator` no longer fails on a structure with no cell (a cluster with
  a zero cell): ASE's `get_volume` raised. The stress needs a non-zero volume.
- **Skin-list rebuilds on the CPU were slow.** Matching each edge to its reverse
  (two sorts over every skin edge) took approximately 90% of a rebuild: 93 of
  106 ms at 4,096 atoms. The match only helps on a GPU, so the CPU now uses the
  scatter force assembly, which is as fast. A rebuild of 4,096 atoms now takes
  14 ms with the `native` extra (was 102 ms) and 159 ms without it
  (was 249 ms).

## 0.4.1 (2026-10-22)

**Highlights.** Linear ACE runs in LAMMPS on CPUs with a C++ kernel, 10 to 23
times faster than the compiled JAX program: `aj export --platform cpu --ffi`.
The Performance page has an interactive accuracy-cost figure, and the
benchmark adds GRACE. Long MAP fits and large `--learn-radial` fits on a GPU no
longer stall or run out of memory.

**Upgrading from 0.4.0.** Saved models and bundles are unchanged.
- The `lammps` extra requires lammps-jax 0.2.1 or later. For the C++ kernel,
  build the lammps-jax LAMMPS plugin at 0.2.1 or later as well.
- A MAP fit can stop its Newton polish sooner (see Fixed). Its parameters agree
  with 0.4.0 to approximately 1e-7.

### Added

- **A C++ kernel for linear ACE in CPU LAMMPS bundles.**
  `export_lammps(..., platform="cpu", ffi=True)` and `aj export --platform cpu
  --ffi` put one XLA FFI custom call in the bundle in place of the compiled JAX
  program (`ace_jax.eval.ffi`). Positions and the LAMMPS neighbour list go in;
  atom energies and forces come out.
  - On a 128-core node (Sulis, 4,096 Si atoms, one MPI rank per core) it is 10 to 23
    times faster than the XLA bundle; linear ACE o4d20 costs 3.29 µs/atom-step
    (ML-PACE: 5.31).
  - It needs a linear ACE model, float64 and the matrix layout. It tabulates
    the radial basis in r: energies agree with the calculator to approximately
    1e-12 relative, and forces to 1.5e-8 of the largest force.
  - The export compiles the kernel on first use with your C++17 compiler
    (`$CXX`, `c++`, `g++` or `clang++`; flags `-O3 -march=native`, or
    `--ffi-flags` / `ACEJAX_FFI_FLAGS`) and keeps it in a cache
    (`~/.cache/ace-jax/ffi`, or `ACEJAX_FFI_CACHE`). The bundle records it as
    `ace_jax.ffi`, and `aj export` prints the `LAMMPS_JAX_FFI_HANDLERS` value
    that lets LAMMPS load it. Run LAMMPS with `newton on`.
  - `jax.grad` and `jax.vjp` with respect to positions work through the
    kernel's energy function.
  - See "CPU kernel" in [Export a model to LAMMPS](docs/user/howto/lammps.md).

### Changed

- **The `lammps` extra requires lammps-jax 0.2.1.** Its LAMMPS plugin
  registers custom calls for the CPU, which the C++ kernel needs.
- **Dense rows run in blocks of 4,096 on the GPU** (`energy_forces_virial_dense`
  without `chunk`; 16,384 elsewhere, unchanged). Linear ACE o4d20 with 32,768
  atoms on an A100 uses 1.12 GB for the program, against 4.06 GB before. LAMMPS
  bundles and `ace_jax.jaxmd` size their own blocks and are unchanged.

### Fixed

- **The MAP Newton polish could step for hours.** With the gradient floor, it
  kept stepping while each step gained less than the evidence's roundoff
  (observed: 10 hours at o4d20). It now stops after three such steps in a row
  and reports `stalled`. The ARD evidence polish is unchanged.
- **`--learn-radial` ran out of GPU memory at large bases.** Each radial round
  kept the compiled constants of its hyperparameter re-fit (about 0.7 GB at
  o4d20), until an A100 ran out. They are now released after each round, at
  approximately 11% more time per round.

### Benchmarks

- The Performance page has an interactive version of the accuracy-cost figure:
  presets, a legend that shows and hides families, and the code of each timing
  on hover.
- GRACE-1L and GRACE-FS (gracemaker) are in the silicon benchmark. GRACE-1L
  reaches the target only at its largest size, at 4 to 27 times the cost of
  linear ACE or MACE c16L0.
- The figure shows linear ACE with and without the C++ kernel. All figures
  come from one CPU and one GPU cost file, built by the reproduce block of
  `docs/dev/accuracy-cost-results.md`.
- A GPU memory report (`docs/dev/gpu-memory-results.md`): linear ACE o4d20 runs
  4.4 million atoms on one A100-40GB.

## 0.4.0 (2026-10-19)

**Highlights.** float32 is now a real float32 calculation in LAMMPS bundles
and calculators, and a new page tells you when it is safe. The linear fit can
calculate its design rows in float32 (`--row-precision float32`). MD runs on
the device with JAX-MD (`ace_jax.jaxmd`). Larger models use the DAG product
basis automatically. `aj fit` fits linear ACE by default.

**Upgrading from 0.3.0.** Saved models are unchanged.
- `aj fit` without `--m-per-species` now fits linear ACE (it was the hybrid
  ACE + GP model). Give `--m-per-species` > 0 for the hybrid model.
- A float32 bundle or calculator made with 0.3.0 from a model loaded under
  x64 calculated in float64. Export it again for the float32 speed.
- Models with 4,000 or more chain-form multiplications per atom use the DAG
  product basis. Results agree with 0.3.0 to round-off. Set `aa_dag=None`
  for the 0.3.0 form.

### Fixed

- **float32 export and calculators calculated in float64.** With x64 enabled,
  `export_lammps(dtype="float32")`, `aj export --dtype float32` and
  `ACECalculator(dtype=float32)` on a model already loaded traced a float64
  program. Only the inputs and outputs were float32, so there was no speed-up.
  The model is now converted to float32 after the lean form and the splines
  are made in float64 (`ace_jax.eval.with_dtype`).
- **float32 spline tables lost the precision of their derivatives.** Splined
  and learned radials and radial tables in float32 had a relative derivative
  error of up to 5e-2. The tables are now kept in a local difference form,
  made in float64: 8e-7.
- The design rows of a fit are calculated at the highest matmul precision.
  TF32 on an A100 corrupted float32 force rows.

### Changed

- **The recursive (DAG) product basis is automatic.** `ACECalculator` and
  `export_lammps` default to `aa_dag="auto"`. It uses the DAG for models with
  4,000 or more chain-form multiplications per atom, and the chain form for
  smaller models. Results below the threshold are unchanged. Larger models run
  1.2-2.7x faster on a CPU node and 1.1-1.8x faster on an A100 (linear ACE
  o4d20: 2.7x and 1.8x). `calc.aa_dag` and the bundle's `ace_jax.aa_dag` give
  the form used. Set `aa_dag=None` for the chain form.
- **`aj fit` fits linear ACE by default.** The default of `--m-per-species`
  is now 0 (it was 500). The hybrid ACE + GP model is experimental. To use
  it, give `--m-per-species` > 0. The GP options (`--kernel`, `--no-bump`,
  `--density`, `--pca-d`, `--embedding`) without `--m-per-species` > 0 are
  now an error. `FitConfig` in Python is not changed: set `arm` explicitly.

### Added

- **float32 design rows for the linear fit.** `aj fit --row-precision
  float32` (`FitConfig.row_precision`) calculates the design rows, and on a GPU
  the QR merges, in float32. The evidence, the MAP and the posterior stay in
  float64. A silicon o4d16 fit took 169 s instead of 265 s on an RTX A4500,
  with the RMSE within 1%. The GP arm and `--learn-radial` refuse it.
  `--row-check` is an optional stability check of the result.
- **The float32 error of a model.** `ace_jax.calc.precision.precision_check`
  compares float32 with float64 on a structure. `export_lammps(...,
  precision_structure=atoms)` and `aj export --dtype float32 --structure`
  record it in the bundle and warn above 0.1 meV/atom or a relative force
  error of 1e-4.
- **A new page, "Choose float64 or float32"** (`howto/precision`), gives the
  speed-up by GPU (2.1-4.5x on an RTX A4500, 1.3-1.5x on an A100), the errors,
  and which tasks can use float32. Energy line searches fail in float32: use
  a force-only optimiser, for example ASE `ODE12r`.
- **MD with JAX-MD (`ace_jax.jaxmd`, the new `jaxmd` extra).**
  `jaxmd.potential` gives the energy and forces of a model to the
  integrators of JAX-MD. The neighbour list, the model and the integrator
  then run on the device in one compiled program. The energy is the energy
  of `ACECalculator` with the same options. `K` sets the slots for each
  atom. If an atom has more neighbours than `K`, the energy and forces are
  NaN, and `overflow` tells you. The model runs in blocks of atoms of the
  size that `export_lammps` selects, so the memory is approximately that of a
  LAMMPS bundle. See [Run MD with JAX-MD](https://acesuit.github.io/ace-jax/howto/jax-md/).
- **`write_yace(model, path, summed=True)`** writes one A basis for all
  neighbour species, as ace-jax evaluates the model. The default writes each
  product once for each neighbour species. The summed form has far fewer
  products for multi-element models: 849 instead of 15,021 for a
  three-element embedded model at order 3. ML-PACE reads it only with the
  `summed_neighbour_A` addition. ace-jax does not read summed files.

### Testing

- The `pace-parity` CI job builds ML-PACE from
  `jameskermode/lammps-user-pace` (ICAMS/lammps-user-pace#31): the
  `v.2025.12.4.p1` release plus tabulated radials, recursive-evaluator
  speed-ups and `summed_neighbour_A`.
  `tests/test_pace_mlpace_yace.py` evaluates four multi-element exports with
  ML-PACE, expanded and summed, and compares them with ace-jax.

### LAMMPS export

- Bundle row blocks are sized to an element target scaled by the memory of
  the target GPU. o4d16 runs up to 2.65x faster on an RTX A4500.
- lammps-jax is on PyPI. Install it with the new `lammps` extra:
  `pip install "ace-jax[lammps]"`. The CI tests the export with lammps-jax
  0.2.0.
- lammps-jax excludes jaxlib 0.10.2, because its GPU scatter-add is
  approximately 4x slower. With the `lammps` extra, Python 3.11 gets jax
  0.10.1.
- The bundle no longer writes `ace_jax.platform`. lammps-jax 0.2.0 reads the
  `platform` key from anywhere in the bundle. Read the platform from
  `export_info.platform`.

### Benchmarks

- The silicon accuracy-cost figure adds linear ACE run by ML-PACE with the
  speed-ups proposed upstream (ICAMS/lammps-user-pace#31 on the CPU, and
  prototype `pace/kk` kernels in `pace_ref/fast` on the A100). Against stock
  ML-PACE on the same node it is 1.5-1.8x faster on the CPU and 1.1-1.7x
  faster on the A100 (o4d20: 2.89 against 5.31 µs/atom-step on 128 cores,
  2.42 against 4.13 on the A100).

- The silicon accuracy-cost benchmark adds linear ACE run by ACEpotentials.jl
  on the CPU: each `aj fit` model rebuilt as an ACEpotentials `ace_model`
  (`bench/scaling/julia/build_trim_acejax.jl`, gated to 1e-10 against ace-jax),
  compiled with `juliac --trim` (ACEpotentials PR 309) and run in LAMMPS. It is
  the fastest CPU code for linear ACE up to o4d14, ties ML-PACE at o4d16 and is
  2x slower than ML-PACE at o4d20 (`bench/accuracy_cost/build_trim.py`,
  `envs/sulis-cpu-trim.sbatch`).
- The benchmark adds NEP (NEP4, trained with GPUMD). On the CPU it runs in
  LAMMPS with `pair_style nep` in float64. On the A100 it runs in GPUMD in mixed
  precision, and the figure labels these points. NEP is the cheapest family on
  the A100. On the CPU, PACE reaches the same force error at a lower cost. Its
  force error stops at approximately 0.10 eV/Å, the published NEP
  result for this dataset, and it does not reach the QoI target
  (`bench/accuracy_cost/fit_nep.py`).

## 0.3.0 (2026-10-14)

**Highlights.** Linear ACE models export to ML-PACE as `.yace` files with
exact tabulated radials, and `aj export` writes LAMMPS models from the command
line. lammps-jax bundles run on CPUs. New PACE-style radial and basis options
(`--radial-basis sbessel`, `--nmax-by-order`, `--lmax-by-order`) and a Newton
optimiser for learned radials. The Performance page compares accuracy and cost
on silicon.

**Upgrading from 0.2.2.** Fits and saved models are unchanged. The
`write_yace(model, spec, path)` argument order gives a deprecation warning: use
`write_yace(model, path, spec=spec)`. `export_lammps(layout="auto")` can now
choose a smaller row block where 0.2.2 chose `sparse`; the bundle records it.

### LAMMPS and ML-PACE export

- **`aj export`** writes a model for LAMMPS. An `--out` that ends in `.json`
  gives a lammps-jax bundle. A bundle needs `--structure`, the initial
  structure of the run. `--platform cpu` and `--procs px,py,pz` give a CPU
  bundle sized for one MPI rank. An `--out` that ends in `.yace` writes a
  `.yace` model again.
- **`write_yace` writes a linear ACE model as a `.yace` file.** The file gives
  the same energies, forces and stresses as the `.npz` model. It keeps the
  radial functions as tables. ML-PACE reads these tables only with its
  tabulated-radial addition (ICAMS/lammps-user-pace#31), which is not yet in ML-PACE releases. ace-jax
  reads the file without it. `aj export --model model.npz --out model.yace`
  does the same.
- **`write_yace(model, path, spec=spec)`** is the new argument order. The old
  order `write_yace(model, spec, path)` still works and gives a warning.
- **`export_lammps(platform="cpu")`** writes a bundle for the lammps-jax CPU
  backend. This needs a lammps-jax version with `export_model(platform=)`.
  Also set `device_memory` to the host memory of one MPI rank.
- **`neighbour_capacity(procs=(px, py, pz))`** gives the capacities of one MPI
  rank on that processor grid. Run LAMMPS with `processors px py pz` to match.
- **`export_lammps(device_memory=...)`** sets the memory of the GPU that runs
  LAMMPS, in bytes that JAX can use. Use it when you export on a different
  machine. `block_rows=` sets the block size. The bundle records both.
- **`export_lammps` keeps the fast layouts for large models.** Before, if one
  32768-row block did not fit in GPU memory, `layout="auto"` used `sparse`.
  That was 15 times slower for a 1461-function silicon model on an A100. Now
  it makes the block smaller, down to 1024 rows, and uses `sparse` only if no
  block fits.
- **`aa_dag="greedy"` or `"prefix"`** on `ACECalculator` and `export_lammps`
  evaluates the product basis recursively. Each product of order k is one
  product of order k - 1 times one A entry. This is the scheme that ML-PACE
  uses. The results agree with the default to roundoff. `"prefix"` gives the
  same products bit for bit. The default (`None`) does not change.

### Basis and fitting

- **`aj fit --radial-basis sbessel`** builds the tensor radials from the
  spherical Bessel functions that pacemaker uses. The default, `poly`, is
  unchanged. The radial learner works with the two bases. Saved models
  record the basis, and older models load as `poly`.
- **`--nmax-by-order` and `--lmax-by-order`** (`aj fit`, `aj basis`) set a
  maximum radial and angular degree for each correlation order, as
  pacemaker's `nradmax_by_orders` and `lmax_by_orders` do. Without them, the
  basis is unchanged.
- **`aj fit --learn-radial --radial-opt newton`: a Newton optimiser for the
  radials.** It is a trust-region Newton method. Each iteration takes up to
  `--radial-cg-iters` (default 20) exact Hessian-vector products of the
  objective with the coefficients projected out, each about two gradients.
  The learned-radial objective is badly conditioned, and L-BFGS makes slow
  progress on it. In a test with recoverable radials, 8 Newton iterations
  reached 20.6 from 7295, against 77.9 for 8 L-BFGS-B iterations. The default
  stays `lbfgs`.
- **`aj fit --weights`** also takes the path of a `.json` file.

### Benchmarks

- **The Performance page compares accuracy and cost on silicon.** Fitted
  models of each family (linear ACE, PACE, MACE, GAP) are compared at the
  same accuracy, timed in LAMMPS on an A100 and on a 128-core CPU node.

### Fixes

- **`aj fit --learn-radial` keeps the learned radials if a later stage
  fails.** The fit writes `fit/radial_lam=<weight>.npz` for each roughness
  weight when its learning stops, before the gate. Before, a failure in the
  gate lost all the learning. The fit also frees the JAX caches before the
  gate, which caused that failure on GPUs.
- **`aj calibrate` refuses an `--uq ard-gp` posterior** (or a `gp_model.npz`)
  with a clear message. Before, it failed later with a missing `model.npz` or
  a `KeyError`.
- **`--uq ard-gp` fits no longer build the support reference.** Only the
  linear calculator serves the support flag, so the reference was not used.
- `--ard-mode sequential` saves memory with `--uq ard` only. The help text and
  the force-uncertainty guide now say so.

## 0.2.2 (2026-10-07)

**Upgrading from 0.2.1.**
- **Refits give different results; refit to get them.** The linear hyperparameter MAP is now converged by default (L-BFGS and a Newton refinement, checked), and the linear evidence and posterior are computed by QR. A fit that passes `--weights` without `--noise` now uses one shared noise scale, so the weights set the E:F:V balance; use `--noise per-quantity` for the old behaviour. Saved models still load and evaluate unchanged.
- **`--learn-radial` results change.** Radial learning now uses the QR statistics and a different optimiser, so learned radials differ from 0.2.1.
- **`support_ok` now flags atoms.** `forces_support` used the wrong quantile in 0.2.0 and 0.2.1. No refit is needed.

- **`--weights` now sets the E:F:V balance by default.** `aj fit --noise`
  takes a new default, `auto`: shared noise (one σ for every weighted row,
  as ACEpotentials' BLR) when you give `--weights` (or weight factors), and
  per-quantity noise otherwise. Before, the default was always per-quantity,
  where each learned σ cancels its quantity's weight at a converged MAP, so
  explicit weights had no effect (#64). **Fits that pass `--weights` without
  `--noise` change**: use `--noise per-quantity` to keep the old behaviour.
  Fits without weights are unchanged. `auto` uses per-quantity where shared
  noise is not available (`--sigma-type`, joint `--uq ard`, `--solver
  lstsq`). `config.json` and `fit.yaml` record the resolved mode.

- **`--learn-radial` works on large bases.** Radial learning computed its
  objective, the hyperparameter re-fit and the candidate scores from the Gram
  matrix, whose condition number is the square of the design's. On Si order
  4, degree 16, that Gram had negative computed eigenvalues: the objective was
  NaN once σ_c passed e^5, and the fit failed after six hours. All three now
  use the QR statistics, as the main fit does. The objective is summed
  directly as the residual at a QR-solved readout, and its gradient is exact
  at that readout. On o4d16 at the fit's hyperparameters (where the Gram form
  is NaN) the gradient agrees with finite differences to 5e-5. Each round is
  now a SciPy L-BFGS-B run, because the QR pass runs on the host on CPUs.

- **Calibrated force uncertainty on the GP arm: `aj fit --uq ard-gp`
  (experimental).** The `--uq ard` stage (evidence fit, PRESS jackknife
  shape, per-group rms and conformal scales) now also runs on the hybrid
  ACE + GP model, over the joint design [B | k(B, B_M)] at the MAP
  hyperparameters. The GP block gets one ARD scale on its prior K_MM. The
  fit writes `gp_model.npz` with the ARD posterior mean and `posterior.npz`;
  `GPCalculator.from_file(gp_model, posterior=...)` and
  `aj eval --posterior` serve `forces_std`, `forces_cov`, `forces_q`,
  `forces_q_mahal` and `forces_group`. The support flag and `aj calibrate`
  remain linear-only. `--uq ard` on the linear model is unchanged.
  Experimental: on the Cantor benchmark it lifts crack-tip coverage (0.902
  against 0.893 for `--uq ard`) but ranks errors slightly less well
  (Spearman ρ 0.006–0.009 lower), so `--uq ard` stays the recommended option
  (bench/defect_uq/results/2026-10-07_ard_gp_acceptance.md).

- **Smaller `--uq ard` and `--uq ard-gp` files.** `posterior.npz` stores the
  L x L Cholesky factor only for `--ard-variance kappa`, which reads it, and
  then packed (its lower triangle). The default sandwich shape serves forces
  from its shape factor alone. On the Cantor basis (L = 15 035) a
  `posterior.npz` shrinks from 1.14 GB to 0.24 GB, and `ACECalculator` no
  longer holds an unused 1.8 GB float64 copy on the device. An `--uq ard-gp`
  `gp_model.npz` no longer carries the full-posterior factor (1.9 GB to
  10 MB): its force uncertainty comes from `posterior.npz`, and on its own
  the model gives energies and forces without `energy_std`. Old posterior
  files load unchanged. `predict_ard` on a saved sandwich posterior reports
  NaN for the uncalibrated energy and virial variances.

- **Follow a running fit.** `aj fit` writes `out/progress.jsonl` as it runs:
  one JSON line per stage, L-BFGS evaluation, Newton refinement and
  radial-learning round, with timings, so a script or `tail -f` can track a
  long fit. Its standard output is now line-buffered, so a log written to a
  file is current, not empty until the fit ends. The `--learn-radial` round
  line now gives the objective's change within the round and the evidence
  (LML) after the hyperparameters are re-fitted. The objective alone could
  rise from one round to the next while the radials improved, because each
  round re-weights it with the re-fitted noise.

- **`aj fit` no longer repeats its statistics pass.** A linear fit streamed
  the training set three times: once for the evidence, again for the
  predictions, and again to write `model.npz`. Prediction and the model file
  now reuse the fit's QR statistics and its MAP posterior, which are bit for
  bit what the extra passes computed. The GP and Cholesky fits reuse their
  cached linear Gram and the MAP posterior. Each configuration's neighbour list
  is built once, not twice. Without `--test`, the test dataset is the training
  dataset, not a second copy of it (`config.json` then has
  `"test_is_train": true`). Results are unchanged, bit for bit.
  `FitConfig(predict_stats="auto")` gives the command-line behaviour.

- **Faster QR statistics on large bases.** The linear fit's QR evidence
  merged every batch into its triangular factors, about L^3 work per batch
  and quantity. It now buffers the nonzero rows of many batches and merges
  once per approximately L rows, without forming Q. At basis size 5477
  (Si order 4, degree 20) one pass needs 5e13 instead of 1.2e15
  floating-point operations: on a 32-core CPU the merges take an estimated
  ~13 min instead of ~5 h. Results agree with per-batch merging to roundoff,
  not bit for bit.
- **Faster, smaller fits on large bases: the A2B coupling is sparse on the
  fitting path.** Models now hold A2B as its nonzeros only (it is 0.025-2%
  occupied), and the fit's design rows and their Jacobian use them directly.
  At basis size 5456 (Si order 4, degree 20) one 224-atom batch of rows takes
  1.9 s instead of 88 s on a 32-core CPU, and the 2.6 GiB dense A2B (held
  2-3 times) is gone. Results equal the dense contraction to roundoff, not
  bit for bit. `load(..., a2b_sparse=False)` keeps the dense form.
- **Fixed: linear fits ran out of memory on large bases.** `aj fit
  --m-per-species 0` (and `--learn-radial`) no longer computes the
  site-feature tensor of the whole training set, which only the GP arm reads.
  At basis size 5456 on 154k atoms that tensor alone was 7.2 GiB of GPU
  memory. Linear fit results are unchanged, bit for bit.
- **Fixed: `forces_support` used the wrong quantile.** In 0.2.0 and 0.2.1,
  `ACECalculator` (and so `aj eval --support`) computed `support_q` as the
  weighted α quantile of the calibration scores instead of the 1 − α
  quantile the documentation defines (α = 1 − `--ard-coverage`, 0.1 by
  default). `support_ok` was therefore `False` only when an atom's own weight
  exceeded 90 % of the pool, so the flag almost never fired. It now flags
  atoms at the documented level. No refit is needed: the posterior is
  unchanged. Force uncertainties (`forces_std`, `forces_q`, `forces_cov`)
  were not affected.
- `--shape-path committee` on `aj eval` and `aj calibrate`
  (`ACECalculator(..., shape_path="committee")`): the `--uq ard` force
  uncertainty without the whole cell's force design rows. The shape is
  evaluated as the forces of a linear ACE model with one coefficient vector
  per column of the shape factor, so memory scales with that factor's rank
  instead of the basis size. Values equal the default path to roundoff. It
  is for cells much larger than 3–4k atoms, where the default path is better.
  `shape_tau=` and `shape_rank=` truncate the factor: the ranking of atoms
  survives but coverage does not, since the scales are fitted at full rank.
- `aj fit --uq ard --ard-support-features normalised`: the support
  reference on the unit-norm site descriptor plus log-norm channels per body
  order, so atoms losing neighbours (a descriptor shrinking towards zero)
  stay visible to the support classifier. The default stays `raw`.
- **`aj fit --noise shared`: one noise scale for the energy, force and
  virial rows, as in ACEpotentials' BLR, so the E:F:V weights set the
  balance.** The default stays `--noise per-quantity` (σ_E, σ_F and σ_V
  learned separately). `FitConfig(noise="shared")` and the `fit.yaml` key
  `noise` set it too.
  - Why: with three free noise scales, each cancels its quantity's weight
    at a converged MAP, so weights such as ACEpotentials' E 30 / F 1 / V 1
    stop mattering. Force rows far outnumber energy rows, so the evidence
    then pushes σ_E up and underweights the energies. On GAP-18 silicon
    (linear, order 4, degree 12, ACEpotentials' weights) per-quantity noise
    learns σ_E = 2.7 against σ_F = 0.10 and gives 28.2 meV/atom and
    0.125 eV/Å on the test set; shared noise (σ = 0.137) gives 10.6 meV/atom
    and 0.144 eV/Å. ACEpotentials' BLR on a like-for-like basis (an
    `ace_model` configured as ace-jax builds it) gives 10.2 meV/atom,
    0.135 eV/Å and 70 meV/atom in the virial (9.9 meV/atom and 0.132 eV/Å
    on its `ace1` basis).
  - Use it whenever the weights are meant to set the balance, as in
    ACEpotentials. On Si_tiny the shared-noise evidence optimum reproduces
    ACEpotentials' own BLR fit (`acefit!`, default weights) to 4×10⁻⁷ in the
    coefficients; per-quantity noise ends 55% away.
  - It is a tie, not a second objective: σ_E and σ_V copy σ_F (which keeps
    its hyperprior), so the L-BFGS MAP, the Newton polish, the convergence
    check and the Laplace, VI and NUTS rungs see one noise coordinate.
    `--learn-radial` ties the radial stage's inner MAPs too.
    `map_convergence.json` records `noise` and `tied`, and the resolved
    `fit.yaml` records `noise`. It is not available with `sigma_type`,
    joint ARD (`--uq ard --ard-mode joint` refits the noise itself; use
    `sequential`) or `--solver lstsq`.
  - `map_convergence.json` now also records `log_evidence`, the log
    marginal likelihood at the MAP (every mode). Compare fits across noise
    modes by it, not by `logpost`: shared noise leaves out the hyperpriors
    of the two tied scales, so its `logpost` is not on the same footing.

- **Linear `aj fit` now converges the hyperparameter MAP by default, and
  every fit is checked, so refits give different (better) results.** The
  default `--opt` is now `lbfgs` (bounded L-BFGS-B) instead of `adam`.
  - The old default, 500 Adam steps, moved each log-hyperparameter at most
    about 5 units from the prior mean, so fits on large data were **not
    converged**, and nothing said so. On GAP-18 silicon (linear o4d12,
    measured on a 0.2.0 basis) its log-posterior was −1.04×10⁷ against
    +1.92×10⁵ at the optimum, σ_E was 100× too small, and the test force
    RMSE was 0.345 eV/Å against 0.163 at the converged MAP. L-BFGS took
    63 evaluations (0.2 s on an RTX 4000 Ada) to reach it.
  - Linear fits on the cached-Gram LML then take a Newton polish to a
    stationary point (`--map-polish`, default `auto`). Its Hessian is
    exact. It is built one column at a time, one Hessian-vector product per
    free hyperparameter, which needs about 2.3× the gradient's memory
    (515 MB against 225 MB at 2,053 basis functions). `jax.hessian` would
    need about 10× (2.2 GB).
  - GP fits (`--m-per-species` > 0) are not polished by default, since one
    GP gradient took about 70 s on GAP-18 Si (o3d12, 100 inducing sites).
    They are checked and warned. A line-search stop of L-BFGS-B
    (`ABNORMAL`) now restarts it once, for at most 50 evaluations.
    `--map-polish on` polishes a GP fit, at one Hessian-vector product per
    free hyperparameter per Newton step. On the GP arm each product is a
    forward-over-reverse pass through the streamed objective, so a polish
    can take hours at large scale.
  - **The check.** The fit estimates what one more Newton step would gain
    in log-posterior. If that exceeds 10⁻³ nats, it logs
    `WARNING: MAP did not converge` and warns; `--strict` makes that an
    error (`MapNotConverged`). The estimate costs no extra evaluation: it
    uses the polish Hessian, or else L-BFGS-B's own limited-memory
    inverse-Hessian estimate. That estimate is approximate, so on a GP fit
    the gain is too. A polished fit whose log-posterior is too noisy to
    resolve the last 10⁻³ nats can pass on a roundoff floor of at most
    0.1 nats, and only when every gradient component is within 10× its
    measured roundoff; it is then recorded as `resolution_limited`. The
    record is written to `map_convergence.json`.
  - **Laplace rung.** It now holds hyperparameters that sit on their box
    bound at the MAP fixed. A converged MAP can run a noise scale to its
    bound, where the Hessian is singular.
  - **Old run files.** `--opt adam` is still available. `FitConfig`
    (Python) already defaulted to `opt="lbfgs"`, and it now polishes linear
    fits too; `map_polish="off"` restores the old endpoint. A resolved
    `fit.yaml` from an earlier run that says `opt: lbfgs` also polishes
    when rerun.
  - `sigma_type` fits (Python) still use Adam, unchecked: the fit warns
    that `map_polish` and `strict` do not apply.
- **Changed: the linear fit's evidence and posterior are computed by QR.** The
  evidence fit factored the normal equations G + Λ by Cholesky, which squares the
  condition number of the design. Fits that nearly interpolate their data (smooth
  labels from a reference model, a well-matched basis) drive the noise level to its
  floor and the prior towards flat, and there the Cholesky lost accuracy without
  failing: on the repository's own Si fixture the saved weights were off by about
  0.1%, and on a 685-function Si basis the evidence was off by 7%. In the worst
  cases it returned NaN and wrote a model of NaN weights (the GaAs fit of the
  bring-your-own-data tutorial). The linear arm (`--m-per-species 0`) now
  compresses each quantity's design rows by QR once and evaluates the evidence,
  its gradient, the predictions and the saved readout from one QR factorisation,
  at the condition number of the design rather than its square. Where the
  Cholesky was accurate the results agree to roundoff. An evidence evaluation costs
  about 6× the Cholesky's (a few seconds per fit at a few hundred functions, more
  at several thousand); `--lml-solver cholesky` (`FitConfig(lml_solver=...)`)
  restores the old path. The GP arm still uses the Cholesky, now falling back to
  QR when it fails.
- **Fixed: a model with non-finite weights is never written.** A failed solve now
  raises instead of saving NaN weights.

## 0.2.1 (2026-10-05)

**Upgrading from 0.2.0.**
- **Rebuild built bases and refit.** A basis built by `aj basis`, `aj fit --order/--max-degree` or `build_basis` in 0.2.0 was not rotation invariant (see the first entry below). Saved `.npz` and `gp_model.npz` files keep the bad coupling and loading cannot detect it, so rebuild the basis and refit. Embedding bases (`--embedding`) and models exported from Julia are unaffected.

- **Fixed: built bases were not rotation invariant.** Since the compiled
  coupling library arrived (0.2.0), `aj basis`, `aj fit --order/--max-degree`
  and `build_basis` paired the coupling's columns with the wrong products of
  the A basis. The B functions were therefore not rotation invariant: at
  order 2, degree 6 for Si, 5 of 17 changed under a rotation, and at
  order 4, degree 12, 272 of 338. The smoothness prior also applied to the
  wrong columns. Fits from these bases lost accuracy: on GAP-18 Si at
  order 4, degree 12, the force RMSE floor was about 0.19 eV/Å, against 0.13
  for ACEpotentials. Built bases are now invariant to roundoff, and the
  invariance and parity with ACEpotentials are tested. A saved `.npz` or
  `gp_model.npz` keeps its bad coupling, and loading cannot detect it:
  **rebuild the basis and refit**. Stale entries in the coupling cache are
  corrected on use. Embedding bases (`--embedding`) and models exported from
  Julia are unaffected.
- Faster CPU evaluation. On the CPU, the product basis is now an explicit
  feature-major chain of multiplies. Before, `jnp.prod`'s reverse mode
  compiled to strided scalar copies. Other backends are unchanged, and
  energies and forces agree with the old form to roundoff. Each model's
  medium benchmark at 2,048 atoms, on an i9-14900K with 8 P-cores: linear
  ACE 2.9× faster on SiGe and 1.2× on Cantor; PACE 1.3× on SiGe and 1.1×
  on Cantor.
- Faster CPU evaluation of linear ACE models with three or more species.
  On the CPU, the lean evaluation form now pools A per neighbour species
  with a segment sum. Before, it expanded every edge's radial values over
  all species with a one-hot. Two-species models, PACE models and other
  backends are unchanged. Cantor (5 species) at 2,048 atoms, on an
  i9-14900K with 8 P-cores: 1.37× faster for the medium model, 1.31× for
  the small and 1.12× for the large.
- Opt-in radial tables for faster CPU evaluation: `radial_table=True` on
  `ACECalculator`, `export_lammps` and `lean` (or an interval count; the
  default is off). Each species pair's radial functions are tabulated as a
  cubic spline in r on [0.5 Å, rcut] with 4,000 intervals, so an edge reads a
  table instead of evaluating transcendentals: for ACE, R_nl (transform and
  envelope included) and the pair radial; for PACE, the radial basis g_k.
  Beyond each pair's cutoff the tables are exactly zero. This is an
  approximation, not roundoff: on the medium benchmark models, energies agree
  to at most 1.8e-11 relative (≤ 1e-12 eV/atom) and forces to at most 1.7e-8
  of max|F|. Compiled skin step at 2,048 atoms, on an i9-14900K, one core /
  8 P-cores: ACE 1.24× / 1.08× faster on SiGe and 1.39× / 1.14× on Cantor;
  PACE 1.09× / 1.02× on SiGe and 1.22× / 1.08× on Cantor.

## 0.2.0 (2026-10-03)

**Upgrading from 0.1.x.**
- **`aj fit --uq ard` gives new results.**
  - `forces_std` now uses per-group scales with a transfer correction instead of one scalar λ.
  - The default `--force-shape` is `aniso`.
  - ARD fits E0 jointly under the default `--e0 lsq`, so refit ARD models change slightly (energies included).
  - Pass `--force-shape iso` to get the spherical region.
- **Posteriors are now schema 3.** Schema-1 and schema-2 `posterior.npz` files still load and serve `forces_std`. `forces_q`, `forces_cov`, `forces_group` and `forces_support` need a refit.
- **Energy and virial variances under ARD are not calibrated.** Only forces are.

- Calibrated per-atom force uncertainty, `aj fit --uq ard` revision 2. The
  uncertainty is a shape times per-group scales:
  - the shape is the per-atom 3×3 block of an exact, centred
    delete-one-cluster (PRESS) jackknife covariance, with large training cells
    split into spatial blocks (`--ard-cluster-size`, default 3 r_cut;
    `--ard-press exact|block`);
  - the scales are fitted per Mondrian group (shell distortion band ×
    coordination, `--ard-groups`, `--ard-n-min`) on a stratified hold-out
    (`--ard-val-frac`): an rms scale for `forces_std`/`forces_cov` and a
    configuration-weighted conformal quantile for `forces_q` at
    `--ard-coverage` (default 0.9);
  - the hold-out scale is carried to the served posterior by a transfer
    exponent fitted per run from a second hold-out fit
    (`--ard-transfer exponent|sqrt|none`);
  - `--force-shape aniso` (the default) serves an ellipsoidal region and
    `forces_q_mahal`; `iso` a spherical one.

  `ACECalculator(model, posterior=...)` serves `forces_std`, `forces_cov`,
  `forces_q`, `forces_q_mahal`, `forces_group` and the covariate-shift
  support flag `forces_support` (`--no-ard-support` skips it); `aj eval
  --posterior P --per-atom out.xyz [--support]` writes them per atom. The new
  `aj calibrate` recomputes the scales on labelled target-regime cells
  (per-group replace by default, `--append`, `--replace`). On the Cantor
  benchmark the default meets every coverage target, in distribution and on
  unseen crack and dislocation cells. Posteriors are schema 3; schema-2 files
  serve only the scalar `forces_std`. User docs: a how-to page and a page on
  the mathematics.
- Size-aware batching (`aj fit --batch-pack auto|on|off`, `build_dataset(pack=)`):
  configurations are packed by an atom budget when a training set mixes small
  and large cells, instead of padding every batch to the largest.
- Training-side design rows and statistics are node-chunked over a memory
  budget, so fits with cells of thousands of atoms fit on one GPU; the served
  uncertainty is chunked over atoms.
- `GPCalculator(deriv_dtc=False)` (`aj eval --no-deriv-dtc`) gives an SoR-only
  `forces_std` without the derivative-DTC term, whose whole-cell arrays may not
  fit for a big cell; over budget the term now warns instead of raising.
- ARD now fits E0 jointly under `--e0 lsq` (as BLR): one E0 column per species
  with BLR's fixed prior, outside the ARD body-order groups; `model.npz` holds
  the fitted E0. Force uncertainties are unaffected, and posteriors written
  before still load.
- `run_ard_stage` compiles its programs once (no per-call recompilation).
- ARD evidence fits are fully converged and deterministic:
  - L-BFGS is followed by a bounded projected-Newton polish with the exact Hessian;
  - convergence is judged on measured roundoff;
  - two runs give bit-identical results.
  The fit reports its evidence and gradient roundoff and logs cond(S), warning above `ard_cond_max`.
- The total energy is a compensated sum of the site energies (correctly rounded,
  independent of atom order and layout), and a float32 model returns it in
  float64 when x64 is enabled instead of a float32 total quantised at its own
  ulp (1 eV at 60k atoms), which stalled ASE line searches. Forces are unchanged.
- `ACECalculator(..., energy_reference="E0")` reports energies relative to the
  isolated atoms (`results["e0_offset"]` holds the subtracted constant). The
  large per-atom E0 otherwise limits the float64 resolution of the total and
  stalls energy-based line searches in tight relaxations of large cells.

## 0.1.2 (2026-10-03)

- Tutorials link the public [MLIP School](https://mlipschool.uk/) pages.
- `ace_jax.fit.pipeline.fit` refuses to run without float64 (`jax_enable_x64`),
  instead of fitting silently in float32. `aj fit` already enables it.

## 0.1.1 (2026-10-03)

- User docs: a Performance page (CPU float64, GPU float64/float32; SiGe and
  Cantor; every evaluator).
- Tutorials 6, 7 and 9, adapted from the MLIP school's E2, E3 and D notebooks:
  surfaces (coverage, repair and stable relaxations), automating curation
  (random, novelty and ace-jax's ARD-uncertainty selection), and bring your own
  data (GaAs demo). Their labels ship; `ace_jax.tutorials` gains the builders,
  `campaign` (descriptors, MD pools, novelty) and `curation` (the campaign loop).
- `e0="lsq"` (`aj fit --e0 lsq`) now fits E0 jointly with the readout: one
  column per species with a 1 eV prior around the least-squares E0, folded into
  E0 on export (isolated training atoms still pin their species; otherwise E0
  is a reference level that trades off against the basis). An energy
  offset the basis carries is absorbed instead of being paid as an energy error;
  on a five-element alloy with a one-channel embedding the test energy error
  falls from 1188 to 9 meV/atom. Every `e0="lsq"` fit changes slightly. The old
  behaviour is `e0="prefit"`, and ARD and POPS fits keep it.
- Fixed: a built basis keeps its smoothness prior when saved, so fits from a
  `BasisSpec` or `Basis` no longer print "gamma missing ... rebuilt"; the
  notice for older exports goes through the caller's `log`.
- `embedding="identity"` with fewer channels than elements is an error with an
  explanation (it used to fail with "zero embedding row"); embedding tables that
  make two elements indistinguishable (e.g. `d_max=1`) raise a warning.
- Tutorial 3, multi-element fits: categorical against embedded species bases on a
  five-element alloy. The school tutorials are renumbered 4, 5 and 8.

## 0.1.0 (2026-10-02)

First release on PyPI.

- Build ACE bases in Python (`aj basis`, `ace_jax.basis.build_basis`); the coupling
  coefficients come from the compiled `ace-jax-coupling` wheel, with no Julia.
- Fit linear ACE and hybrid ACE + GP models (`aj fit`, `ace_jax.fit.pipeline`):
  Bayesian linear regression with evidence-maximised noise and prior
  hyperparameters, a calibrated UQ ladder (MAP, Laplace, Pathfinder, VI, NUTS),
  POPS and ARD, learned radial bases (`--learn-radial`), `fit.yaml` run files, and
  `--solver lstsq` for plain least squares.
- Evaluate ACE `.npz` and PACE `.yace` models: `ACECalculator` and `GPCalculator`
  for ASE, `aj eval`, and `export_lammps` bundles for lammps-jax.
- Fit from extxyz files or lists of `ase.Atoms`; stress labels are converted to
  virials (`--stress-key`).
- Documentation and tutorials at <https://acesuit.github.io/ace-jax/>.
