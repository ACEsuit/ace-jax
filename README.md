# ace-jax

[![PyPI](https://img.shields.io/pypi/v/ace-jax)](https://pypi.org/project/ace-jax/)
[![Docs](https://img.shields.io/github/actions/workflow/status/ACEsuit/ace-jax/docs.yml?branch=main&label=docs)](https://acesuit.github.io/ace-jax/)
[![Tests](https://img.shields.io/github/actions/workflow/status/ACEsuit/ace-jax/test.yml?branch=main&label=tests)](https://github.com/ACEsuit/ace-jax/actions/workflows/test.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/ACEsuit/ace-jax/blob/main/LICENSE)

Build, fit and evaluate **Atomic Cluster Expansion (ACE)** interatomic
potentials in Python with [JAX](https://docs.jax.dev), on CPU or GPU. One
`pip install` gives all of these functions.

**Documentation: <https://acesuit.github.io/ace-jax/>**. It contains the
installation, a quickstart, tutorials, how-to guides, and the CLI and API
reference.

## What it does

- **Build a basis and fit it with one command.** `aj fit --order 3
  --max-degree 10 --train train.xyz --out fit` builds the symmetry-adapted
  ACE basis and fits it. The `fit.yaml` file that it writes runs the fit
  again.
- **Bayesian fits.** Linear ACE uses Bayesian linear regression. The fit
  selects the energy, force and virial noise levels and the prior scale by
  maximising the evidence, so you do not set weights by hand.
    - An experimental hybrid ACE + Gaussian-process model
      (`--m-per-species` > 0) adds a calibrated set of uncertainty
      approximations (MAP, Laplace, Pathfinder, VI, NUTS). Most fits use
      the linear model, the default.
    - The linear model has POPS and ARD uncertainties.
    - ARD gives a conformally calibrated per-atom force uncertainty
      (`forces_std`, `forces_q`, a 3x3 `forces_cov`). `aj calibrate`
      recalibrates it on new labelled cells.
    - The fit can also learn the radial basis (`--learn-radial`).
- **Fast evaluation.** `ACECalculator` and `GPCalculator` are ASE
  calculators, fast enough for molecular dynamics. GP and ARD models also
  predict `energy_std` and `forces_std`. `export_lammps` deploys a model to
  LAMMPS with [lammps-jax](https://github.com/abhijeetgangan/lammps-jax).
  On CPUs, linear ACE runs in LAMMPS as a C++ kernel (`aj export --platform cpu`).
- **PACE potentials.** ace-jax loads, evaluates and writes pacemaker
  `.yace` files.
- **Data in, data out.** Training data is extended XYZ or a list of
  `ase.Atoms`. ace-jax converts stress labels to virials. `aj eval` writes
  predictions as extended XYZ, with an RMSE table for each configuration
  type.

## Install

```bash
pip install ace-jax
```

Extras: `"ace-jax[cuda]"` (CUDA 12 JAX), `"ace-jax[cuda13]"` (CUDA 13 JAX and `nvcc`
for the GPU kernel; NVIDIA driver 580 or later), `"ace-jax[gp]"` (the Pathfinder rung),
`"ace-jax[native]"` (C++ code on CPUs: a neighbour list and the kernel), `"ace-jax[lammps]"`
(LAMMPS export with lammps-jax) and `"ace-jax[jaxmd]"` (MD with JAX-MD).

To build a new basis, ace-jax needs the `ace-jax-coupling` wheel. This core
dependency is available for Linux x86_64 and aarch64, macOS arm64 and
Windows x64. On other platforms, fit and evaluate from an existing basis
file. See
[Installation](https://acesuit.github.io/ace-jax/installation/).

## Quickstart

Fit a linear ACE model to labelled data, check it on a test set, and evaluate it:

```bash
aj fit --order 3 --max-degree 10 --train train.xyz --test test.xyz \
    --e0 lsq --opt lbfgs --out fit
aj eval --model fit/model.npz --data test.xyz --out predictions.xyz
```

Use the fitted model from Python:

```python
import jax
jax.config.update("jax_enable_x64", True)

from ase.build import bulk
from ace_jax import ACECalculator

atoms = bulk("Si", "diamond", a=5.43, cubic=True)
atoms.calc = ACECalculator("fit/model.npz")
print(atoms.get_potential_energy(), atoms.get_forces())
```

The [Quickstart](https://acesuit.github.io/ace-jax/quickstart/) runs this on a
small silicon dataset. The
[tutorials](https://acesuit.github.io/ace-jax/tutorials/) are notebooks that run
on a laptop CPU. Some of them come from the
[MLIP School 2026](https://mlipschool.uk/). For coding
agents, [`skills/ace-jax/SKILL.md`](https://github.com/ACEsuit/ace-jax/blob/main/skills/ace-jax/SKILL.md)
is a compact usage guide.

## Performance and validation

Fits agree with the ACEfit design matrix and least-squares solution to 1e-8.
PACE evaluation agrees with the ML-PACE C++ code and python-ace. CI checks
both.

The [Performance page](https://acesuit.github.io/ace-jax/benchmarks/) gives
the benchmarks. On silicon, it compares the accuracy and the cost of ace-jax
with other interatomic potentials in LAMMPS. On a five-element alloy, it
compares the speed of ace-jax with ML-PACE and MACE.

The C++ and CUDA kernels calculate the product basis in coupled form. This
form, and many of the GPU methods in the kernels, come from Chuck Witt's
linear ACE pair style in [Symmetrix](https://github.com/wcwitt/symmetrix).

## Citing

If you use ace-jax in published work, cite these papers:

- R. Drautz, [*Phys. Rev. B* **99**, 014104 (2019)](https://doi.org/10.1103/PhysRevB.99.014104):
  the atomic cluster expansion.
- G. Dusson et al., [*J. Comput. Phys.* **454**, 110946 (2022)](https://doi.org/10.1016/j.jcp.2022.110946):
  the construction of the basis.
- W. C. Witt et al., [*J. Chem. Phys.* **159**, 164101 (2023)](https://doi.org/10.1063/5.0158783):
  ACEpotentials. ace-jax uses the same models and fits.

Cite these papers also, if you use the related functions:

- The calibrated force uncertainty (`--uq ard`): J. R. Kermode,
  [arXiv:2611.08678](https://arxiv.org/abs/2611.08678) (2026).
- POPS uncertainty (`--uq pops`): T. D. Swinburne and D. Perez,
  [*Mach. Learn.: Sci. Technol.* **6**, 015008 (2025)](https://doi.org/10.1088/2632-2153/ad9fce).
- A species-embedded basis (`--basis-embedding`): J. P. Darby et al.,
  [*Phys. Rev. Lett.* **131**, 028001 (2023)](https://doi.org/10.1103/PhysRevLett.131.028001).
- PACE `.yace` models: Y. Lysogorskiy et al.,
  [*npj Comput. Mater.* **7**, 97 (2021)](https://doi.org/10.1038/s41524-021-00559-9),
  and A. Bochkarev et al.,
  [*Phys. Rev. Materials* **6**, 013804 (2022)](https://doi.org/10.1103/PhysRevMaterials.6.013804).

[`CITATION.cff`](https://github.com/ACEsuit/ace-jax/blob/main/CITATION.cff)
has the full references.
[Licence and citation](https://acesuit.github.io/ace-jax/licence/) also
lists the software and models that ace-jax uses.

## Contributing

See [CONTRIBUTING.md](https://github.com/ACEsuit/ace-jax/blob/main/CONTRIBUTING.md)
for the development setup, tests and the reference-parity jobs. See the
[changelog](https://github.com/ACEsuit/ace-jax/blob/main/CHANGELOG.md) for
releases. ace-jax has the MIT licence and is part of [ACEsuit](https://github.com/ACEsuit).
