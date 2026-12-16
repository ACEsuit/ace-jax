# Fit energy differences (derived rows)

A potential fitted to total energies can still get an energy difference
wrong: a defect formation energy, the energy of one phase against another,
or a binding energy. Each of these is a fixed linear combination of training
energies. `aj fit --derived rows.json` fits such combinations as extra
energy rows, with weights you choose.

A derived row i is

    D_i = sum_k c_ik E_k,    target  y_i = sum_k c_ik E_k(label)

over training configurations k. Its residual is weighted by w_i / sigma_E, as
an ordinary energy row is weighted by its w_E / sigma_E. The rows have no
hyperparameter of their own.

## The rows file

```json
{"id_key": "config_id",
 "rows": [
   {"group": "E_vacancy", "of": "vac_017", "terms": [["vac_017", 1.0], ["bulk_003", -0.98], ["bulk_011", -0.98]]},
   {"group": "E_vacancy", "of": "vac_018", "terms": [["vac_018", 1.0], ["bulk_003", -1.96]], "weight": 0.2}
 ],
 "sha256": "..."}
```

- `id_key`: the `info` key that names each training configuration. Set it to
  `null` to use 0-based indices into the training file instead. Indices break
  silently when the file is reordered, so prefer an id key.
- `of`: the configuration the row belongs to. A jackknife cluster that leaves
  out this configuration (`--uq ard`) leaves out the row too, and an ARD
  hold-out subset keeps the row only if it keeps this configuration. The
  other configurations in `terms` are always available to the row.
- `weight`: optional. It defaults to the `of` configuration's own energy
  weight w_E.
- `sha256`: optional, the SHA-256 of the training file. If present, the fit
  refuses a training file that does not match.
- The one-body terms must cancel: sum_k c_ik N_k(Z) = 0 for every species Z,
  to 1e-9. Otherwise the row would fit E0 rather than an energy difference.
  A row that is meant to keep them sets `"allow_e0": true`.

`ace_jax.fit.derived` writes such files. Use `write_rows` for the file, and
the helpers to build C:

- `knn_reference` gives a bulk reference: the mean per-atom energy of the k
  nearest pool cells in volume per lattice site and in a thermal coordinate.
- `difference_rows` gives defect minus reference.
- `intercept_rows` gives the OLS intercept of a group's rows regressed on a
  thermal coordinate (a zero-temperature extrapolation).

## Fitting

```bash
aj fit --train train.xyz --test test.xyz --derived rows.json --out fit
```

`derived.json` in the output directory reports each group's rows: the
number, the sum of w^2, and the bias, rms and maximum of the residuals
(label minus model, in eV) at the served mean. The log prints the same.

The rows enter the energy factor of the linear arm's QR statistics. The
evidence, MAP, posterior, `--uq ard` and its PRESS jackknife all see them.
`--derived` therefore needs `--train` (not `--data`), and the linear arm with
`--uq blr` or `ard`, `--lml-solver qr` or `svd`, float64 rows and one device.
It is not available with `--learn-radial`, `--sigma-type` or `--solver
lstsq`. These combinations are refused at validation.

## Reweighting groups of rows

`aj reweight` changes the weights of groups of rows after a fit. It keeps
the hyperparameters of the finished run.

1. Fit the benchmark model without the derived rows.
2. Write the derived rows of the groups to reweight.
3. Write a plan file: the sets of groups, their tolerances and the rules.
4. Run the reweighting.

```bash
aj reweight fit --derived rows.json --plan plan.json --out rw
aj reweight export rw SET:3 --out fit_set3
```

A group is a derived-row group, or the virial rows of one config_type
(`V_<config_type>`). Each iteration multiplies the weight of each group by
its error ratio to the power `gamma`. The command validates each iteration
on folds of whole runs of the reweighted configurations. A guard of other
training configurations stops the iterations when their validation error
increases too much.

`reweight.json` records the plan's sha256, the full history of each set and
the selected iterations. `aj reweight export` writes the model of one
iteration as a run directory.

To get the uncertainty of an iteration, add `--uq ard` to the export:

```bash
aj reweight export rw SET:3 --out fit_set3 --uq ard
```

The export then writes `posterior.npz`, as `aj fit --uq ard` does. The
posterior uses the rows of that iteration, with their weights. It keeps the
hyperparameters of the finished run, so its mean is the coefficients of the
iteration. Each jackknife cluster is one whole training configuration. Use
`--ard-cluster-by` to group configurations, for example by MD run.
