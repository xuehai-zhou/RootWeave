# Development guide

Use a clean Python 3.11 environment for the tested configuration. From the repository root, install the core with the development tools.

```bash
python -m pip install -e '.[dev]'
ruff check .
ruff format --check .
python -m pytest -q
```

Use `python -m pip install -e '.[v3,dev]'` to work on the original taproot pipeline or rebuild the v3 example. The v5 crown detector uses scikit-image. Open3D is an optional dependency for v3.

## Responsibilities

- `rootweave/v5/config.py` holds immutable parameters for one reconstruction.
- `mask.py` reads NIfTI calibration and foreground voxels. `crown.py` and `_stem.py` select the crown using shared graph helpers in `rootweave/auto_endpoints.py`.
- `graph.py`, `tracking.py` and `hierarchy.py` implement physical adjacency, particle routes and order assignment.
- `geometry.py` measures distances. `quality.py` filters components and counts covered foreground centers.
- `engine.py` orchestrates the components. `cli.py` handles file inputs and outputs.
- The public v5 API is in `rootweave.v5`. Keep import-time behavior independent of local study directories, private manifests and optional v3 dependencies.

## Before a release

Run the public tests and exercise the installed wheel from outside the checkout. Check that a mask alone reproduces the sample crown, then test manual overrides, branch connectivity, calibration, seed isolation, coverage boundaries and overwrite protection. Retest the public v3 mask with its supplied endpoint file and recorded demo settings. Record any numerical change separately from formatting changes.

When changing the viewer, edit the source under `examples/demo/`. Format JavaScript and CSS with Prettier 3.10.3. Rebuild and test offline, including keyboard navigation, reduced motion, narrow screens and branch selection. Keep example data limited to the public specimen. Exclude caches, local study data and generated model outputs from the source release.
