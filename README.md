# RootWeave

RootWeave extracts and analyzes 3D soybean root architecture from point
clouds or voxel masks. It detects the taproot, tracks lateral roots inward,
classifies root order, and exports a root tree that can be visualized or
used for trait extraction.

Supported input formats:

- `.nii` / `.nii.gz` voxel masks
- `.ply` point clouds
- `.xyz` point clouds

## What It Does

Given a 3D root sample, RootWeave produces:

1. An automatically selected taproot crown and terminal endpoint.
2. A centered taproot path and radius profile.
3. A taproot volume mask.
4. Lateral-root tip seeds from a shrinking shell around the taproot.
5. Inward-tracked lateral paths.
6. A classified root-order tree with secondary, tertiary, and higher-order
   roots linked to their parents.
7. Per-root and whole-system traits such as length, angle, volume, surface
   area, mean radius, depth, width, and root counts.

## Install

```bash
git clone https://github.com/xuehai-zhou/RootWeave.git
cd RootWeave
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.9+ is recommended.

The main dependencies are `numpy`, `scipy`, `scikit-learn`, `networkx`,
`hdbscan`, `nibabel`, `open3d`, and `matplotlib`.

## Quick Start

The repository includes a small sample in `samples/`.

```bash
python run_pipeline.py B2T3G16S3 --no-viz
python visualize_result.py skl_res/B2T3G16S3.pkl
python compute_traits.py B2T3G16S3
```

For your own data:

```bash
cp /path/to/my_root.nii.gz samples/
python run_pipeline.py my_root --no-viz
python visualize_result.py skl_res/my_root.pkl
python compute_traits.py my_root
```

By default, results are saved to `skl_res/<sample>.pkl`, endpoint caches are
saved to `endpoints/<sample>_endpoints.json`, and traits are saved to
`traits/<sample>.json` plus `traits/<sample>.txt`.

## Automatic Taproot Endpoints

RootWeave automatically finds the phase-1 taproot endpoints. The detector
starts near the minimum-y crown cluster, enumerates downward candidate
skeleton paths, and scores each candidate using evidence such as trunk
dominance, thickness, gravity alignment, y-span, path length, trajectory/PCA
alignment, centeredness, lateral support, lateral drift, curvature, and
thicker off-path branches.

For NIfTI inputs, endpoint detection uses the raw voxel mask. For `.ply` and
`.xyz` inputs, RootWeave first voxelizes the loaded point cloud.

Saved endpoint files take precedence for reproducibility. To force a fresh
automatic endpoint run, provide a new endpoint path:

```bash
python run_pipeline.py my_root --endpoints /tmp/my_root_endpoints.json --no-viz
```

To use the interactive Open3D endpoint picker instead:

```bash
python run_pipeline.py my_root --manual-endpoints
```

## Command-Line Usage

```bash
python run_pipeline.py <sample-name-or-path> [options]
```

Common options:

```bash
python run_pipeline.py B2T3G16S3 --no-viz
python run_pipeline.py B2T3G16S3 --phase1-only
python run_pipeline.py B2T3G16S3 --manual-endpoints
python run_pipeline.py samples/B2T3G16S3.nii.gz -o /tmp/B2T3G16S3.pkl --no-viz
```

Selected configurable parameters are exposed as CLI flags, including voxel
size, NIfTI threshold, KNN size, shell sweep settings, graph classification
depths, and automatic endpoint settings. All parameters live in
[`rootweave/config.py`](rootweave/config.py) as a single `PipelineConfig`
dataclass.

## Pipeline Overview

RootWeave runs five main phases:

```text
Phase 1   Taproot centerline
          Automatic endpoint detection, Dijkstra path extraction, and
          iterative cross-sectional centering.

Phase 2   Taproot volume
          Radius profile R(t) and main-root volume mask.

Phase 3   Tip seed detection
          Shrinking-shell sweep around the taproot with KNN-graph cluster
          classification.

Phase 4   Inward tracking
          PCA-guided path tracking from each lateral tip toward the taproot
          or an already tracked parent root.

Phase 5   Classification and merge
          Attachment analysis labels paths as taproot-direct, split-extension,
          sibling-secondary, tertiary, or unknown, then merges split artifacts.
```

## Programmatic API

```python
from rootweave import PipelineConfig, run

config = PipelineConfig()
config.auto_endpoints = True
config.voxel_size = 0.003

result = run(
    "samples/B2T3G16S3.nii.gz",
    config=config,
    output_path="skl_res/B2T3G16S3.pkl",
    visualize=False,
)

for branch in result["classified_branches"]:
    parent = "taproot" if branch.parent_label is None else f"#{branch.parent_label}"
    print(
        f"#{branch.label} order={branch.order} parent={parent} "
        f"classification={branch.classification} nodes={len(branch.path)}"
    )
```

The standalone endpoint detector is also available:

```python
from rootweave import detect_taproot_endpoints

endpoint_result = detect_taproot_endpoints(binary_mask)
```

## Output Format

The saved pickle contains physical-coordinate outputs:

- `all_points`: full input cloud after loading and denormalization
- `taproot_path`: centered taproot centerline
- `main_root_points`: points assigned to the taproot volume
- `branch_paths`: raw inward-tracked lateral paths
- `classified_branches`: root-order tree after classification and merging
- `auto_endpoints`: automatic endpoint diagnostics, when auto-detect ran
- `config`: the `PipelineConfig` used for the run
- `norm_params`: normalization transform

Each classified branch has:

```python
{
    "label": int,
    "order": int,                     # 2=secondary, 3=tertiary, ...
    "classification": str,
    "parent_label": int | None,       # None means attached to taproot
    "path": list,                     # physical 3D coordinates
    "attachment_point": object | None,
    "attachment_index_on_parent": int | None,
    "absorbed_labels": list[int],
}
```

## Visualization

```bash
python visualize_result.py skl_res/B2T3G16S3.pkl
python visualize_result.py skl_res/B2T3G16S3.pkl --mode secondary
python visualize_result.py skl_res/B2T3G16S3.pkl --mode tertiary
python visualize_result.py skl_res/B2T3G16S3.pkl --mode raw
python visualize_result.py skl_res/B2T3G16S3.pkl --no-cloud
```

Visualization modes:

| Mode | Description |
| --- | --- |
| `classified` | Taproot, secondary roots, tertiary roots, and parent links |
| `secondary` | Secondary roots only, each with a distinct color |
| `tertiary` | Tertiary roots only, each with a distinct color |
| `raw` | Pre-classification branch paths |

## Trait Extraction

```bash
python compute_traits.py B2T3G16S3
python compute_traits.py skl_res/B2T3G16S3.pkl
```

Trait outputs are written to `traits/<sample>.json` and
`traits/<sample>.txt`. Per-root traits include length, angle to taproot,
angle to parent, absolute angle, volume, surface area, mean radius, node
count, root order, classification, and parent label. Summary traits include
taproot length, total root length, total root volume, total root surface
area, depth, width, and counts by root order.

## Repository Layout

```text
rootweave/              Core package
run_pipeline.py         Main command-line entry point
visualize_result.py     Open3D result viewer
compute_traits.py       Trait extraction from result pickle
samples/                Example input data
endpoints/              Cached endpoint selections
skl_res/                Pipeline result pickles
traits/                 Trait tables and JSON summaries
```

## Citation

If you find RootWeave useful in your research, please cite:

> Zhou, X., Yang, T., Xu, R., Bucksch, A., Dutilleul, P., Torkamaneh, D.,
> & Sun, S. (2025). 3D skeletonization and phenotyping for soybean root
> system architecture using a bio-inspired algorithm. *Computers and
> Electronics in Agriculture*, 239, 110890.
> https://doi.org/10.1016/j.compag.2025.110890

```bibtex
@article{ZHOU2025110890,
  title     = {3D skeletonization and phenotyping for soybean root system architecture using a bio-inspired algorithm},
  journal   = {Computers and Electronics in Agriculture},
  volume    = {239},
  pages     = {110890},
  year      = {2025},
  issn      = {0168-1699},
  doi       = {https://doi.org/10.1016/j.compag.2025.110890},
  author    = {Xuehai Zhou and Tianzi Yang and Rui Xu and Alexander Bucksch and Pierre Dutilleul and Davoud Torkamaneh and Shangpeng Sun},
  keywords  = {Plant phenotyping, 3D point cloud analysis, Adaptive path tracking, Root system segmentation, Individual root extraction},
}
```

## License

MIT. See [LICENSE](LICENSE).
