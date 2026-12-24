# RootWeave

RootWeave reconstructs the 3D architecture of soybean root systems from segmented CT scans. It traces root centerlines, maps where branches connect and assigns each branch an order.

[![RootWeave v3 reconstruction of a rotating soybean root shown as a point cloud, a skeleton and points colored by branch](docs/demo/rootweave-v3.gif)](docs/demo/RootWeave-v3.html)

## How RootWeave v5.0 works

**A single 3D mask is enough.** RootWeave detects the root crown automatically and reconstructs the whole branching system before identifying the main axis. No taproot endpoint is required.

1. **Locate the crown.** RootWeave compares the thickness and continuity of upper root segments to find the stem base.
2. **Find candidate tips.** RootWeave measures the shortest distance through root tissue to the crown. During geodesic boundary shrinkage, it sweeps inward from the farthest points. Regions that persist long enough before merging mark candidate tips.
3. **Reconstruct the branching topology.** Particles trace paths from the tips toward the crown. RootWeave joins shared segments and uses direction, thickness and length at each fork to assign parent branches and branch orders.

The JSON output stores each centerline in millimeters, along with its branch order and the point where it joins its parent.

## Get started

After [installation](docs/v5.md), run `rootweave-v5 plant.nii.gz` on your 3D root mask. RootWeave saves the skeleton as a JSON file alongside the mask.

## Citation

Zhou et al. (2025). [3D skeletonization and phenotyping for soybean root system architecture using a bio-inspired algorithm](https://doi.org/10.1016/j.compag.2025.110890). *Computers and Electronics in Agriculture*, 239, 110890.

[BibTeX](docs/v3.md#citation) · [Contributing](CONTRIBUTING.md) · [MIT license](LICENSE)
