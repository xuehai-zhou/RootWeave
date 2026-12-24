# Reproduce the v3.0.0 demonstration

[Standalone viewer](RootWeave-v3.html) · [Rotating comparison](rootweave-v3.gif) · [Public input](../../samples/B2T3G16S3.nii.gz)

Choose **Skeleton** and select **Branch 10**. Its highlighted parents lead through **Branch 9** to the taproot. Drag to rotate, Shift-drag to pan, and scroll or pinch to zoom. The arrow keys rotate the scene when the canvas has focus. Press Home to reset.

The three views share one camera and one reconstruction. Their layout and colors follow the [author's research homepage](https://xuehai-zhou.github.io/).

- **Point cloud** shows the 75,972 downsampled points used by the v3 pipeline.
- **Skeleton** overlays the taproot and 24 classified laterals on a dimmed cloud.
- **Branches** colors each point by its nearest traced vertex. Colors repeat and identify local paths. They do not encode order, ground-truth tissue labels or confidence.

The archived [v3.0.0 example](https://github.com/xuehai-zhou/RootWeave/tree/v3.0.0) contains 18 secondary and six tertiary roots. The archived taproot length is 148.427 mm and the combined path length is 1,582.117 mm. This specimen was used during method development. It is a demonstration and provides no independent assessment of generalization.

## Rebuild the offline viewer

From the repository root, run these commands in an activated environment. The builder reads the shipped mask and saved endpoints and recomputes the v3 paths.

```bash
python -m pip install '.[v3]'
python examples/demo/build.py --output example-v3.html
```

The saved example used `PipelineConfig(arrival_factor=2.0)`. A plain v3 run defaults to 1.2. The demo sets 2.0 explicitly and leaves the library default unchanged. It encodes coordinates at 1/288 mm for display. Lengths use the original floating-point paths.

The viewer contains all data and requires no external assets. Edit the source in [examples/demo](../../examples/demo/) and regenerate the viewer. The animation and viewer illustrate v3. See the [v5.0 guide](../v5.md) to reconstruct the same mask with the current algorithm.
