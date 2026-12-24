"""Reconstruct a 3D root system from a NIfTI mask with the crown toward low J."""

import argparse
import json
from pathlib import Path

import nibabel as nib

from . import reconstruct_mask


def parser() -> argparse.ArgumentParser:
    """Use the mask alone by default, with optional calibration and crown overrides."""
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("mask", type=Path, help="3D NIfTI mask, foreground > 0")
    cmd.add_argument(
        "--crown",
        nargs=3,
        type=int,
        metavar=("I", "J", "K"),
        help="Use this zero-based foreground voxel as the crown",
    )
    cmd.add_argument(
        "--spacing",
        nargs=3,
        type=float,
        metavar=("DI", "DJ", "DK"),
        help="Override the voxel spacing in millimeters along each array dimension",
    )
    cmd.add_argument("--seed", type=int, default=5003, help="Base particle seed")
    cmd.add_argument(
        "-o",
        "--output",
        type=Path,
        help="New JSON file (default: <mask>.rootweave.json beside the input)",
    )
    return cmd


def main(argv=None) -> int:
    """Validate inputs, compute once and refuse to replace existing outputs."""
    cmd = parser()
    args = cmd.parse_args(argv)
    stem = args.mask.name.removesuffix(".gz").removesuffix(".nii")
    target = args.output or args.mask.with_name(stem + ".rootweave.json")
    if target.exists() or target.is_symlink():
        cmd.error(f"Choose a new output path. {target} already exists.")
    try:
        result = reconstruct_mask(
            args.mask, crown_ijk=args.crown, spacing=args.spacing, seed=args.seed
        )
        payload = json.dumps(result, allow_nan=False, separators=(",", ":"))
        with target.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    except (OSError, ValueError, RuntimeError, nib.filebasedimages.ImageFileError) as exc:
        cmd.error(str(exc))
    print(
        f"Crown {result['meta']['crown_ijk']} (IJK). Saved {len(result['branches'])} paths to {target}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
