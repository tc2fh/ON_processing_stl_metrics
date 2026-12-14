"""Builds the nerve region label file of the whole-tree oxygen solve (docs/nerve_regions_spec.md) from the three
masks of the nerve outline: core_mask.npy, gap_mask.npy and sheath_mask.npy (bool, axes x, z, y of the imaging grid).

Run:  python -m scripts.nerve_regions [--masks DIR] [--out FILE.npz]
(--masks defaults to the folder nerve_outline_trial of the data folder, see MASKS below.)

The output is one compressed npz that `oxygen_field.region_labels` reads:
  labels      uint8, axes (x, y, z) (the masks' (x, z, y) transposed), 3 core, 2 gap, 1 sheath, 0 everything else;
  voxel_size  um per axis of `labels` (x, y, z);
  origin      um, low corner of voxel (0, 0, 0): voxel i covers [i, i + 1) * voxel_size, in the tree's coordinates;
  axis_order  "xyz";
  sha256_core, sha256_gap, sha256_sheath  SHA-256 of the three input files (the masks may be regenerated: rerun).
The masks must not overlap. The folder of the default output is not under version control. Voxel size, axis order,
shape and origin are read from core_mask_info.json and sheath_mask_info.json in the mask folder (the gap mask is
described by the latter); the program stops if they disagree or the axis order is not (x, z, y).

With --rim-exclusion FILE (bool [frames, 360], True = exclude that part of the outline; frame = index along x, degree
about the core centre line of the frame, 0 = +y and 90 = +z, each degree standing for [d - 0.5, d + 0.5)) the file also
holds `rim_excluded` (uint8, same grid and axes as `labels`): 1 for a voxel whose frame and whose angle about
that frame's centre (--centre-line, default core_centre_line_um.npy in the mask folder, [frame] = (z, y) um) are
excluded; with `sha256_rim_exclusion` and `sha256_centre_line`. The runner reports the core depth profile also without
the core surface that borders excluded voxels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

# The nerve outline is too large for the repository. It lies in the data folder: the one the environment variable
# LIVINGEYE_DATA names, otherwise the folder two levels above the repo (<data>/processing_stl/<repo>).
MASKS = Path(os.environ.get("LIVINGEYE_DATA") or Path(__file__).resolve().parents[1].parent.parent)
MASKS = MASKS / "nerve_outline_trial"
OUT = Path(__file__).resolve().parents[1] / "Harvard_Manual_Optic_decimated_1mfaces" / "nerve_regions.npz"
CODES = {"sheath": 1, "gap": 2, "core": 3}


def main(argv: list[str] | None = None) -> dict:
    """Read the masks, check them and write the label file.

    Args:
        argv: Arguments (default: sys.argv[1:]): --masks DIR (folder of the three masks), --out FILE.npz.

    Returns:
        Dict with the labelled volume in mm3 of each region ("core", "gap", "sheath").

    Raises:
        SystemExit: With a one-line message if a mask is missing, has the wrong shape or dtype, or the masks overlap.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--masks", type=Path, default=MASKS, help="folder with the three mask .npy files")
    parser.add_argument("--out", type=Path, default=OUT, help="label file to write (.npz)")
    parser.add_argument("--rim-exclusion", type=Path, help="bool [frames, 360] file, True = exclude (see above)")
    parser.add_argument("--centre-line", type=Path, help="core centre line (z, y) per frame (um) for --rim-exclusion")
    args = parser.parse_args(argv)
    infos = []
    for name in ("core", "sheath"):
        path = args.masks / f"{name}_mask_info.json"
        if not path.is_file():
            raise SystemExit(f"missing {path}")
        info = json.loads(path.read_text(encoding="utf-8"))
        infos.append((info["axis_order"], info["shape"], info["pixel_um"], info["origin_um"]))
    if infos[0] != infos[1]:
        raise SystemExit(f"core_mask_info.json and sheath_mask_info.json disagree: {infos[0]} against {infos[1]}")
    axes, shape_xzy, pixel, origin_xzy = infos[0]
    if axes != ["x", "z", "y"]:
        raise SystemExit(f"the masks must have axis order x, z, y, not {axes}")
    shape_xzy = tuple(shape_xzy)
    voxel_xzy = tuple(pixel[a] for a in axes)
    labels = np.zeros(shape_xzy, dtype=np.uint8)
    hashes, volumes = {}, {}
    voxel_mm3 = np.prod(voxel_xzy) * 1e-9
    for name, code in CODES.items():
        path = args.masks / f"{name}_mask.npy"
        if not path.is_file():
            raise SystemExit(f"missing mask {path}")
        mask = np.load(path)
        if mask.dtype != bool or mask.shape != shape_xzy:
            raise SystemExit(f"{path} must be bool of shape {shape_xzy}, not {mask.dtype} {mask.shape}")
        if (labels[mask] != 0).any():
            raise SystemExit(f"the {name} mask overlaps another mask")
        labels[mask] = code
        hashes[f"sha256_{name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
        volumes[name] = float(mask.sum()) * voxel_mm3
    extra = {}
    if args.rim_exclusion is not None:
        centre_file = args.centre_line or args.masks / "core_centre_line_um.npy"
        flags, centres = np.load(args.rim_exclusion), np.load(centre_file)
        if flags.dtype != bool or flags.shape != (shape_xzy[0], 360) or centres.shape != (shape_xzy[0], 2):
            raise SystemExit(
                f"--rim-exclusion must be bool {(shape_xzy[0], 360)} and the centre line {(shape_xzy[0], 2)}, not "
                f"{flags.dtype} {flags.shape} and {centres.shape}"
            )
        z = origin_xzy[1] + (np.arange(shape_xzy[1]) + 0.5) * voxel_xzy[1]
        y = origin_xzy[2] + (np.arange(shape_xzy[2]) + 0.5) * voxel_xzy[2]
        rim = np.zeros(shape_xzy, dtype=np.uint8)
        for frame in range(shape_xzy[0]):
            angle = np.degrees(np.arctan2(z[:, None] - centres[frame, 0], y[None, :] - centres[frame, 1]))
            rim[frame] = flags[frame][np.rint(angle).astype(int) % 360]
        extra = {
            "rim_excluded": np.ascontiguousarray(rim.transpose(0, 2, 1)),
            "sha256_rim_exclusion": hashlib.sha256(args.rim_exclusion.read_bytes()).hexdigest(),
            "sha256_centre_line": hashlib.sha256(Path(centre_file).read_bytes()).hexdigest(),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out, labels=np.ascontiguousarray(labels.transpose(0, 2, 1)), **extra,
        voxel_size=np.array([voxel_xzy[0], voxel_xzy[2], voxel_xzy[1]]),
        origin=np.array([origin_xzy[0], origin_xzy[2], origin_xzy[1]], dtype=float), axis_order="xyz",
        **hashes,
    )  # fmt: skip
    print(f"wrote {args.out}: " + ", ".join(f"{k} {v:.1f} mm3" for k, v in volumes.items()))
    return volumes


if __name__ == "__main__":
    main()
