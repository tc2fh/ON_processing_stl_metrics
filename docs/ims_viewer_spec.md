# Spec: Imaris (.ims) imaging and label layers in the napari viewer

Status: approved decisions D5 (read .ims in place), D6 (3D overview plus full-resolution ROI box)
and D7 (label volume as a layer) from `.lavish/netflow-napari-spec.html`. Written 2026-11-16.

## Goal

Scroll through the 300+ GB multichannel lightsheet volumes in 2D, toggle channels, and see them in
3D together with the existing mesh, skeleton and NetFlow layers, without converting or copying the
files and without loading them into memory.

## Measured facts about the files (2026-11-16)

| | Image (`F29_74 ... Sbg_Dcv_imaris_p_0.ims`, 339 GB) | Label (`stl_8bit/Result.to-labelfield-8_bits0000.ims`, 227 MB) |
|---|---|---|
| Layout | HDF5: `DataSet/ResolutionLevel L/TimePoint 0/Channel C/Data` | same |
| Channels, type | 3, uint16 | 1, uint16, values 0 and 1 (a binary mask) |
| Level 0 size (x, y, z) | 11487 x 5111 x 1864 | 3840 x 2967 x 1814 |
| Extent (um) | 0 to 29537.7, 13142.4, 11184 | 0 to 23040, 17802, 10884 |
| Voxel (um) | 2.571 x 2.571 x 6.0 | 6 x 6 x 6 |
| Levels | 0 to 6, each about half the previous (not exactly) | 0 to 6 |
| Chunks | 32 x 128 x 128 (z, y, x), gzip level 2, no shuffle | same, but 64-cubed variants at levels 4 to 6 |

- Level k is the 2x binning (mean) of level k - 1 from the origin, per axis; the odd remainder is dropped
  (11487 -> 5743) and Imaris sometimes skips an axis (factor 1). So level k has a whole-number factor
  F_k (the cumulative product of round(size k-1 / size k)) and voxel size = level 0 voxel size * F_k. It is
  NOT a stretch of the full extent over the level's size (measured on the real files: correlation with the
  2x binning 0.96 to 0.9997, with the stretch 0.48 to 0.88; a stretch drifts 16 um at the far end of level 3
  and 80 um at level 5).
- Datasets are padded to whole chunks (level 0 is stored as 11520 x 5120 x 1888). The true size is
  in the `ImageSizeX/Y/Z` attributes of each channel group and must be used to crop.
- Metadata values are stored as arrays of single bytes and must be joined into strings.
- Per channel: `Color` ("r g b", 0 to 1), `ColorRange` ("low high"). Channel names are not set.
- The label file's extents match the F24 image, not the F29 image the meshes come from. The viewer
  places every file by its own extents; it does not register files to each other.
- Read speed for 200 full-resolution chunks (one screen of one channel): h5py slicing 0.59 s;
  raw chunk read 0.10 s plus zlib decode 0.58 s serial or 0.07 s on 16 threads. h5py holds a global
  lock, so only the raw-read-then-decode-in-threads path is parallel.
- A whole level 3 channel (1435 x 638 x 233, 0.5 GB padded) reads in 1.1 s single threaded.

## Design

### `scripts/ims_io.py` (no napari, no Qt)

- `ImsFile(path)`: opens the file read-only and exposes `extent_min`, `extent_max` (um, zyx),
  `channels` (color, color range, name) and `levels`.
- `ImsFile.level(channel, level)` returns a lazy array-like (`shape`, `dtype`, `ndim`, `size`, `chunks`,
  `__getitem__`, `__array__`), which napari can use directly as one level of a multiscale layer. Its `shape`
  is the virtual size level 0 size / F_k rounded to the nearest whole number (the smallest far-edge error) because napari derives its downsample factor from shape 0 /
  shape k; voxels beyond the true `ImageSize` read as zero. A dense read larger than 16 GiB is refused.
- Reading: a slice request is mapped to chunk indices; missing chunks are read raw with
  `read_direct_chunk` (serialized by a lock) and decompressed with zlib on a thread pool; chunks
  not gzip-only fall back to plain h5py slicing. Decompressed chunks go into one shared LRU cache
  with a byte budget (default 16 GB, the machine has 135 GB).
- Coordinates: Imaris voxel i is centered at `ExtMin + (i + 0.5) * voxel`. For each level,
  `scale = level 0 voxel * F_k` and `translate = ExtMin + scale / 2`. Napari places level k exactly given its
  factor shape 0 / shape k (which is within one voxel of F_k over the whole volume, and under one level 0 voxel
  on the real files).

### `scripts/ims_napari.py`

- `add_ims_image(viewer, ims, overview_level)`: one multiscale Image layer per channel, colored
  from the file, contrast from `ColorRange`, additive blending, `projection_mode="none"` (the viewer's z
  margins would otherwise make every 2D slice read and average all planes). The pyramid handed to napari is
  truncated at `overview_level` (default 3). Napari renders 3D from the last level it is given, so
  this one setting is the "3D quality": level 3 is 0.5 GB per channel, level 2 is 3.4 GB. That last level is
  read once into memory (napari would reread a lazy level on every re-slice).
- `add_ims_labels(viewer, ims)`: one multiscale Labels layer.
- `ImagingPanel` dock widget: 3D quality selector (levels 2 to 5; the new overview level is read on a
  background thread with progress and Cancel), cache usage, "Load view as 3D ROI" and "Clear ROI".
- ROI: takes the field of view of the current 2D view and a z thickness around the current slice,
  picks the finest level whose box fits a voxel budget (default 1e9 voxels per channel), reads it
  on a background thread, and adds one in-memory Image layer per channel named "ROI ...". Progress
  is shown and the load can be cancelled.
- Alt+1 to Alt+9 toggle the visibility of the image channels (plain digits belong to the active layer's mode keys).
- 2D scrolling uses napari's asynchronous slicing so the slider does not block on disk reads.

### Viewer command line

`scripts/view_netflow_napari.py` gains `--image FILE.ims` and `--labels FILE.ims` (both
repeatable). Everything stays in one viewer, in um, zyx order.

## Tests

A small synthetic .ims file written by the tests (padded chunks, levels that are real 2x binnings of
level 0 with odd sizes, gzip, byte-array attributes) covers: metadata, virtual shapes and zero padding,
cross-level registration of bright blocks (also through napari's own factors and transforms), slicing
against a NumPy reference for arbitrary slices (also under NAPARI_ASYNC=1), the cache budget and LRU
order, the raw gzip and h5py paths, concurrency, layer creation, keys, quality change, ROI selection and
cancel, and the viewer's 2D requests under its z margins. One optional test reads the real file.

## Out of scope

- Converting to another format. If 2D scrolling at full zoom is not smooth enough, this is the
  fallback to revisit.
- Registration between acquisitions (F24 vs F29).
- Time series (the files have one time point).
- Painting or editing labels.

## Open choices made without asking (say if you want them changed)

1. One viewer for everything instead of the separate `view_ims_napari` command sketched in the
   original spec.
2. Our own chunk reader instead of dask plus h5py, because of the 8x decode speedup measured above.
3. `h5py` is added to the `viewer` dependency group.
