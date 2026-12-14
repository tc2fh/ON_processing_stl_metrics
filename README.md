# ON_processing_stl_metrics

Blood flow and tissue oxygen in the vessels around the optic nerve, computed from a segmented vessel surface: surface
mesh, skeleton, flow network, flow regulation, oxygen field.

## What is where

| Folder | Content |
|---|---|
| `scripts/` | Command line tools: mesh decimation, cleanup and skeleton (`process_stl.py` runs the steps in order), pages of the largest bodies and trees (`export_*_html.py`, `visualize_*.py`), skeleton to flow network (`swc_to_netflow.py`), end boundaries (`set_end_boundaries.py`), vessel radii (`recompute_tree_radii.py`), oxygen runs (`oxygen_whole_tree.py`), regulation (`regulate_network.py`, `regulated_oxygen.py`), comparison pages (`oxygen_compare.py`), napari viewer (`view_netflow_napari.py`). Each file starts with its usage. |
| `netflow_py/`, `NetFlowV2/` | Python package `netflow`: bindings for Secomb's NetFlowV2 blood flow solver (submodule). |
| `greens_py/`, `GreensV4_GPU/` | Python package `greens`: bindings for Secomb's Green's function oxygen solver (submodule). |
| `oxygen_field/` | Oxygen solver on a uniform grid (GPU through CuPy), with capillary territories and nerve regions. |
| `greens_fft/` | Green's function oxygen solver with FFT, the reference for the grid solver. |
| `flow_regulation/` | Blood flow autoregulation (model of the Arciero group) on a vessel network. |
| `vessel_trace/` | Toolkit for tracing vessels in the image volume. |
| `cluster/` | Slurm job templates and helper scripts (`docs/cluster.md`). |
| `docs/` | Specs, modeling rules with their sources, findings and decisions. Start with `docs/oxygen_modeling_notes.md` and `docs/netflow_modeling_rules.md`. |
| `tests/` | pytest files, one per module or script. |

## Setup

```
git clone --recurse-submodules <this repository>
uv sync --group viewer
uv run --group viewer pytest -q -m "not slow"
```

Python 3.12 with [uv](https://docs.astral.sh/uv/). `netflow` and `greens` are compiled during the install (CMake and a
C++ compiler). The GPU parts need an NVIDIA GPU with the CUDA toolkit: `greens` is built with CUDA when the toolkit
is found (`GREENS_WITH_CUDA=OFF` builds it for the CPU only), and the grid solver uses CuPy (dependency group `gpu`,
part of `viewer`). Tests that need a GPU, or data that is not in the repository, are skipped when it is absent.

## Data

In the repository (folder `Harvard_Manual_Optic_decimated_1mfaces/`, lengths in micrometres):

| File or folder | Content |
|---|---|
| `netflow_two_bodies_radii2_ends/` | The two vessel bodies supplied by the posterior ciliary arteries as a skeleton (`tree.swc`, `tree.nodes.csv`, `tree.segments.csv`) and as a flow network with its boundary conditions (`Network.dat`, `RheolParams.dat`, `ContourParams.dat`, `end_boundaries.csv`, `end_boundaries.json`): 9,612 nodes, 9,610 segments, 2 inlets, 405 outlets. |
| `two_bodies_end_labels.csv` | The labelled vessel ends (inlet, closed) that `scripts/set_end_boundaries.py` reads. |
| `Harvard_Manual_Optic_decimated_1mfaces.bodies_1_3_by_area.stl` | Surface mesh of the two bodies (155,732 faces; bodies 1 and 3 by surface area of the decimated vessel surface), with a page that shows them in a browser (`.html`) and a small report (`.json`). Written by `scripts/export_selected_bodies_html.py`. |
| `nerve_regions.npz` | Segmentation of the optic nerve as a label volume: 3 core, 2 gap, 1 sheath, 0 everything else, with voxel size, origin and axis order (`scripts/nerve_regions.py`, `docs/nerve_regions_spec.md`). |

Not in the repository, because of their size: the image volumes (`.ims`), the full vessel surface, the masks the
nerve labels were made from, the single-tree networks and every saved oxygen run. The code looks for them in two
places:

- Other files of `Harvard_Manual_Optic_decimated_1mfaces/` (networks, runs): inside the repository, not under
  version control.
- The data folder (written `<data>` in the docs): the folder the environment variable `LIVINGEYE_DATA` names, or,
  when it is not set, the folder two levels above the repository (the layout `<data>/processing_stl/<repository>`).
  It holds the image volumes and `nerve_outline_trial/`.

Other names in the docs: `<work>` is the work folder on the cluster (`cluster/config.sh`), `<scratchpad>` in
`docs/agent_briefs/` is a temporary folder of the session that wrote the brief.

## Cluster

Copy `cluster/config.example.sh` to `cluster/config.sh` and fill in your ssh host name, work folder and Slurm
account. `docs/cluster.md` has the steps. The job templates name the partitions and modules of Rivanna (University of
Virginia).
