"""Python bindings for GreensV4_GPU (Secomb lab): oxygen transport from a microvascular network into tissue,
by the Green's function method.

Units: lengths and diameters in um, flows in nl/min, PO2 in mmHg, oxygen concentrations in cm3 O2/cm3, tissue
consumption in cm3 O2/cm3/s, source strengths in (cm3 O2/cm3) * um3 / s (positive for oxygen leaving a vessel,
negative for tissue consumption), solubility-diffusivity product in cm3 O2/cm/s/mmHg. Indices in results are
0-based. Only oxygen as the single solute is supported (the compiled-in tissrate.cpp.dat).

Example::

    import greens

    network, boundary_po2 = greens.read_network("Network.dat")   # needs q and hd, as in the file
    result = greens.simulate(network, boundary_po2, device="gpu" if greens.has_gpu() else "cpu")
    print(result.converged, result.iterations, result.pmeant)     # mean tissue PO2 in mmHg
    greens.run_main("some_dir")  # or run the original file based pipeline
"""

import importlib.util
import os
import sys
from pathlib import Path

if sys.platform == "win32":
    # Python does not search PATH for the DLLs of an extension module; the cuBLAS DLL, which the extension loads
    # on the first GPU run only, is found through CUDA_PATH or the toolkit folder recorded at build time next to
    # the extension (a CPU-only build records none and needs no CUDA DLL).
    _roots = [Path(os.environ["CUDA_PATH"]) / "bin"] if os.environ.get("CUDA_PATH") else []
    _spec = importlib.util.find_spec("greens._greens")
    _recorded = Path(_spec.origin).with_name("_cuda_bin.txt") if _spec and _spec.origin else None
    if _recorded is not None and _recorded.exists():
        _roots.append(Path(_recorded.read_text().strip()))
    for _root in _roots:
        for _dir in (_root / "x64", _root):
            if _dir.is_dir():
                os.add_dll_directory(str(_dir))

from ._greens import has_cuda
from .model import (
    MAX_RESISTANCE_POINTS,
    Resistance,
    SoluteParams,
    read_network,
    write_network,
)
from .simulate import OxygenResult, has_gpu, run_main, simulate

__all__ = [
    "MAX_RESISTANCE_POINTS",
    "OxygenResult",
    "Resistance",
    "SoluteParams",
    "has_cuda",
    "has_gpu",
    "read_network",
    "run_main",
    "simulate",
    "write_network",
]
