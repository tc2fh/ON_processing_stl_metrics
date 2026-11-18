"""Python bindings for NetFlowV2 (Secomb lab): steady blood flow in microvascular networks.

Example::

    import netflow

    network = netflow.Network.from_file("Network.dat")
    params = netflow.RheolParams.from_file("RheolParams.dat")
    result = netflow.simulate(network, params, solver="direct")
    print(result.converged, result.iterations)
    print(result.nodpress.min(), result.nodpress.max())      # mmHg
    print(np.nanmean(result.tau), np.nanmean(result.velocity))  # dyn/cm2, mm/s
    result.network.to_file("NetworkNew.dat")
    netflow.run_main("some_dir")  # or run the original file based pipeline
"""

from ._netflow import (
    analyzenet,
    analyzeresults,
    array_names,
    cmgui,
    dishem,
    dishem_generalized,
    flow,
    flowtest,
    get_array,
    get_echo,
    get_scalars,
    get_workdir,
    histogram,
    input,
    last_output,
    live_allocations,
    picturenetwork,
    putrank,
    reset,
    set_array,
    set_contour_plane,
    set_echo,
    set_network,
    set_params,
    set_scalar,
    set_workdir,
    setuparrays1,
    solve,
    stage,
    viscor,
    write_exelem_header,
    write_exnode_header,
    writeflow,
)
from .model import Network, RheolParams
from .simulate import FlowResult, run_main, simulate

__all__ = [
    "FlowResult",
    "Network",
    "RheolParams",
    "analyzenet",
    "analyzeresults",
    "array_names",
    "cmgui",
    "dishem",
    "dishem_generalized",
    "flow",
    "flowtest",
    "get_array",
    "get_echo",
    "get_scalars",
    "get_workdir",
    "histogram",
    "input",
    "last_output",
    "live_allocations",
    "picturenetwork",
    "putrank",
    "reset",
    "run_main",
    "set_array",
    "set_contour_plane",
    "set_echo",
    "set_network",
    "set_params",
    "set_scalar",
    "set_workdir",
    "setuparrays1",
    "simulate",
    "solve",
    "stage",
    "viscor",
    "write_exelem_header",
    "write_exnode_header",
    "writeflow",
]
