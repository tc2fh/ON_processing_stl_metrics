# Literature brief 2: fast methods mathematically equivalent to the Green's function method

Read `lit_common.md` in this folder first. The owner asks for "other mathematical methods that would help solve our
time/compute complexity problem using equivalent mathematics to the underlying Green's method".

The algorithm as implemented (read `GreensV4_GPU/README.md`, skim `greens.cpp` and `tissueGPU1.cu` to
`tissueGPU4.cu`; reference: Secomb, Hsu, Park, Dewhirst, Ann Biomed Eng 2004): vessels are line sources (N_v vessel
points, dense N_v x N_v vessel-vessel matrix `gvv`); tissue is a regular grid of point sinks with Michaelis-Menten
consumption (N_t points, a hull subset of the box); the potential is the free-space Laplace Green's function in an
infinite domain plus a constant g0 fixed by total mass balance; the tissue-tissue interaction is an all-pairs sum
using a lookup table indexed by integer grid offsets. Cost per iteration O(N_t^2 + N_t N_v + N_v^2). Targets:
N_t about 14 million (50 um) to 214 million (20 um), N_v about 1e4 to 1e5, one 32 GB GPU, a Python project on Windows
(Docker and WSL available).

1. Which fast summation methods apply directly while keeping the same mathematics (same kernel, sources and sinks,
   same answer up to a controllable tolerance)? Cover at least:
   (a) FFT-based convolution on the regular tissue lattice (zero-padded FFT, Hockney-Eastwood free-space solvers,
       James' method, the Vico-Greengard-Ferrando 2016 truncated-kernel spectral free-space solver), including the
       complication that tissue points are only a subset of the box;
   (b) fast multipole and kernel-independent FMM (Greengard-Rokhlin; Ying-Biros-Zorin; PVFMM, exafmm/exafmm-t, FMM3D)
       for vessel-tissue and vessel-vessel sums at off-grid points, with GPU support status;
   (c) Barnes-Hut and treecodes (for example BaryTree and GPU barycentric treecodes);
   (d) particle-mesh, P3M and Ewald-type splitting, non-uniform FFT (FINUFFT, cuFINUFFT) for off-grid vessel points;
   (e) hierarchical matrices (H, H2, HODLR, HSS; H2Lib, hmat-oss, STRUMPACK, HiCMA) and low-rank compression or ACA
       of the dense vessel-vessel matrix, including preconditioning the dense solve;
   (f) anything else relevant (multilevel summation, fast Gauss transform, domain decomposition of Green's methods).
   For each: asymptotic cost, accuracy control, memory, maturity of GPU implementations and usability from Python on
   Windows or in Docker/WSL, which of the three sums it replaces, and an estimate of time per iteration at
   N_t = 14 million and 214 million (say clearly when the estimate is yours).
2. Has anyone already accelerated Secomb's method or an equivalent line-source and point-sink oxygen formulation?
   Search later Secomb-group work (for example Celaya-Alcala et al. 2021 on extensive cortical networks; the
   time-dependent Green's method), fast multipole or FFT versions of vascular oxygen models, hybrid Green's function
   and finite-difference approaches, related boundary-integral and slender-body literature. Report the scale reached
   and how.
3. Screened formulations: splitting M(P) = k P + (M(P) - k P) so the linear part uses the screened (modified
   Helmholtz, Yukawa) Green's function exp(-r/L)/(4 pi D r), which decays and legitimizes truncation. Is this done in
   the oxygen literature? Pros and cons against the infinite-domain Laplace kernel with the g0 constant. Is it still
   equivalent mathematics?
4. Recommendation: rank the options for our case, what to prototype first, what could go wrong. Be explicit about
   where the Green's formulation itself (line sources thinner than the grid while our vessels are 12 to 805 um wide,
   infinite domain) stays the limiting factor regardless of fast summation.
