# Read-Only Audit: Green's Function Oxygen Solvers (`GreensV4_GPU`, `greens_py`, `greens_fft`)

Date: 2026-11-29  
Scope: Independent read-only code and mathematical audit of upstream `GreensV4_GPU/`, Python bindings `greens_py/`, and FFT-accelerated reimplementation `greens_fft/`, with brief context against the working finite-volume solver `oxygen_field/`.  
No source code or tests were modified by the audit itself. All numerical checks of the audit were run on CPU only (`OMP_NUM_THREADS=2`).

**Update of 2026-11-29 (fix pass).** Every item of Section 4 was reproduced again before anything was changed (CPU, and GPU for item 3). Items 1, 2, 5, 6 and 11 are fixed, item 4 is documented, item 3 did not reproduce as a wrong result and was not changed, items 7 to 10 are known limits that stay. Each item below carries a **Status** line, corrections to the original text are marked "Correction", and Section 7 lists what changed and where. The "diamond network" of the reproduced numbers is `_network()` of `tests/test_greens.py` (6 segments of 8 um, hematocrit 0.4, box 200 x 200 x 100 um, grid 8 x 8 x 4, inlet 60 mmHg); the first version of this document did not say so. File and line references to `greens_fft/problem.py` and `greens_fft/solver.py` in Sections 1 to 4 are those of the code before the fixes (the fixes moved the lines of `problem.py` by about 20).

---

## 1. Mathematical Model (Derived from the Code)

Both `greens_py/` (which compiles `GreensV4_GPU/` directly) and `greens_fft/` implement the steady-state Green's function method of Secomb et al. (2004) / Hsu & Secomb (1989) for oxygen transport from a 1D microvascular network into a 3D (or 2D in upstream) tissue domain embedded in an infinite medium.

### 1.1 Governing Equations

**Tissue diffusion and reaction (`GreensV4_GPU/greens.cpp`, `tissrate.cpp.dat`):**  
In the tissue region Omega, steady-state oxygen partial pressure `P(x)` (mmHg) satisfies the reaction-diffusion PDE:

```
D * alpha * laplacian(P(x)) = -M(P(x))
```

where `M(P) <= 0` is the net rate of oxygen production (negative for consumption) per unit tissue volume (`cm3 O2 / cm3 / s`). In `GreensV4_GPU/tissrate.cpp.dat:11-15` (and `greens_fft/problem.py:358-368`), `M(P)` is Michaelis-Menten consumption clipped at zero for negative `P`:

```
M(P) = -M0 * P / (P + Pcr)    for P >= 0
M(P) = 0                      for P < 0
```

with derivative `M'(P) = -M0 * Pcr / (P + Pcr)^2` for `P > 0` (`tissrate.cpp.dat:15` sets `M'(0) = 0`; `greens_fft/problem.py:354-356` uses `P >= 0`, giving the right derivative `-M0 / Pcr` at `P = 0`).

**Blood oxygen content, Hill saturation, and hematocrit (`GreensV4_GPU/blood.cpp`, `input.cpp:102-106`, `oxygen_field/physics.py:28-135`):**  
Total blood oxygen concentration `C(P, Hd)` (`cm3 O2 / cm3 blood`) combines hemoglobin-bound oxygen (proportional to discharge hematocrit `Hd`) and dissolved plasma/blood oxygen (solubility `alphab`):

```
C(P, Hd) = cs * Hd * S(P) + alphab * P
S(P)     = P^n / (P^n + P50^n)    for plow <= P < phigh
```

To avoid singular derivatives near `P = 0` and overflow at high `P`, upstream (`input.cpp:102-106`, `blood.cpp:142-164`) replaces the Hill term with piecewise linear extensions outside `[plow, phigh] = [0.1 * P50, 5.0 * P50]`:

- `P < 0`: `C(P, Hd) = alphab * P`, `dC/dP = alphab`.
- `0 <= P < plow`: `C(P, Hd) = (clowfac * Hd / plow + alphab) * P`, where `clowfac = cs * S(plow)`. Continuous at `P = 0` and `P = plow`, but **not C^1 at `plow`**: the slope jumps by a factor of `2.309` for default `P50 = 40.2, n = 2.59` (verified numerically: left slope `1.7909e-4`, right slope `4.1357e-4` at `Hd = 0.45`).
- `plow <= P < phigh`: exact Hill curve `C(P, Hd) = cs * Hd * S(P) + alphab * P`.
- `P >= phigh`: tangent linear continuation `C(P, Hd) = (chighfac + (P - phigh) * pphighfac) * Hd + alphab * P`, which is **C^1 at `phigh`** (verified numerically: left/right slope ratio `1.000000`).
- Pure plasma (`Hd < 1e-6` in `blood.cpp:28` and `oxygen_field/physics.py:110`): `P = C / alphab`, `dC/dP = alphab`.

**Convective transport along vessels (`GreensV4_GPU/putrank.cpp`, `convect.cpp`, `greens_fft/problem.py:183-331`):**  
Each flowing segment `s` (`segtyp` in `{4, 5}`) of length `L_s` is subdivided into `m_s = floor(L_s / maxl) + 1` equal subsegments of length `ds_s = L_s / m_s` (`analyzenet.cpp:113-116`, `problem.py:91-92`). Nodes are topologically sorted in downstream flow order (`putrank.cpp`, `problem.py:_build_levels`).

- At inflow boundary nodes (`nodtyp == 1, nodout == 1`), incoming convective oxygen flux is `F_in = |q_s| * flowfac * C(P_bc, Hd_s)` (`convect.cpp:46`).
- At interior junctions, incoming fluxes and flows are mixed (`convect.cpp:60-94`): `C_mix = (sum F_in) / (sum |q_in| * flowfac)`, `Hd_mix = (sum |q_in| * Hd_in) / (sum |q_in|)`, and the junction blood tension `P_b` is inverted from `C(P_b, Hd_mix) = C_mix`. Each outgoing segment `s` then enters with flux `|q_s| * flowfac * C(P_b, Hd_s)`. Because hematocrit can split unevenly at bifurcations (`Hd_s != Hd_mix`), the Jacobian across a bifurcation scales by `(dC/dP)(P_b, Hd_s) / (dC/dP)(P_b, Hd_mix)` (`convect.cpp:90-91`, `problem.py:312-320`).
- Along each subsegment `i` (ordered downstream), midpoint blood concentration is updated by midpoint quadrature (`convect.cpp:103-109`, `problem.py:324-330`):
  ```
  F_mid,i = F_enter,i - qv_i / 2
  cv_i    = F_mid,i / (|q_s| * flowfac)
  F_exit,i = F_enter,i - qv_i
  ```
  where `qv_i` is the oxygen efflux leaving vessel subsegment `i` into the tissue.

**Vessel-tissue exchange and intravascular resistance (`GreensV4_GPU/greens.cpp:240-253, 403-408`):**  
For every non-low-flow vessel subsegment `i` on segment `s`, blood tension `pv_i = P(cv_i, Hd_s)` is coupled to extravascular wall tension `pev_i` by a linear intravascular resistance `gamma1_s` (`K(d_s)` in `IntravascRes.dat`, piecewise linearly interpolated in diameter `d_s` and clamped at table endpoints):

```
pv_i - pev_i = (gamma1_s / ds_s) * qv_i
```

**Low-flow segment treatment (`GreensV4_GPU/greens.cpp:301-306, 409-415, 508-525`):**  
Segments with `|q_s| * (Hd_s + 0.01) < lowflowcrit * M0` are flagged `lowflow[s] = 1` (the `0.01` allows high-flow zero-hematocrit channels). Their vessel row is decoupled from the main `qv` linear system; instead, `qv_i` is determined directly from the extravascular PO2 at the two ends of subsegment `i` (`x_start = ax_i - 0.5 * scos_s * ds_s`, `x_end = ax_i + 0.5 * scos_s * ds_s`, evaluated with `eval(1, req, x)` and clipped at `>= 0`):

```
qv_i = q_s * flowfac * (C(max(P_ext(x_start), 0), Hd_s) - C(max(P_ext(x_end), 0), Hd_s))
pv_i = 0.5 * (max(P_ext(x_start), 0) + max(P_ext(x_end), 0))
```

Notice that `q_s` is signed (positive from start to end, negative from end to start), so `q_s * (C_start - C_end)` has the correct efflux sign in both flow directions.

**Boundary condition (infinite-domain embedding):**  
No explicit Dirichlet or Neumann condition is imposed on the tissue box boundary. Instead, the vessel sources `qv_i` and tissue sinks `qt_k` are embedded in an infinite homogeneous medium with diffusivity-solubility `D * alpha`, plus a single global constant background tension `g0` fixed by global mass conservation:

```
sum_{i=1}^{nnv} qv_i + sum_{k=1}^{nnt} qt_k = 0
```

Because `sum qv_i + sum qt_k = 0`, the `O(1/r)` monopole term at infinity vanishes, so `P(x) -> g0` as `|x| -> infinity` with zero net flux across any large enclosing sphere.

---

### 1.2 Green's Function Kernels and Self-Term Derivations

Let `fac = 1 / (4 * pi)`. In 3D free space, the fundamental solution of `-laplacian(G) = delta(x - y)` is `G(r) = fac / r`. Thus, for a point source of strength `q` in a medium with `D * alpha = diff`, the potential contribution is `(G(r) / diff) * q`.

1. **Tissue-tissue kernel `dtt` (`GreensV4_GPU/greens.cpp:288-297`, `greens_fft/convolution.py:72-84`):**
   - Tissue points lie on a regular Cartesian lattice of cell volume `vol = (alx * aly * alz) / (mxx * myy * mzz)` and equivalent sphere radius `req = (0.75 * vol / pi)^(1/3)` (`input.cpp:231-233`, using `0.333333` in float32).
   - For distinct lattice offsets `(dx, dy, dz) != (0, 0, 0)` with Euclidean distance `r`:
     - 3D: `dtt = fac / r`.
     - 2D (`mzz == 1`, `w2d = alz`, `r2d = sqrt(alx^2 + aly^2 + alz^2)`): `dtt = fac * (2 / w2d) * ln(r2d / r)`.
   - **Self-term (`r = 0`) derivation**: Consider a uniform source of total strength `q` distributed over a sphere of radius `R = req` (`V = 4/3 * pi * R^3`). By Gauss's law, the potential inside the sphere at radius `r <= R` is:
     ```
     phi(r) = (q * fac / R) * (1.5 - 0.5 * (r / R)^2)
     ```
     Its volume average over the sphere `0 <= r <= R` is:
     ```
     (1 / V) * integral_0^R phi(r) * 4 * pi * r^2 dr
       = (q * fac / R) * (3 / R^3) * (1.5 * R^3 / 3 - 0.5 * R^3 / 5)
       = (q * fac / R) * (1.5 - 0.3)
       = 1.2 * fac / R * q
     ```
     This matches `gtt = 1.2 * fac / req` (`greens.cpp:289`) exactly. In 2D (`greens.cpp:288`), the analogous disk average gives `gtt = (fac / w2d) * (2 * ln(r2d / req) + 0.5)` with `req = sqrt(vol / (alz * pi))`.

2. **Vessel-tissue and tissue-vessel kernel `gvt`, `gtv` (`greens.cpp:355-362, 571-578`, `eval.cpp:27-50`, `greens_fft/convolution.py:226-230`):**
   - Uses the pointwise potential of the same uniform sphere of radius `req`:
     - 3D: `fac * (1.5 - 0.5 * (r / req)^2) / req` for `r <= req`, and `fac / r` for `r > req`.
     - 2D: `(fac / w2d) * (2 * ln(r2d / req) + 1 - (r / req)^2)` for `r <= req`, and `(fac * 2 / w2d) * ln(r2d / r)` for `r > req`.
   - At `r = req`, value and first radial derivative are continuous (`C^1`). Note that `r = 0` gives `1.5 * fac / req`, which is 25% higher than the tissue self-term `1.2 * fac / req`.

3. **Vessel-vessel kernel `gvv[i][j]` (`greens.cpp:258-283`, `greens_fft/problem.py:158-181`):**
   - For subsegment midpoints `ax_i, ax_j` separated by distance `r`:
   - Far field (`r >= max(sqrt(ds_i * r_i), sqrt(ds_j * r_j))`): `fac / r` in 3D (`fac * 2 / w2d * ln(r2d / r)` in 2D).
   - Near/self field (`r < max(sqrt(ds_i * r_i), sqrt(ds_j * r_j))`): let `dsmax = max(ds_i, ds_j)`, `rmax = max(r_i, r_j)`, and `d_eff = rmax` if `seg_i != seg_j` else `r`. Then:
     ```
     gvarfac = 0.6 * exp(-0.45 * dsmax / rmax)
     gvv[i][j] = (1.298 / (1 + 0.297 * (dsmax / rmax)^0.838) - gvarfac * (d_eff / rmax)^2) * fac / rmax
     ```
     This is Secomb's 2009 empirical fit to the cylindrical-surface average of `G` on a cylinder of length `dsmax` and radius `rmax`. In 2D (`greens.cpp:273-276`), two additional reflection terms in `w2d` and `r2d` are added.

---

### 1.3 Source Unknowns, Discrete System, and Nonlinear Solution

**Unknowns:**
- Vessel subsegment source strengths `qv` of length `nnv` (positive = efflux from blood).
- Tissue cell source strengths `qt` of length `nnt` (negative = consumption).
- Global reference tension `g0` (scalar, mmHg).

**Discrete equations (at convergence):**
1. Non-low-flow vessel point `i` (`1..nnv`):
   ```
   P(cv_i(qv), Hd_i) - g0 - (1 / diff) * sum_k gvt_ik * qt_k - (1 / diff) * sum_j gvv_ij * qv_j - (gamma1_i / ds_i) * qv_i = 0
   ```
2. Low-flow vessel point `i`:
   ```
   qv_i - q_s * flowfac * (C(max(P_ext(x_start,i), 0), Hd_i) - C(max(P_ext(x_end,i), 0), Hd_i)) = 0
   ```
3. Tissue point `k` (`1..nnt`):
   ```
   pt_k = g0 + (1 / diff) * sum_i gtv_ki * qv_i + (1 / diff) * sum_l dtt_kl * qt_l
   qt_k - vol * M(pt_k) = 0
   ```
4. Mass conservation:
   ```
   sum_i qv_i + sum_k qt_k = 0
   ```

**How upstream (`GreensV4_GPU` / `greens_py`) solves the nonlinear system (`greens.cpp:320-786`):**  
A nested alternating fixed-point iteration:
- **Outer loop (`kmain = 1..nmax`)**:
  1. Compute tissue-to-vessel potential `pvt` from current `qt`.
  2. **Vessel inner loop (`kvessel = 1..nmaxvessel`)**: Run `convect(1)` to get `cv`, `pv`, `dcdp`, and the dense lower-triangular-like convective sensitivity matrix `al[i][j] = -d(F_mid,i)/d(qv_j)`. Linearize `P(cv_i)` around current `qv`:
     ```
     mat[i][j] = gvv[i][j] / diff + al[i][j] / (dcdp[i] * |q_s| * flowfac) + delta_ij * gamma1_s / ds_s
     rhs[i]    = pv[i] - pvt[i] + sum_j al[i][j] * qv[j] / (dcdp[i] * |q_s| * flowfac)
     ```
     With `g0method = 1`, border `mat` with a column of `1`s (0 on low-flow rows), a bottom row of `1`s, a `0` corner, and `rhs[nnv+1] = -qtsum`, solving the `(nnv+1) x (nnv+1)` dense system in double precision via Gauss-Jordan (`linmethod=1`), LU (`2`), or BiCGSTAB (`3`). With `g0method = 2`, solve `nnv x nnv` twice (`rhs` and `-1`) to estimate `dqvsum/dg0`. Then update low-flow segments via `eval(1, req, x)` with 0.5 under-relaxation (`greens.cpp:525`).
  3. Compute vessel-to-tissue potential `ptv` from current `qv`.
  4. **Tissue inner loop (`ktissue = 1..nmaxtissue`)**: Compute `qvfac = -qtsum / qvsum` (clamped to `1.0` if outside `[0.5, 2.0]`). On CPU, sweep `itp = 1..nnt` with Gauss-Seidel successive updating (`pt` under-relaxed with `lam3d = 0.2`, `lam2d = 0.1`); on GPU, use Jacobi simultaneous updating with `lam3d = 0.1`, `lam2d = 0.002`. Update `qt = M(pt) * vol`.
  5. If `g0method == 2`, update `g0` by a Newton step on `qvsum + qtsum = 0` (`greens.cpp:696-733`).
  6. Stop when `err <= 1` (max change in `pv`, `pt`, `g0` relative to `eps = pref * errfac`), `convflagv`, and `convflagt` all hold.
  7. Post-convergence (`greens.cpp:796-799`): if `g0method == 1`, multiply `qv` and `qvsum` by the final `qvfac`, then compute `pev` from the scaled `qv` (without recomputing `pv` or `cv`).

**How `greens_fft/` solves the nonlinear system (`greens_fft/problem.py`, `solver.py`):**  
A monolithic damped Newton-Krylov method on the stacked residual `F(qv, qt, g0) = 0`:
- Exact Jacobian-vector products `J * d` (`problem.py:538-576`) using the exact tangent of the convective march (`march(qv, dqv)`), exact low-flow derivatives, dense `gvv @ dqv`, chunked direct sums for vessel-tissue, and zero-padded FFT (`TissueConvolver`) for tissue-tissue.
- Each Newton step solves `J d = -F` via restarted GMRES (`restart=30`, `rtol=1e-3`) with a block Gauss-Seidel preconditioner (`problem.py:578-651`):
  1. Dense LU solve on the `(nnv+1) x (nnv+1)` bordered vessel+`g0` block (reused while `count <= 20` and `damping == 1.0`, refreshed if true linear residual `>= 1e-2`).
  2. Inner GMRES (`rtol=1e-3`, `restart=20`, `maxiter=1`) on the tissue block `I + K_t G_tt / diff`, preconditioned by the constant-mean-slope screened Yukawa operator `I - K_t Y / diff` where `Y(r) = (fac / r) * exp(-r / lambda)` and `lambda = sqrt(D * alpha / mean(|M'|))`.
  3. Second dense LU solve on the bordered vessel+`g0` block with the updated tissue feedback `dqt`.
- True linear residual `|J d + r| / |r|` is verified; if `>= 0.5` after refresh, `solve` aborts with `status = "linear_failure"`.
- Backtracking Armijo-like line search (`damping` halved down to `1e-3`) on `||measure(F)||_2`.
- Optional continuation (`ramp`) scaling `M0` by fractions ending in `1.0`, and optional warm start (`initial=(qv, qt, g0)`).

---

### 1.4 Units and Constants

All internal arithmetic uses the GreensV4_GPU unit system (`greens.cpp:8-20`, `oxygen_field/physics.py:5-16`):

| Quantity | Input unit | Internal unit | Conversion / Value | Source |
|---|---|---|---|---|
| Length, diameter, `ds`, `req` | um | um | 1 | `Network.dat`, `analyzenet.cpp` |
| Time | s | s | 1 | `greens.cpp:8` |
| Tension `P`, `g0`, `P50`, `Pcr` | mmHg | mmHg | 1 | `SoluteParams.dat` |
| Blood flow `q` | nl/min | um^3/s | `flowfac = 1e6 / 60` (`16666.667`) | `main.cpp:58`, `physics.py:23` |
| Blood O2 content `C`, `cs` | cm^3 O2 / cm^3 | cm^3 O2 / cm^3 | `cs = 0.516` (default) | `SoluteParams.dat:8` |
| Blood solubility `alphab` | cm^3 O2 / cm^3 / mmHg | same | `3.1e-5` (default) | `SoluteParams.dat:9` |
| Hill `P50`, `n` | mmHg, - | same | `40.2, 2.59` (brain default); `26.7, 2.7` (human `NERVE_PARAMS`) | `SoluteParams.dat:6-7`, `oxygen_modeling_notes.md:72` |
| Tissue `D * alpha` (`diff`) | cm^3 O2 / cm / s / mmHg | U / (um * mmHg) | `diff * 1e8` (`9.3749e-10` default; `6e-10` nerve) | `input.cpp:95`, `physics.py:24` |
| Consumption `M0` (`tissparam[1]`) | cm^3 O2 / cm^3 / s | 1/s (= U / um^3) | `0.00125` (default); `3.75e-4` (nerve) | `SoluteParams.dat:16`, `oxygen_modeling_notes.md:71` |
| Michaelis `Pcr` (`tissparam[2]`) | mmHg | mmHg | `10.5` | `SoluteParams.dat:17` |
| Source strengths `qv`, `qt` | - | `U = (cm^3 O2/cm^3)*um^3/s = 1e-12 cm^3 O2/s` | `qt = mtiss * vol` | `greens.cpp:612`, `whole_tree.py:43` |
| Intravascular resistance `gamma1` | mmHg * um * s / um^3 O2 | mmHg * um / U | 16-pt table `d = 4..50 um`, `K = 2.45..0.730`, clamped outside | `IntravascRes.dat`, `greens.cpp:240-253` |
| `fac` | - | - | `1 / (4 * pi) = 0.07957747...` | `main.cpp:60`, `convolution.py:20` |

Note on `SoluteParams.dat:8` comment: the upstream file comment says `cm^3/cm^3/mmHg` for `cs = 0.516`, which is a comment typo in upstream; `cs` is dimensionless `cm^3 O2 / cm^3 RBC` (correctly stated in `greens.cpp:17` and `greens_py/src/greens/model.py:50`).

### 1.5 Context: Differences from `oxygen_field/` (the Working Grid Solver)

Per `docs/whole_field_oxygen_spec.md` and `docs/oxygen_modeling_notes.md`, `oxygen_field/` shares `Blood` and `wall_resistance` (`oxygen_field/physics.py`) and the unit system, but differs fundamentally in discretization and domain:
- **Domain & BCs**: Closed bounding box with homogeneous Neumann (no-flux) faces, optionally restricting consumption to `tissue_mask` (with passive diffusion outside), versus infinite-domain embedding with global `g0` in both Green's codes.
- **Wide vessels**: Vessels with `d >= switch_factor * h` (default `2 h`) are resolved as lumen cells (excluded from tissue) with area-normalized Robin wall faces; thin vessels use a distributed line-source kernel. Both Green's codes treat all vessels (up to 805 um in the optic nerve tree) as 1D line sources.
- **Discretization & scaling**: 7-point cell-centered finite-volume stencil solved with multigrid-preconditioned CG (`O(N)`), which converges robustly in severe hypoxia and supports per-cell capillary territories; both Green's codes suffer from `O(nnv^2)` dense vessel matrices and poor conditioning in hypoxia.

---

## 2. Upstream (`GreensV4_GPU/`) vs `greens_py/`

`greens_py/CMakeLists.txt` compiles 22 upstream `.cpp` files, 9 upstream GPU `.cpp` files, and 4 upstream `.cu` kernels **unmodified** (with `src/cpp/shim.h` force-included). It excludes `main.cpp` (replaced by `bindings.cpp` + `globals.cpp/.def`) and `testconvect.cpp` (unused), and replaces 4 upstream files (`nrutil.cpp` and the three `bicgstabBLASD*.cpp` files).

| Area | Upstream (`GreensV4_GPU/`) | `greens_py/` | Verdict |
|---|---|---|---|
| Core numerics (`greens.cpp`, `convect.cpp`, `blood.cpp`, `analyzenet.cpp`, `outboun.cpp`, `initgreens.cpp`, `putrank.cpp`, `tissrate.cpp`, `eval.cpp`, `bicgstab.cpp`, `gaussj.cpp`, `ludcmp.cpp`, `tissueGPU1-4.cu`, `tissueGPU*c.cpp`) | Original source | Compiled unmodified with `shim.h` force-include; `<cmath>` deliberately omitted from CPU upstream units (`shim.h:29-30`) to preserve float/double overload resolution and rounding | **Harmless** (verified byte-identical by `tests/test_greens.py` parity suite) |
| `main.cpp` globals & reset | Process-lifetime globals in `main.cpp:47-84`, never freed or reset | Re-declared via X-macros in `globals.def`/`globals.cpp` and zeroed by `reset_globals()` before and after every run (`bindings.cpp:622, 634`) | **Harmless** (enables repeated isolated calls in one Python process) |
| `nrutil.cpp` | Uses 32-bit `long` for `nrow*ncol` and `nrow*ncol*ndep`; no check for empty ranges (`n < 1`) | Replaced by `src/cpp/nrutil.cpp`: checks `1 <= n <= 2^31-1`, computes element counts and byte sizes in `size_t` with overflow checks (`nr_count`, `nr_bytes`) | **Behaviour change (improvement)**: fixes 32-bit overflow above 46,340 x 46,340 matrices and rejects invalid empty allocations |
| `bicgstabBLASD*.cpp` (GPU double BiCGSTAB) | Legacy `cublas.h` API; `int` byte sizes (`nnv*nnv*8` overflows above ~16,384 vessel points); stages full `n*n` host copy `h_a`; ignores all CUDA/cuBLAS errors; uses `abs(err)` without `<cmath>`; calls `cublasShutdown()` + `cudaThreadExit()` | Replaced by `src/cuda/bicgstabBLASD.cpp`: `cublas_v2` 64-bit (`cublasDgemv_64`, etc.), `size_t`/`int64_t` sizes, row-by-row copy from `mat` (no `h_a`), checks every CUDA/cuBLAS return, uses `std::fabs(err)`, private `cublasHandle_t`, polls Ctrl-C per iteration | **Behaviour change (improvement)**: lifts the 16,000 vessel-point GPU overflow bug, cuts host RAM by `8*nnv^2` bytes, and turns silent GPU OOM into exceptions |
| `shim.h` + `runtime.cpp` | Direct `fopen`, `fclose`, `printf`, `fprintf`, `malloc`, `free`, `exit` | Rerouted to `greens_rt::open_file` (workdir-relative, auto-creates `Current/`, throws `FileError`), `print`/`file_print` (captured up to 8 MiB), `alloc` (zero-filled via `calloc` + tracked), `release` (ignores untracked pointers), `fatal` (throws `FatalError`) | **Harmless / improvement**: `calloc` zero-fills allocations upstream left uninitialized, preventing garbage reads on unwritten slots |
| Ctrl-C polling (`GREENS_POLL`) | None | In `greens.cpp`, `bicgstab.cpp`, `gaussj.cpp`, `ludcmp.cpp`, `sqrt`/`fabs`/`abs` check an atomic `poll_due` flag set every 50 ms by a watchdog thread (`runtime_api.h:28-39`, `shim.h:60-64`) | **Harmless** (same math functions called; tiny branch overhead) |
| Legacy CUDA headers (`cutil_inline.h`, `shrUtils.h`) | 2012 CUDA SDK sample headers; `cudaThreadExit()` resets device | `src/cpp/compat/cutil_inline.h` maps `cudaThreadExit()` to `cudaDeviceSynchronize()`; `shrUtils.h` empty | **Harmless** (avoids destroying other libraries' CUDA contexts in Python) |
| CPU-only build (`gpu_stubs.cpp`) | Requires CUDA if `useGPU > 0` | `gpu_stubs.cpp` stubs all GPU symbols; `check_device()` refuses `useGPU > 0` before calling them (`bindings.cpp:168-182`) | **Harmless** |
| CUDA architecture check (`probe.cu`) | None (wrong arch silently fails kernel launches) | Launches `empty_kernel<<<1,1>>>` before run (`bindings.cpp:117-127, 370`) and checks `cudaDeviceSynchronize()` after `greens()` (`bindings.cpp:440`) | **Behaviour change (improvement)**: catches unsupported GPU arch or kernel failures |
| Precision & `shim.h` `<cmath>` on GPU `.cpp` files | `bicgstabBLASSt.cpp` calls `abs(float)` without `<cmath>` | `shim.h:20-25` includes `<cmath>` for `GREENS_GPU_SOURCE` | **Harmless** (fixes MSVC ambiguity / int truncation) |
| Threading & concurrency | Single-process CLI | Single `std::mutex` try-lock + `g_owner` thread ID check (`bindings.cpp:561-579`); releases GIL during `run_pipeline()` | **Behaviour change (safety)**: refuses concurrent or nested calls with `RuntimeError` |
| Input validation (`files.py`, `model.py`, `simulate.py`, `check_read`, `check_sizes`) | `scanf`/`fgets` with almost no validation; silently overruns buffers or reads octal/hex | Strict Python pre-parser (`files.py`) rejects multi-solute (`nsp != 1`), lines > 98 chars, `***` in text, Fortran `1.d-4`, leading-zero ints, `nmax > 10000`, `grid[:2] < 2`, `nnv < 2`, `nnt < 1`, zero `q*hd` everywhere, and checks host/GPU free RAM via `GlobalMemoryStatusEx`/`NVML` before `setuparrays2` | **Behaviour change (intentional)**: restricts to a safe, single-solute subset; `check_read()` verifies upstream `input()` matched Python's parse |
| Post-run checks (`simulate.py:261-276, 313-314`) | Prints warnings/errors and writes files even on NaN or bad mass balance | Raises `RuntimeError` on non-finite `pt`/`pv`, or if converged (`kmain <= nmax`) with `|qvsum + qtsum| > 0.05 * max(|qvsum|, |qtsum|)` above `1e-2`; `simulate()` also raises on any `*** Error:` in log (`strict=True`), while `run_main()` returns them in `result.errors` | **Behaviour change (improvement)** |
| `run_main()` side effect (`simulate.py:471-472`) | Upstream Windows `main.cpp:111` copies `network.dat` to `Current/Network.dat` | If only `network.dat` exists, `run_main()` copies it to `workdir/Network.dat` in place | **Harmless / minor side effect** |
| Multi-run `VaryParams.dat` return value (`bindings.cpp:416-462, 482-552`) | Writes per-run files and `summary.out` | `run_main()` writes all per-run files like upstream, but returned `OxygenResult` holds only the **last** run (`imain = nruns`) | **Harmless** (documented in `simulate.py:412-413`) |
| Inherited upstream bugs (`greens.cpp:490,500`; `main.cpp:189,200` mirrored in `bindings.cpp:426,435`) | `g0method=2, linmethod=3, useGPU>0` passes `nnv+1` instead of `nnv` to `bicgstabBLASD`; `VaryParams.dat` `p50` does not update `plow/phigh/clowfac/chighfac/pphighfac`; `VaryParams.dat` `diff[1]` does not multiply by `1e8` | Inherited verbatim in `greens_py` (`bindings.cpp:426, 435` and unmodified `greens.cpp`) | `VaryParams.dat` quirks: **defect, kept for parity and documented** in `run_main()`. `nnv+1` on the GPU: **harmless in `greens_py`** (zero-filled, in-bounds; see Section 4 item 3) |

---

## 3. Upstream (`GreensV4_GPU/`) vs `greens_fft/`

### 3.1 Identical Equations vs New Approximations

**Identical to upstream 3D equations:**
- Vessel subdivision (`npoint = int(float32(L) / float32(maxl) + float32(1.0))`), midpoint coordinates `ax`, and `gvv` near/far matrix (`greens_fft/problem.py:91-98, 158-181`).
- Tissue lattice coordinates `axes` (rounded to float32 like upstream, `problem.py:129-134`), `vol`, and `req = float32((float32(vol) * 0.75 / pi)^0.333333)` (`problem.py:135-138`).
- Tissue hull domain (`problem.py:_hull`, `outboun.cpp` method 1, `am = 6`).
- Tissue-tissue offset table `dtt` (`fac / r`, self term `1.2 * fac / req`) and vessel-tissue / tissue-vessel kernel `gvt`/`gtv` (`fac * (1.5 - 0.5*(r/req)^2)/req` for `r <= req`, `fac / r` outside).
- Convective march with junction mixing (`problem.py:271-331`) and piecewise Hill curve `Blood` (`oxygen_field/physics.py:28-135`).
- Low-flow segment definition `|q|*(Hd + 0.01) < lowflowcrit * M0` and `eval(1, req, x)` endpoint flux (`problem.py:111-112, 403-424, 451-457`).
- Michaelis-Menten consumption `M(P) = -M0 * P / (P + Pcr)` for `P >= 0`, `0` for `P < 0`.

**New approximations, solver changes, and deviations in `greens_fft/`:**

1. **Zero-padded FFT linear convolution (`greens_fft/convolution.py:86-95, 110-129`)**:
   - Let the lattice have shape `(mx, my, mz)`. `TissueConvolver` pads each axis to `n = next_fast_len(2*m - 1, real=True)` and embeds the even table `dtt[|k|]` in circulant order: slot `k` for `0 <= k < m`, slot `n - k` for `n - m < k < n`, and `0` in the middle gap `m <= k <= n - m` (`convolution.py:89-94`).
   - Because `n >= 2*m - 1`, for any `0 <= i, j < m`, the circular index `(i - j) mod n` equals `i - j` if `i >= j` (in `[0, m-1]`) or `n - (j - i)` if `i < j` (in `[n-m+1, n-1]`). In both cases it reads `dtt[|i - j|]`, and zero-padding `strength` to `[0, m-1]` ensures **zero periodic wrap-around error**.
   - **Experimental verification** (CPU, `10 x 8 x 6` anisotropic grid `(25, 30, 20) um`, random negative sources):
     - `TissueConvolver(..., dtype="float64")` vs direct all-pairs sum: max relative error **`5.096e-16`** (machine precision).
     - `TissueConvolver(..., dtype="float32")` vs direct all-pairs sum: max relative error **`2.190e-7`**.
     - Therefore, the FFT convolution itself introduces **no approximation** beyond floating-point rounding and has **no periodic boundary artefact**.
2. **Precision**: `greens_fft` runs in **float64** on CPU (and float64 FFTs on GPU; only the GPU `point_source_potential` CUDA kernel `psum` uses float32 kernel math with 128-term float32 accumulation into float64, giving ~`1e-7` relative error per sum). Upstream runs its tissue/vessel arrays and `dtt` in **float32** (only `mat` is float64).
3. **Domain truncation & near-vessel band (`greens_fft/whole_tree.py`)**:
   - Adds `domain="near"` (tissue points within `distance` of a vessel wall and outside every lumen, via `oxygen_field.tissue_mask`) and `domain="box"` (all grid points), in addition to `"hull"`.
   - In `"near"` mode, lattice points outside the band (and inside lumens) have `qt = 0` and are omitted from the tissue unknowns; the infinite-domain kernel still couples all remaining tissue points across empty space.
   - `max_length` (default `50 um`) is decoupled from lattice `spacing` (`whole_tree.py:76-78`).
4. **Newton-Krylov + screened Yukawa preconditioner (`greens_fft/problem.py:520-528, 578-651`, `solver.py`)**:
   - Replaces upstream's relaxed fixed point with monolithic damped Newton-GMRES.
   - The Yukawa kernel `exp(-r / lambda)` is used **only in the preconditioner** (`screened_apply`), never in `residual()` or `jacobian()`, so it does not change the converged equations. However, because it uses a single scalar mean slope `kt[kt > 0].mean() / vol`, it fails to precondition partially anoxic domains (documented in `docs/fft_greens_spec.md:130-147, 161-167`).
5. **Warm start (`solver.py:71, 105-110, 206-207`)**: Accepts `initial=(qv, qt, g0)` without modifying equations.
6. **Omissions from upstream (defects at the time of the audit; all fixed on 2026-11-29, see Section 7)**:
   - `params.q0fac` was **ignored** (`problem.py:103-104`). Now applied.
   - 2D mode (`mzz == 1`) was **not implemented and not rejected** (`problem.py:136-138, 158-181`). Still not implemented; now rejected with a `ValueError`.
   - `m0 = 0` and empty `Resistance((), ())` were **not handled** (Section 4). Now handled.

### 3.2 Near-Vessel Accuracy and Wide-Vessel Artefact

Neither `GreensV4_GPU` nor `greens_fft` alters the near-vessel kernel when vessel diameter `d` exceeds lattice spacing `h` (the optic nerve tree has `d = 12..805 um` on a `50 um` grid). Because `gtv(r)` is smoothed only at `req = (0.75 * vol / pi)^(1/3)` (`~31 um` at `h = 50 um`) rather than vessel radius `r_seg`, tissue lattice points whose centers lie inside a wide vessel lumen sit inside the `1/r` near-field peak (`1.5 * fac / req` at `r = 0`).

**Reproduced on CPU** (`branched_wide_f0.5`: 60 to 140 um vessels on a 50 um grid, inlets 100 and 60 mmHg, `M0 = 0.5 * 1.25e-3`):
- Vessel potential `max |ptv / diff| = 139.08 mmHg`, tissue potential `max |ptt / diff| = 73.06 mmHg`, `g0 = 23.65 mmHg` (cancellation ratio `1.36`).
- Blood PO2 `pv` lies in `[24.43, 84.86] mmHg`, yet tissue PO2 `pt` reaches **`102.01 mmHg`** (above even the 100 mmHg inlet, and `17.15 mmHg` above the highest blood subsegment PO2).
- This matches the finding in `docs/oxygen_modeling_notes.md:27-34` (up to `107.7 mmHg` inside lumens with `80 mmHg` inlet on a 1.5 mm box of the real tree).

---

## 4. Defects and Risks

### 4.1 Wrong Results

1. **`greens_fft` silently ignores `params.q0fac`**
   - **Severity**: Wrong results.
   - **Evidence**: `greens_fft/problem.py:103-104` reads `q = np.asarray(network.q, dtype=np.float64)[self.flowing]` without multiplying by `params.q0fac` (compare upstream `GreensV4_GPU/greens.cpp:217`: `q[iseg] = qdata[iseg] * q0fac`).
   - **Reproduced numbers** (6-segment diamond network, default params except `errfac=1e-6`, CPU):
     - `q0fac = 1.0`: `greens_py` `pmeant = 36.3055`, `greens_fft` `36.3051` (`max |dpt| = 0.0005 mmHg`).
     - `q0fac = 0.5`: `greens_py` `pmeant = 27.6815, g0 = 26.3154`; `greens_fft` stays at `36.3051, g0 = 34.7499` -> **`max |dpt| = 9.7275 mmHg`, `max |dpv| = 11.7368 mmHg`**.
     - `q0fac = 2.0`: `greens_py` `pmeant = 41.8104, g0 = 40.1573`; `greens_fft` stays at `36.3051, g0 = 34.7499` -> **`max |dpt| = 6.4142 mmHg`, `max |dpv| = 8.0371 mmHg`**.
   - **Fix**: Multiply `q` by `float(params.q0fac)` at `greens_fft/problem.py:103`.
   - **Status: fixed.** All three rows reproduced to the printed digits before the fix. `GreensProblem.__init__` now scales the flows once, before anything uses them, so `q`, `qq = |q|`, the convective march, the low-flow criterion (`qq * (hd + 0.01) < lowflowcrit * m0`, upstream `greens.cpp:305` uses the scaled `qq` too) and the cold-start weights of `solve()` all see `q * q0fac`. No other place in `greens_fft/` reads `network.q` for a number (`whole_tree.py:91` only selects segments with nonzero flow). After the fix: `q0fac = 0.5`: `max |dpt| = 3.7e-4`, `max |dpv| = 1.7e-4 mmHg`; `q0fac = 2.0`: `max |dpt| = 1.4e-4`, `max |dpv| = 2.9e-4 mmHg`.

2. **`greens_fft` silently solves 2D networks (`mzz == 1`) with the 3D kernel**
   - **Severity**: Wrong results.
   - **Evidence**: Upstream switches to 2D logarithmic kernels, 2D `req = sqrt(vol / (alz * pi))`, and 2D reflection terms whenever `mzz == 1` (`main.cpp:118`, `input.cpp:232`, `greens.cpp:273-294, 356-361, 572-577`). `greens_fft/problem.py:136-138, 158-181` and `greens_fft/convolution.py:79-84, 226-230` have no `mzz == 1` branch or guard.
   - **Reproduced numbers** (diamond network with `grid = (8, 8, 1)`, CPU): `greens_py` gives `pmeant = 21.8775, g0 = 19.4280`; `greens_fft` gives `pmeant = 22.5753, g0 = 19.9674` -> **`max |dpt| = 1.9665 mmHg`, `max |dpv| = 0.4740 mmHg`**.
   - **Fix**: Either raise `ValueError("greens_fft supports 3D grids only (grid[2] >= 2)")` in `GreensProblem.__init__`, or implement the upstream 2D kernels.
   - **Status: fixed by rejection.** Reproduced to the printed digits. `GreensProblem.__init__` raises `ValueError` when `network.grid[2] == 1`; the 2D kernels are not implemented (`greens.simulate` handles the 2D case).

3. **Upstream GPU bug inherited by `greens_py`: `g0method == 2` with `linmethod == 3` and `device="gpu"` passes `nnv + 1` instead of `nnv`**
   - **Severity**: Wrong results / out-of-bounds read.
   - **Evidence**: `GreensV4_GPU/greens.cpp:490` and `500` call `bicgstabBLASD(mat, rhsl, matx, nnv+1, ...)` even though `g0method == 2` only fills rows/columns `1..nnv` of `mat`, `rhsl`, `matx` (CPU lines `491, 501` correctly pass `nnv`). Because `greens_py` compiles `greens.cpp` unmodified and `alloc` zero-fills `mat`, row/column `nnv+1` is all zeros, making the `(nnv+1) x (nnv+1)` matrix singular on GPU.
   - **Fix**: Reject `g0method == 2` with `linmethod == 3` and `device == "gpu"` in `greens_py/src/greens/simulate.py` (or check `n` in `greens_py/src/cuda/bicgstabBLASD.cpp` if upstream cannot be patched).
   - **Correction and status: did not reproduce as a wrong result in `greens_py`; not changed, guarded by a test.** The call with `nnv + 1` is real (upstream `greens.cpp:490, 500`), and in upstream's own build it reads uninitialized memory (`dmatrix`/`dvector` use `malloc`). In `greens_py` it is harmless by construction:
     - Nothing is read out of bounds: `mat`, `rhsl` and `matx` are allocated with `nnv + 1` entries (`setuparrays2.cpp:50-53`) and the GPU buffers with `nnv + 100` (`greens.cpp:163-169`).
     - Row and column `nnv + 1` of `mat`, `rhsl[nnv+1]` and `matx[nnv+1]` are exactly zero (the runtime's `alloc` zero-fills, and `g0method == 2` never writes them). The residual, every search direction and every update of BiCGSTAB then have a zero last component, and no inner product changes: the iteration is the one of the `nnv x nnv` system. The matrix is singular, but the system is consistent and the solver never divides by anything that the zero row touches.
     - Measured on the GPU (RTX 5090), diamond network and the same box with a 20 x 20 x 10 grid, `errfac = 1e-4` and `1e-6`: `g0method = 2, linmethod = 3` against `g0method = 2, linmethod = 2` (LU, which passes `nnv`): same number of main iterations, `max |dpt| = 7.6e-6 mmHg`, `max |dpv| <= 1.9e-5 mmHg`, `|dg0| <= 9.5e-6 mmHg` (float32 rounding), and no "BICGSTB not converged" warning. Against the CPU run of the same parameters the GPU run differs by `4.5e-4 mmHg` at `errfac = 1e-6`, the usual CPU/GPU difference.
     - Rejecting the combination would refuse runs that give the right answer, so it is not rejected. `tests/test_greens.py::test_gpu_bicgstab_with_g0method_2_solves_the_system_lu_solves` pins the agreement with LU, so a change of the zero filling would be noticed.

4. **Upstream `VaryParams.dat` bugs inherited by `greens_py` (`run_main`)**
   - **Severity**: Wrong results (when `VaryParams.dat` varies `p50` or `diff[1]`).
   - **Evidence**:
     - `p50` (`GreensV4_GPU/main.cpp:200`, `greens_py/src/cpp/bindings.cpp:435`): updates `p50` between runs without recomputing `plow`, `phigh`, `clowfac`, `chighfac`, `pphighfac` (set once in `input.cpp:102-106`), breaking continuity of `C(P, Hd)` at the piecewise junctions.
     - `diff[1]` (`main.cpp:189`, `bindings.cpp:426`): assigns `paramvalue[imain][j]` directly to `diff[1]` without the `* 1e8` conversion applied in `input.cpp:95`, so passing `cm^3 O2/cm/s/mmHg` values in `VaryParams.dat` is off by `1e8`.
   - **Fix**: Document both upstream quirks in `run_main()` (or recompute `plow..pphighfac` in `bindings.cpp` if upstream parity for `VaryParams` `p50` is not required).
   - **Status: documented, no behaviour change (byte parity with upstream is kept).** Both quirks are now verified at run time with `greens.run_main` on the diamond network (the audit had them from reading only), and described in the `run_main()` docstring:
     - `diff[1]`: a one-run `VaryParams.dat` with `diff[1] = 9.3749e-10` (the `SoluteParams.dat` value) gives `pmeant = -2510.02 mmHg`, not converged; with `9.3749e-2` (the same number in upstream's internal unit) it gives `pmeant = 36.3355`, `g0 = 34.7445`, identical to the run without `VaryParams.dat`. So the `VaryParams.dat` value must be written 1e8 times larger than the `SoluteParams.dat` value.
     - `p50`: `p50 = 26.7` through `VaryParams.dat` (over 40.2 in `SoluteParams.dat`) against `p50 = 26.7` in `SoluteParams.dat`, `errfac = 1e-6`. With the 60 mmHg inlet the two runs are identical (`pmeant = 31.3512` both), because all blood stays between 4.02 mmHg (the stale `plow`) and 133.5 mmHg (the `phigh` of 26.7), where both use the same Hill curve. With the inlet at 190 mmHg they differ: `max |dpv| = 4.06 mmHg`, `max |dpt| = 1.52 mmHg`, `pmeant` 42.673 against 43.561.
     - Correction: of the five constants only `plow`, `phigh` and `pphighfac` depend on `p50` (`clowfac` and `chighfac` are the saturations at the fixed ratios 0.1 and 5). The stale limits make the content jump at `0.1` and `5` times the `SoluteParams.dat` `p50`.

### 4.2 Crashes, Failures, and Fragile Convergence

5. **`greens_fft.solve` fails with `NaN` when maximum consumption `M0 == 0`**
   - **Severity**: Wrong results / spurious failure.
   - **Evidence**: `greens_fft/solver.py:212` computes `kref = problem.vol * params.tissparam[0] / params.tissparam[1] = 0.0`, and `measure()` (`solver.py:130-131`) divides `res["tissue"] / kref` (`0.0 / 0.0 = NaN`).
   - **Reproduced numbers**: On the diamond network with `tissparam = (0.0, 10.5, 0.0)`, `greens_py` converges cleanly (`pmeant = 59.9615, g0 = 60.0011`), whereas `greens_fft.solve` emits divide-by-zero warnings and fails with `status = "line_search"`, `merit = nan`.
   - **Fix**: Guard `kref = max(problem.vol * params.tissparam[0] / params.tissparam[1], 1.0)` (or short-circuit `M0 == 0`) in `greens_fft/solver.py:212`.
   - **Correction**: `pmeant = 59.9615` is upstream at its default `errfac = 1e-4` (the other reproduced numbers of this section use `1e-6`); it is upstream's own convergence error, the exact answer being 60 mmHg everywhere (no consumption, one inlet at 60 mmHg). At `errfac = 1e-6` upstream gives `pmeant = 60.0008`, `g0 = 60.0011`.
   - **Status: fixed.** Reproduced (`status = "line_search"`, `merit = nan`). `solve()` now expresses the flux residuals in mmHg through the summed conductance of the vessel points to the tissue, `sum_i 1 / (gvv_ii / diff + gamma_i / ds_i)`, when the largest reaction slope `vol * m0 / pcr` is zero. No short circuit: with several inlets at different tensions the vessels still exchange oxygen through the tissue, so the vessel system must be solved. After the fix: converged in 1 Newton step, `qt = 0` exactly, `|qv| < 3e-13`, `pt = pv = g0 = 60` to `1e-13 mmHg`; `max |dpt| = 9.4e-4`, `max |dpv| = 1.6e-3 mmHg` against upstream at `errfac = 1e-6` (upstream's root finder tolerance).

6. **`greens_fft` crashes on empty `Resistance((), ())` (zero wall resistance)**
   - **Severity**: Crash (`ValueError`), inconsistent with `greens_py` and upstream (`nresis = 0`).
   - **Evidence**: `greens_fft/problem.py:109` calls `oxygen_field.physics.wall_resistance(resistance, self.diam)`, which calls `np.interp(diameter, (), ())` (`oxygen_field/physics.py:148`).
   - **Reproduced numbers**: `greens_py` converges cleanly (`pmeant = 39.6703`), whereas `GreensProblem` raises `ValueError: array of sample points is empty`.
   - **Fix**: Return `np.zeros_like(diameter, dtype=float)` when `len(resistance.diameter) == 0` in `oxygen_field/physics.py:148`.
   - **Correction**: `pmeant = 39.6703` is upstream at `errfac = 1e-4`; at `1e-6` it is `39.6871` (`g0 = 38.2123`).
   - **Status: fixed.** Reproduced (`ValueError: array of sample points is empty`). Upstream checked: `greens.cpp:242-243` sets `gamma1 = 0` and skips the table when `nresis == 0`, and `greens.simulate` returns `gamma1 = 0` on every segment. `wall_resistance` now returns zeros for an empty table. After the fix `greens_fft` gives `pmeant = 39.6866`, `max |dpt| = 5.4e-4`, `max |dpv| = 2.1e-4 mmHg` against upstream. Callers in `oxygen_field`: `solve()` still refuses an empty table itself (the check at the top of `solve()` in `oxygen_field/solver.py`, now covered by a test), because its wall faces need a resistance; `CapillaryParams.conductance` is reached in the package only through `solve()` (called directly with an empty table it now adds no wall resistance instead of raising).

7. **Upstream tissue convergence floor `FMAX(..., 0.001)` (`GreensV4_GPU/initgreens.cpp:57`)**
   - **Severity**: Misleading convergence criterion (can accept unconverged `qt` on fine grids or low consumption).
   - **Evidence**: `epstissue[isp] = FMAX(fabs(mtiss[isp])*vol*errfac, 0.001)`. For a `(10 um)^3` voxel (`vol = 1000 um^3`) with `M0 = 1.25e-3` and `errfac = 1e-4`, `M0 * vol * errfac = 1.25e-4 < 0.001`, so the floor overrides `errfac` by 8x (and `epsvessel = nnt * epstissue / nnv` is inflated by the same factor). Outer `eps = pref * errfac` on `pv`, `pt`, `g0` still guards the final answer, but `convflagt` and `convflagv` can trigger early.
   - **Correction**: `mtiss` is the rate at `pinit = pref` (`initgreens.cpp:55-56`), `M0 * pref / (pref + Pcr) = 0.905 M0` for the defaults, so the product is `1.13e-4` and the factor 8.8.
   - **Fix**: No change needed to upstream if byte parity is required; callers of `greens_py` should verify `errfac` sensitivity on fine grids and check `greens_fft` residuals when in doubt.
   - **Status: known limit, kept.** Upstream's criterion is compiled unmodified. A run that reports `converged` can still be off by more than `errfac` suggests (seen in this audit: `pmeant = 59.9615` at `errfac = 1e-4` against 60.0008 at `1e-6` in item 5). Use `errfac = 1e-6` when the result is compared with another solver.

8. **Upstream post-convergence `qv` rescaling without updating `pv`/`cv` (`GreensV4_GPU/greens.cpp:796-799`)**
   - **Severity**: Misleading (minor internal inconsistency if `qvfac != 1`).
   - **Evidence**: After `mainconv:`, `qv` and `qvsum` are multiplied by `qvfac = -qtsum / qvsum` (when in `[0.5, 2.0]`), and `pev` is computed from the scaled `qv`, while `pv` and `cv` remain from before scaling. This also means `greens_py`'s mass balance check (`simulate.py:271`) always sees near-zero mass error whenever `g0method == 1` and `0.5 <= |qtsum/qvsum| <= 2.0`.
   - **Fix**: Document this in `OxygenResult` (for converged runs with small `errfac`, `qvfac` is within `~1e-5` of `1.0`).
   - **Status: known limit, kept (upstream parity).** With `g0method == 1` the returned `qv`, `qvsum` and `pev` are rescaled so that supply equals consumption, while `pv` and `cv` are those before the rescaling. The mass balance of such a result is therefore not an independent check of convergence.

9. **Piecewise Hill curve slope discontinuity at `P = 0.1 * P50` (`blood.cpp`, `oxygen_field/physics.py:73-92`)**
   - **Severity**: Misleading / degrades Newton convergence in severe hypoxia.
   - **Evidence**: Verified numerically: at `plow = 4.02 mmHg` (`P50 = 40.2, n = 2.59, Hd = 0.45`), `dC/dP` jumps by `2.309x` (`1.7909e-4` to `4.1357e-4`). Newton-Krylov in `greens_fft` can stall when blood points oscillate across `plow`.
   - **Fix**: Keep as-is for exact parity with `GreensV4_GPU`; note as a known limitation in hypoxic runs.
   - **Status: known limit, kept (upstream parity; decided).** The blood content curve has a kink at `0.1 * P50` in upstream, in `greens_fft` and in `oxygen_field` (one implementation, `oxygen_field.physics.Blood`). That Newton-Krylov "can stall" there is a risk named by the audit, not a measured failure.

10. **Mean-slope Yukawa preconditioner fails in partially anoxic domains (`greens_fft/problem.py:522-528`)**
    - **Severity**: Limits usable regime (known blocker, documented in `docs/fft_greens_spec.md:137-147, 161-167`).
    - **Evidence**: Uses a single scalar `slope = kt[kt > 0].mean() / self.vol`, which over-screens anoxic regions (`kt = 0`) and under-screens well-oxygenated regions. Also, if all tissue points are anoxic (`kt.sum() == 0`), `solver.py:131` divides the mass residual by `1e-3 * kref` (1000x stricter than when `kt.sum() ~ kref`).
    - **Fix**: Already deprioritized by owner decision of 2026-11-18 (`docs/oxygen_modeling_notes.md:84`); `oxygen_field` is the working solver for the hypoxic regime.
    - **Status: known limit, kept (owner decision).** `greens_fft` is not usable where part of the tissue is anoxic; it ends with status `linear_failure` or `line_search` there instead of returning a wrong field.

11. **Zero-flow segments in `GreensProblem` (`greens_fft/problem.py:103-104, 327`)**
    - **Severity**: Risk (`ZeroDivisionError` / `NaN` if a flowing-type segment has `q == 0`).
    - **Evidence**: `problem.py:70` selects `segtyp in (4, 5)` without filtering `q != 0`, and `march()` (`problem.py:327`) divides by `flux = qq * flowfac` (`whole_tree.py:91` filters `q != 0`, but direct callers of `GreensProblem` are unguarded).
    - **Fix**: Reject `q == 0` on flowing segments in `GreensProblem.__init__` with a clear `ValueError`.
    - **Correction**: the failure was not a `ZeroDivisionError`. Reproduced on the diamond network with `q = 0` on segments 3 and 5: numpy divide warnings in `march()`, then `ValueError: array must not contain infs or NaNs` from the LU factorization inside `solve()`, which names neither the cause nor the segments. Upstream fails on the same input too (`greens.simulate`: `*** Error in convect, 4 of 6 segments processed`), so rejecting is not a deviation from it.
    - **Status: fixed.** `GreensProblem.__init__` raises `ValueError` naming the segments when a flowing segment has a flow `q * q0fac` that is zero or not finite.

---

## 5. Comparison of Results

### 5.1 Existing Fast Test Suite (CPU, `OMP_NUM_THREADS=2`)

- `tests/test_greens.py` (`-m "not slow" -k "not gpu"`): **162 passed** (69.4 s), including byte-for-byte parity of `greens.run_main` against a freshly compiled unmodified `GreensV4_GPU` executable.
- `tests/test_greens_fft.py`, `tests/test_greens_fft_solver.py`, `tests/test_greens_files.py` (`-m "not slow"`): **245 passed** (all CPU tests). The 4 GPU tests in `test_greens_fft*.py` failed with `PermissionError` accessing CuPy's disk kernel cache outside the sandbox (`C:\Users\Tien\.cupy\kernel_cache`), not from numerical errors.

### 5.2 Side-by-Side Comparison (`greens.simulate` CPU vs `greens_fft.solve` CPU)

All three cases used `errfac = 1e-6` in `greens.simulate` and `tol = 1e-6` in `greens_fft.solve`, with `q0fac = 1.0` and default `Resistance()`:

| Case | `nnt` | `nnv` | `greens_py` iters | `greens_fft` Newton (GMRES) | `max \|dpt\|` (mmHg) | `mean \|dpt\|` (mmHg) | `max \|dpv\|` (mmHg) | `max \|dpvseg\|` (mmHg) | `\|dg0\|` (mmHg) | Mass rel (`py` / `fft`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `diamond_default` (6 segs, 8 um, inlet 60) | 56 | 12 | 21 | 4 (12) | 4.65e-4 | 3.72e-4 | 3.15e-4 | 1.86e-4 | 9.38e-5 | 1.44e-7 / 4.02e-16 |
| `branched_thin_f0.5` (5 segs, 6-14 um, inlets 100/60, low-flow seg 5) | 102 | 17 | 78 | 4 (17) | 1.07e-3 | 5.05e-4 | 2.08e-3 | 1.32e-3 | 5.30e-4 | 1.81e-7 / 0.00e+0 |
| `branched_wide_f0.5` (5 segs, 60-140 um, inlets 100/60, near-field `gvv`) | 197 | 17 | 20 | 4 (17) | 1.22e-3 | 1.08e-4 | 1.35e-3 | 5.35e-4 | 2.17e-4 | 8.89e-8 / 0.00e+0 |

Per-segment mean blood PO2 `pvseg` (mmHg):
- `diamond_default`:
  - `greens_py`: `[55.7934, 49.0594, 49.0594, 43.6240, 43.6240, 40.8391]`
  - `greens_fft`: `[55.7932, 49.0595, 49.0595, 43.6241, 43.6241, 40.8392]`
- `branched_thin_f0.5`:
  - `greens_py`: `[83.1409, 49.8946, 62.9365, 58.2924, 24.1082]`
  - `greens_fft`: `[83.1396, 49.8944, 62.9355, 58.2916, 24.1077]`
- `branched_wide_f0.5`:
  - `greens_py`: `[69.7202, 43.1893, 50.0646, 44.0326, 42.6555]`
  - `greens_fft`: `[69.7197, 43.1892, 50.0646, 44.0326, 42.6555]`

The remaining `~1e-3 mmHg` differences are consistent with upstream's float32 accumulation and `0.001 mmHg` root-finder tolerance in `blood.cpp:56-57` (`rtflsp`/`rtbis` `xacc = 0.001f`).

---

## 6. What We Can and Cannot Claim (and Unverified Items)

### What we can claim
- `greens_py` faithfully executes upstream `GreensV4_GPU` (byte-identical on CPU for the accepted single-solute input subset) while fixing real upstream memory/overflow bugs (`nrutil.cpp` 32-bit overflow, `bicgstabBLASD` 16,000 vessel-point GPU overflow, unchecked CUDA errors, unfreeable globals).
- `greens_fft` implements the exact 3D discrete equations of `GreensV4_GPU` (at the time of the audit only when `q0fac == 1.0`, `M0 > 0` and `Resistance` is non-empty; since the fixes of 2026-11-29 without those conditions, and 2D grids are refused): its padded FFT convolution reproduces the all-pairs tissue sum to `5.1e-16` (float64) with zero periodic wrap-around, and converged solutions agree with `greens.simulate` to `~1e-3 mmHg` across tissue PO2, blood PO2 (including junctions with unequal hematocrit and low-flow segments), and `g0`.
- Both Green's implementations share the fundamental line-source limitation: on wide vessels (`d > h`), tissue lattice points inside lumens read above blood PO2 (reproduced: `102.01 mmHg` vs `84.86 mmHg` blood max on `branched_wide_f0.5`).

### What we cannot claim
- At the time of the audit we could not claim that `greens_fft` matches `GreensV4_GPU` for `q0fac != 1.0` (wrong by up to `11.7 mmHg` in our test), for 2D problems `mzz == 1` (wrong by `2.0 mmHg`), for `M0 == 0` (failed with `NaN`), or for zero wall resistance `Resistance((), ())` (crashed). After the fixes of 2026-11-29 it matches for `q0fac` 0.5, 2 and 3, for `M0 == 0` and for the empty table (tissue and blood PO2 within the `5e-3 mmHg` the tests require; measured `1.6e-3 mmHg` or better on the diamond network), and it refuses 2D problems.
- We cannot claim `greens_fft` cross-checks `oxygen_field` in the hypoxic / full-nerve-consumption regime (the mean-slope Yukawa preconditioner fails there, as already recorded in `docs/fft_greens_spec.md` and `docs/oxygen_modeling_notes.md`).
- We cannot claim that a `VaryParams.dat` run of `greens_py` that varies `p50` or `diff[1]` means what the same value in `SoluteParams.dat` means (inherited upstream quirks, kept for byte parity and documented in `run_main()`).
- `g0method == 2` + `linmethod == 3` + `device="gpu"` gives the result of the LU solve in `greens_py` (measured, Section 4 item 3). We cannot claim that for a build of upstream's own sources, where the extra row and column are uninitialized memory.

### Known limits that stay (Section 4 items 7 to 10)
- Upstream's tissue convergence floor (item 7): `converged` does not guarantee an error of `errfac`; use `errfac = 1e-6` for comparisons.
- Upstream's final rescaling of `qv` (item 8): with `g0method == 1` the mass balance of a result is satisfied by construction.
- The kink of the blood content curve at `0.1 * P50` (item 9): kept in all three solvers for parity with upstream.
- The mean-slope preconditioner of `greens_fft` (item 10): no solution where part of the tissue is anoxic; `oxygen_field` is the solver for that regime.

### Unverified items
- **GPU execution** of `greens_py` (`device="gpu"`) and `greens_fft` (`device="gpu"`, CuPy `TissueConvolver` and CUDA kernel `psum`) was not executed in this audit (the sandbox blocks CuPy's disk kernel cache, and the brief requested CPU-only experiments). GPU code paths were audited by line-by-line reading only.
- **Slow tests and whole-tree runs** (`@pytest.mark.slow`, 1.5 mm real-tree box, shipped brain sample at default consumption, whole optic nerve tree) were not re-run; numbers cited for the whole tree come from `docs/fft_greens_spec.md` and `docs/oxygen_modeling_notes.md`.
- **`VaryParams.dat` `p50` and `diff[1]` bugs** and the **`g0method=2, linmethod=3, useGPU>0` bug** were verified by code inspection, not by runtime execution, in the audit. The fix pass of 2026-11-29 ran all three (Section 4 items 3 and 4): the two `VaryParams.dat` quirks are confirmed, the GPU call is harmless in `greens_py`.
- **Primary literature** (Secomb et al. 2004, Hsu & Secomb 1989, Goldman & Popel 2000, Ventimiglia & Linninger) was not retrieved; bibliographic context is taken from `GreensV4_GPU/README.md` and `docs/oxygen_literature_notes.md`.

---

## 7. Fixes Applied (2026-11-29)

Item numbers are those of Section 4. Every claim was reproduced before the change; numbers are in the Status lines there.

| Item | Result | Change | Where | Test |
|---|---|---|---|---|
| 1 `q0fac` ignored | Reproduced, fixed | Flows multiplied by `params.q0fac` once in `GreensProblem.__init__`; march, low-flow criterion and cold start use the scaled flows | `greens_fft/problem.py` | `test_flows_are_scaled_by_q0fac_as_upstream` (0.5 and 2.0 against `greens.simulate` and the audit's `pmeant`), `test_the_low_flow_criterion_uses_the_scaled_flows` (`q0fac = 3` on the branched network) |
| 2 2D grid solved with 3D kernels | Reproduced, fixed by rejection | `ValueError` when `grid[2] == 1` | `greens_fft/problem.py` | `test_a_two_dimensional_grid_is_refused` |
| 3 GPU BiCGSTAB gets `nnv + 1` with `g0method == 2` | **Not reproduced** as a wrong result in `greens_py` (agrees with LU to `7.6e-6 mmHg`) | None | - | `tests/test_greens.py::test_gpu_bicgstab_with_g0method_2_solves_the_system_lu_solves` (GPU only) |
| 4 `VaryParams.dat` `p50` and `diff[1]` | Reproduced at run time | Documentation only | `run_main()` docstring in `greens_py/src/greens/simulate.py`; Section 4 | none (no behaviour change; byte parity tests unchanged) |
| 5 NaN with `M0 == 0` | Reproduced, fixed | Residual scale falls back to the summed vessel conductance when the reaction slope is zero | `greens_fft/solver.py` | `test_without_consumption_the_field_is_the_inlet_tension` (default and empty table) |
| 6 Empty `Resistance((), ())` crashes | Reproduced, fixed | `wall_resistance` returns zeros for an empty table (upstream `nresis = 0`) | `oxygen_field/physics.py` | `test_an_empty_resistance_table_means_no_wall_resistance`, `tests/test_oxygen_field.py::test_wall_resistance_of_an_empty_table_is_zero`, `::test_the_grid_solver_still_refuses_an_empty_resistance_table` |
| 7 to 10 | Known limits | Wording only | Sections 4 and 6 | - |
| 11 Flowing segment with `q == 0` | Reproduced (as an unclear `ValueError` from the LU factorization), fixed | `ValueError` naming the segments when `q * q0fac` is zero or not finite | `greens_fft/problem.py` | `test_a_flowing_segment_without_flow_is_refused` |

The tests without a file name are in `tests/test_greens_fft_solver.py`, which also gained the helpers `diamond()` (the audit's network) and `assert_solver_matches_upstream()`.

Corrections to the audit text made in this pass: the identity of the diamond network (header); item 3 (harmless in `greens_py`, table of Section 2 and Sections 4 and 6); item 4 (which constants depend on `p50`, run-time numbers); items 5 and 6 (`59.9615` and `39.6703` are upstream at `errfac = 1e-4`, not `1e-6`); item 7 (the floor factor is 8.8, not 8); item 11 (the error was a `ValueError`, and upstream fails on the same input).

Not done, on purpose: no change to `GreensV4_GPU/` or to the C++ and CUDA sources of `greens_py`; the `greens` package is an editable install (`_editable_skbc_greens.pth`), so the docstring change in `simulate.py` needs no reinstall and the extension was not rebuilt.

Test runs after the fixes (`OMP_NUM_THREADS=2`, GPU present): `tests/test_greens.py`, `tests/test_greens_fft.py`, `tests/test_greens_files.py` and `tests/test_greens_fft_solver.py` with `-m "not slow"`: 433 passed, 2 skipped, 4 deselected (154 s); `tests/test_oxygen_field.py -m "not slow"`: 70 passed, 11 deselected; `uvx ruff check` clean on the touched files. The slow tests and the whole suite were not run.
