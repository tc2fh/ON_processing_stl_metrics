"""Building blocks of the FFT-accelerated Green's function solver (milestone F1).

Upstream GreensV4_GPU sums the tissue-tissue interaction over all pairs of tissue points with the table
dtt[|ix-jx|, |iy-jy|, |iz-jz|] (greens.cpp 287-297 and 638-641; the GPU kernels tissueGPU1.cu and tissueGPU4.cu
index the same table flattened as |dx| + |dy|*mxx + |dz|*mxx*myy). On a regular lattice this is a discrete
convolution, so TissueConvolver evaluates it with a zero-padded FFT instead. point_source_potential() is the
direct (chunked) sum for the vessel-tissue and tissue-vessel terms, which have a different, point-to-lattice
kernel (greens.cpp 355-360 and 571-576).

All potentials returned here are "sum of kernel times source strength"; upstream divides by diff (um2/s units)
afterwards.
"""

from __future__ import annotations

import numpy as np
import scipy.fft

# Upstream's `fac` (main.cpp 60): 1 / (4 pi).
FAC = 1.0 / (4.0 * np.pi)
# Upstream's self term is 1.2 * fac / req (greens.cpp 289).
SELF_FACTOR = 1.2


class TissueConvolver:
    """Tissue-tissue Green's function sum of upstream, as one padded FFT convolution per call.

    Computes out[i] = sum_j dtt[|i - j|] * strength[j] over all lattice points i, j of the full box lattice, with
    dtt the upstream table (fac / distance, and 1.2 * fac / req at zero offset). Lattice points outside the
    tissue domain simply carry zero strength; their outputs are to be ignored by the caller.

    The table is embedded in a circulant array of length n >= 2m - 1 per axis (m lattice points), which makes the
    circular convolution of the FFT equal to the linear one; the spectrum of this even kernel is real.
    """

    def __init__(
        self,
        axes: tuple[np.ndarray, np.ndarray, np.ndarray],
        req: float,
        dtype: str = "float64",
        device: str = "cpu",
        decay: float | None = None,
    ) -> None:
        """Precompute the kernel spectrum.

        Args:
            axes: Lattice plane coordinates (um) along x, y, z as upstream holds them (axt, ayt, azt); the table
                uses their differences from the first plane exactly as greens.cpp 291 does.
            req: Radius of the sphere of equal volume of one lattice cell (um), for the self term.
            dtype: "float64" or "float32", the precision of the FFT and of the spectrum.
            device: "cpu" (scipy.fft) or "gpu" (CuPy, which must be importable).
            decay: Screening length (um): when given, every off-diagonal table entry is multiplied by
                exp(-distance / decay), the Yukawa kernel of a reaction-diffusion preconditioner.

        Raises:
            ValueError: If dtype or device is unknown or an axis has no lattice plane.
            ImportError: If device is "gpu" and CuPy is missing.
        """
        if dtype not in ("float32", "float64") or device not in ("cpu", "gpu"):
            raise ValueError("dtype must be float32 or float64 and device cpu or gpu")
        self.shape = tuple(len(a) for a in axes)
        if min(self.shape) < 1:
            raise ValueError("every axis needs at least one lattice plane")
        self.dtype, self.device = np.dtype(dtype), device
        if device == "gpu":
            import cupy

            self._xp = cupy
        else:
            self._xp = np
        # Offsets from the first plane, summed in float64 (upstream does it in float32).
        squares = [(np.asarray(a, dtype=np.float64) - float(a[0])) ** 2 for a in axes]
        distance = np.sqrt(
            squares[0][:, None, None]
            + squares[1][None, :, None]
            + squares[2][None, None, :]
        )
        distance[0, 0, 0] = 1.0
        table = (
            FAC / distance
            if decay is None
            else FAC / distance * np.exp(-distance / decay)
        )
        table[0, 0, 0] = SELF_FACTOR * FAC / req
        # n per axis: fast FFT length >= 2m - 1. Source index of each circulant slot: k, n - k or the zero slot m.
        self.padded = tuple(
            scipy.fft.next_fast_len(2 * m - 1, real=True) for m in self.shape
        )
        index = []
        for m, n in zip(self.shape, self.padded):
            k = np.arange(n)
            index.append(np.where(k < m, k, np.where(k > n - m, n - k, m)))
        table = np.pad(table, [(0, 1)] * 3)
        circulant = table[np.ix_(*index)].astype(self.dtype)
        self._kernel = self._rfftn(self._xp.asarray(circulant)).real.copy()

    def _rfftn(self, x):
        """Real FFT over the three axes on the chosen device.

        Args:
            x: Array of the padded shape (NumPy or CuPy to match the device).

        Returns:
            The rfftn spectrum, a complex array on the same device.
        """
        if self.device == "gpu":
            return self._xp.fft.rfftn(x)
        return scipy.fft.rfftn(x, workers=-1)

    def __call__(self, strength: np.ndarray) -> np.ndarray:
        """Evaluate the tissue-tissue sum.

        Args:
            strength: Source strength on the full lattice, shape (mx, my, mz), zero outside the tissue domain.

        Returns:
            out[i] = sum_j dtt[|i - j|] * strength[j] as a host float array of the lattice shape and the
            convolver's dtype.
        """
        xp = self._xp
        padded = xp.zeros(self.padded, dtype=self.dtype)
        padded[: self.shape[0], : self.shape[1], : self.shape[2]] = xp.asarray(
            strength, dtype=self.dtype
        )
        spectrum = self._rfftn(padded) * self._kernel
        crop = tuple(slice(0, m) for m in self.shape)
        if self.device == "gpu":
            return xp.asnumpy(xp.fft.irfftn(spectrum, s=self.padded)[crop])
        return scipy.fft.irfftn(spectrum, s=self.padded, workers=-1)[crop].copy()


_KERNEL = r"""
extern "C" __global__ void psum(const double* t, const double* s, const double* q, double* out,
                                long long ns, float req, float fac)
{
    __shared__ double part[256];
    const long long i = blockIdx.x;
    const double tx = t[3 * i], ty = t[3 * i + 1], tz = t[3 * i + 2];
    const float req2 = req * req;
    double total = 0.0;
    float acc = 0.f;
    int count = 0;
    for (long long j = threadIdx.x; j < ns; j += blockDim.x) {
        const float dx = (float)(tx - s[3 * j]), dy = (float)(ty - s[3 * j + 1]), dz = (float)(tz - s[3 * j + 2]);
        const float d2 = dx * dx + dy * dy + dz * dz;
        const float k = d2 <= req2 ? fac * (1.5f - 0.5f * d2 / req2) / req : fac * rsqrtf(d2);
        acc += k * (float)q[j];
        if (++count == 128) { total += acc; acc = 0.f; count = 0; }
    }
    part[threadIdx.x] = total + acc;
    __syncthreads();
    for (int w = blockDim.x / 2; w > 0; w >>= 1) {
        if (threadIdx.x < w) part[threadIdx.x] += part[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[i] = part[0];
}
"""

_compiled: dict = {}  # the compiled CUDA kernel, built on first use


def point_source_potential(
    targets: np.ndarray,
    sources: np.ndarray,
    strength: np.ndarray,
    req: float,
    device: str = "cpu",
    chunk: int = 2**25,
) -> np.ndarray:
    """Direct sum of the vessel-tissue kernel of upstream (greens.cpp 355-360, 571-576).

    The kernel is fac*(1.5 - 0.5*(d/req)^2)/req for d <= req and fac/d beyond, symmetric in its two points, so one
    routine serves vessel points acting on tissue points and tissue points acting on vessel points. On the CPU it
    runs in float64 in chunks of targets. On the GPU a CUDA kernel (one block per target) takes the coordinate
    differences in float64 and the kernel arithmetic in float32, summing in float32 over runs of 128 terms and in
    float64 beyond: a relative error of about 1e-7 per sum.

    Args:
        targets: (N, 3) positions where the potential is wanted (um).
        sources: (M, 3) positions of the point sources (um).
        strength: (M,) source strengths.
        req: Radius of the equal-volume sphere of one tissue cell (um).
        device: "cpu" or "gpu" (CuPy).
        chunk: Largest number of target-source pairs held at once (CPU).

    Returns:
        (N,) float64 host array: sum over sources of kernel(distance) * strength.
    """
    if device == "gpu":
        import cupy

        kernel = _compiled.setdefault(
            "psum", cupy.RawModule(code=_KERNEL).get_function("psum")
        )
        t = cupy.ascontiguousarray(cupy.asarray(targets, dtype=cupy.float64))
        out = cupy.empty(len(t))
        args = (
            cupy.asarray(sources, dtype=cupy.float64),
            cupy.asarray(strength, dtype=cupy.float64),
        )
        if len(t):
            kernel(
                (len(t),),
                (256,),
                (
                    t,
                    args[0],
                    args[1],
                    out,
                    np.int64(len(args[0])),
                    np.float32(req),
                    np.float32(FAC),
                ),
            )
        return cupy.asnumpy(out)
    sources, strength = (
        np.asarray(sources, dtype=np.float64),
        np.asarray(strength, dtype=np.float64),
    )
    out = np.empty(len(targets))
    step = max(1, chunk // max(len(sources), 1))
    for start in range(0, len(targets), step):
        t = np.asarray(targets[start : start + step], dtype=np.float64)
        d = np.sqrt(((t[:, None, :] - sources[None, :, :]) ** 2).sum(axis=2))
        k = np.where(
            d <= req,
            FAC * (1.5 - 0.5 * (d / req) ** 2) / req,
            FAC / np.maximum(d, 1e-300),
        )
        out[start : start + step] = k @ strength
    return out
