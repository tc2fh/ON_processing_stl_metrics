// Stand-ins for the GPU routines of upstream GreensV4_GPU, linked when the extension is built without CUDA.
// upstream greens.cpp and main.cpp reference them unconditionally; the bindings refuse to start a GPU run
// in such a build (see check_device in bindings.cpp), so these are never reached.
#include <stdexcept>

namespace {
// Args: none. Returns: never; throws logic_error.
[[noreturn]] void unavailable() { throw std::logic_error("greens was built without CUDA support"); }
}  // namespace

void bicgstabBLASDinit(int) { unavailable(); }
void bicgstabBLASDend(int) { unavailable(); }
void bicgstabBLASStinit(int) { unavailable(); }
void bicgstabBLASStend(int) { unavailable(); }
void tissueGPUinit(int, int) { unavailable(); }
void tissueGPUend(int, int) { unavailable(); }
void tissueGPUcopy() { unavailable(); }
void tissueGPU1c() { unavailable(); }
void tissueGPU2c() { unavailable(); }
void tissueGPU3c() { unavailable(); }
double bicgstabBLASD(double**, double*, double*, int, double, int) { unavailable(); }
float bicgstabBLASSt(float*, float*, int, float, int, float) { unavailable(); }
