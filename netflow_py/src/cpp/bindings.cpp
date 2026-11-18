// pybind11 bindings for NetFlowV2 (module netflow._netflow).
//
// Every upstream routine gets one wrapper. The wrappers add what the original command line program
// never needed: ordering checks, input validation, captured console output and releasable memory.
// The numerics are untouched. Upstream keeps all state in globals, so every bound function runs under
// one try-lock (see `locked`): a call made while another thread is inside NetFlow, or made again by the
// thread that is already inside it, raises instead of racing or deadlocking.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "runtime.h"

namespace py = pybind11;
namespace rt = netflow_rt;

// --- upstream global state (defined in globals.cpp) -------------------------
extern int nseg, nnod, nnodbc, nnodfl, nsegfl, mxx, myy, mzz, nodsegm;
extern int nitmax1, nitmax, varyviscosity, phaseseparation;
extern int *segtyp, *segname, *bcnodname, *bcnod, *bctyp, *nodname, *nodtyp;
extern int *nodrank, *nodout, *nk, *ista, *iend;
extern int **nodnod, **nodseg, **segnodname;
extern float pi1, facfp, vplas, mcvcorr, alx, aly, alz, lb, maxl;
extern float constvisc, consthd, tol, qtol, hdtol, omega, optw, optlam;
extern float *diam, *q, *qinput, *hd, *hdinput, *bcprfl, *bchd, *lseg, *qold, *hdold, *cond, *segpress;
extern float *bifpar, *cpar, *viscpar, *segvar, *nodvar, *xsl0, *xsl1, *xsl2;
extern float *qq, *tau, *length_weight, *histogramdisplay, *histogramweight;
extern float **cnode;
extern double *nodpress;

// --- upstream routines --------------------------------------------------------
void input();
void setuparrays1(int nseg, int nnod);
void flowtest();
void analyzenet();
void flow();
void solve(double *nodpress);
void putrank(void);
void dishem(void);
void dishem_generalized(void);
float viscor(float d, float h);
void writeflow();
void analyzeresults();
void histogram(float *var, float *weight, int n, const char filename[]);
void cmgui(float *segvar);
void picturenetwork(float *nodvar, float *segvar, const char fname[]);
void WriteExnodeHeader(FILE *exnode);
void WriteExelemHeader(FILE *exelem);

// --- Numerical Recipes allocators used to build state from Python ------------
float *vector(long nl, long nh);
int *ivector(long nl, long nh);
float **matrix(long nrl, long nrh, long ncl, long nch);
int **imatrix(long nrl, long nrh, long ncl, long nch);

namespace {

// Raised when a routine is called before the state it needs exists, or while another thread is busy.
struct StateError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::mutex g_mutex;
std::atomic<std::thread::id> g_owner{};  // thread currently inside a bound call (the default id when none)
std::string g_last_output;
bool g_echo = true;
bool g_topology = false;    // analyzenet() has built ista/iend/nodseg/lseg
bool g_ranked = false;      // putrank() has built nodrank/nodout
bool g_from_files = false;  // the loaded network came from input(), so Network.dat matches it

// Scalar globals reachable from Python. `writable` ones are parameters or file header values; the others
// are fixed by the loaded network.
struct IntScalar { const char *name; int *ptr; bool writable; };
struct FloatScalar { const char *name; float *ptr; bool writable; };

const IntScalar kIntScalars[] = {
    {"nseg", &nseg, false},       {"nnod", &nnod, false},     {"nnodbc", &nnodbc, false},
    {"nnodfl", &nnodfl, false},   {"nsegfl", &nsegfl, false}, {"nodsegm", &nodsegm, false},
    {"mxx", &mxx, true},          {"myy", &myy, true},        {"mzz", &mzz, true},
    {"nitmax", &nitmax, true},    {"nitmax1", &nitmax1, true},
    {"varyviscosity", &varyviscosity, true}, {"phaseseparation", &phaseseparation, true},
};

const FloatScalar kFloatScalars[] = {
    {"pi1", &pi1, false},     {"facfp", &facfp, true}, {"vplas", &vplas, true},   {"mcvcorr", &mcvcorr, true},
    {"alx", &alx, true},      {"aly", &aly, true},     {"alz", &alz, true},       {"lb", &lb, true},
    {"maxl", &maxl, true},    {"constvisc", &constvisc, true}, {"consthd", &consthd, true},
    {"tol", &tol, true},      {"qtol", &qtol, true},   {"hdtol", &hdtol, true},   {"omega", &omega, true},
    {"optw", &optw, true},    {"optlam", &optlam, true},
};

// True if a segment carries flow (segtyp 4 or 5).
// Args: iseg - 1-based segment index. Returns: whether the segment is a flowing one.
bool flowing(int iseg) { return segtyp[iseg] == 4 || segtyp[iseg] == 5; }

// Allocates the 1-based vector behind a global pointer if it does not exist yet.
// Args: ptr - the global pointer (updated); n - vector length. Returns: the vector.
float *ensure_vector(float *&ptr, int n) {
    if (ptr == nullptr) {
        rt::set_group(rt::GROUP_STATE);
        ptr = vector(1, n);
    }
    return ptr;
}

// Copies an array into elements 1..N of a 1-based vector.
// Args: dst - the vector; src - the values. Returns: nothing.
template <std::size_t N>
void fill(float *dst, const std::array<float, N> &src) {
    for (std::size_t i = 0; i < N; i++) dst[i + 1] = src[i];
}

// Sets the projection plane used by picturenetwork (the contents of ContourParams.dat).
// Args: origin, corner1, corner2 - the three plane points. Returns: nothing.
void set_contour_plane(std::array<float, 3> origin, std::array<float, 3> corner1, std::array<float, 3> corner2) {
    fill(ensure_vector(xsl0, 3), origin);
    fill(ensure_vector(xsl1, 3), corner1);
    fill(ensure_vector(xsl2, 3), corner2);
}

// ---------------------------------------------------------------------------
// State lifetime
// ---------------------------------------------------------------------------
// Frees all NetFlow memory and forgets the loaded network.
// Args: keep_params - true keeps the rheology parameters and projection plane (the vectors are rebuilt and the
// scalars left alone); false also forgets them and zeroes every writable scalar parameter. Returns: nothing.
void reset_all(bool keep_params) {
    std::array<float, 3> bif{}, x0{}, x1{}, x2{};
    std::array<float, 4> c{};
    std::array<float, 6> v{};
    const bool has_params = bifpar && cpar && viscpar;
    const bool has_plane = xsl0 && xsl1 && xsl2;
    for (int i = 0; has_params && i < 6; i++) {
        if (i < 3) bif[i] = bifpar[i + 1];
        if (i < 4) c[i] = cpar[i + 1];
        v[i] = viscpar[i + 1];
    }
    for (int i = 0; has_plane && i < 3; i++) {
        x0[i] = xsl0[i + 1];
        x1[i] = xsl1[i + 1];
        x2[i] = xsl2[i + 1];
    }

    rt::close_open_files();
    rt::free_all();
    rt::set_group(rt::GROUP_STATE);
    segtyp = segname = bcnodname = bcnod = bctyp = nodname = nodtyp = nullptr;
    nodrank = nodout = nk = ista = iend = nullptr;
    nodnod = nodseg = segnodname = nullptr;
    diam = q = qinput = hd = hdinput = bcprfl = bchd = lseg = qold = hdold = cond = segpress = nullptr;
    bifpar = cpar = viscpar = segvar = nodvar = xsl0 = xsl1 = xsl2 = nullptr;
    qq = tau = length_weight = histogramdisplay = histogramweight = nullptr;
    cnode = nullptr;
    nodpress = nullptr;
    nseg = nnod = nnodbc = nnodfl = nsegfl = 0;
    g_topology = g_ranked = g_from_files = false;

    if (!keep_params) {
        nodsegm = 0;
        for (const auto &s : kIntScalars) *s.ptr = s.writable ? 0 : *s.ptr;
        for (const auto &s : kFloatScalars) *s.ptr = s.writable ? 0.0f : *s.ptr;
        return;
    }
    if (has_params) {
        fill(ensure_vector(bifpar, 3), bif);
        fill(ensure_vector(cpar, 4), c);
        fill(ensure_vector(viscpar, 6), v);
    }
    if (has_plane) set_contour_plane(x0, x1, x2);
}

// ---------------------------------------------------------------------------
// Ordering checks
// ---------------------------------------------------------------------------
// Pipeline stages a routine can require; each later stage also requires the network and work arrays.
enum class Stage { Params, Network, Arrays, Topology, Ranking };

// Throws StateError unless the state a routine needs exists.
// Args: stage - Params needs the rheology parameters; Network a loaded network; Arrays also setuparrays1();
// Topology also analyzenet(); Ranking also putrank(). Returns: nothing.
void require(Stage stage) {
    if (stage == Stage::Params) {
        if (!bifpar || !cpar || !viscpar)
            throw StateError("rheology parameters are not set: call input() or set_params() first");
        return;
    }
    if (!segname || !nodname || !bcnodname || nseg <= 0 || nnod <= 0)
        throw StateError("no network is loaded: call input() or set_network() first");
    if (stage == Stage::Network) return;
    if (!ista || !nodpress) throw StateError("work arrays are not allocated: call setuparrays1() first");
    if (stage == Stage::Arrays) return;
    if (!g_topology) throw StateError("network topology is not built: call analyzenet() first");
    if (stage == Stage::Topology) return;
    if (!g_ranked) throw StateError("flow ordering is not built: call putrank() first");
}

// ---------------------------------------------------------------------------
// Input validation. Upstream prints a message for these conditions (or does not notice them) and then
// carries on into out-of-bounds accesses or NaN results, so they are rejected up front.
// ---------------------------------------------------------------------------
// Rejects an invalid nodsegm and sizes whose array indexing overflows. Upstream allocates its matrices through
// Numerical Recipes imatrix/matrix, which compute rows * columns + 1 in a `long` (32 bits on Windows); a larger
// product wraps around and the arrays are then written out of bounds. Every matrix built by input(), set_network()
// and setuparrays1() is covered: nodsegm x nnod, 2 x nseg and 3 x nnod.
// Args: segments, nodes - nseg and nnod; per_node - nodsegm (maximum segments per node). Returns: nothing; throws
// ValueError for per_node below 1 or a product that does not fit.
void check_sizes(std::int64_t segments, std::int64_t nodes, std::int64_t per_node) {
    if (per_node < 1) throw py::value_error("nodsegm (maximum segments per node) must be at least 1");
    const std::int64_t limit = std::numeric_limits<std::int32_t>::max() - 1;
    const std::pair<const char *, std::int64_t> products[] = {
        {"nodsegm * nnod", per_node * nodes}, {"2 * nseg", 2 * segments}, {"3 * nnod", 3 * nodes}};
    for (const auto &[what, value] : products)
        if (value > limit)
            throw py::value_error(std::string("network too large for NetFlow: ") + what + " = " + std::to_string(value) +
                                  " exceeds " + std::to_string(limit) + ", the largest array size upstream can index");
}

// Checks the loaded network.
// Args: flowing_only - false before flowtest() (connectivity of all segments is checked, because flowtest uses
// them all); true afterwards (only segments of type 4 or 5 are checked and every boundary node must have a single
// segment, except that one without any segment is allowed unless it injects flow, which could never enter the
// network). Diameter, hematocrit and the "at least one flowing segment" rule only concern type 4 or 5 segments
// in both modes. Returns: nothing; throws ValueError describing the first problem found.
void validate_network(bool flowing_only) {
    check_sizes(nseg, nnod, nodsegm);
    std::unordered_map<int, int> index;
    index.reserve(static_cast<std::size_t>(nnod) * 2);
    for (int inod = 1; inod <= nnod; inod++) {
        if (nodname[inod] < 1)
            throw py::value_error("node names must be positive integers (found " + std::to_string(nodname[inod]) + ")");
        if (!index.emplace(nodname[inod], inod).second)
            throw py::value_error("duplicate node name " + std::to_string(nodname[inod]));
        for (int k = 1; k <= 3; k++)
            if (!std::isfinite(cnode[k][inod]))
                throw py::value_error("node " + std::to_string(nodname[inod]) + " has a non-finite coordinate");
    }

    std::vector<int> degree(static_cast<std::size_t>(nnod) + 1, 0);
    int used = 0;
    for (int iseg = 1; iseg <= nseg; iseg++) {
        const bool active = flowing(iseg);
        if (flowing_only && !active) continue;
        const std::string label = "segment " + std::to_string(segname[iseg]);
        if (segnodname[1][iseg] < 1 || segnodname[2][iseg] < 1)
            throw py::value_error(label + " refers to a node name below 1; node names must be positive integers");
        const auto from = index.find(segnodname[1][iseg]);
        const auto to = index.find(segnodname[2][iseg]);
        if (from == index.end())
            throw py::value_error(label + " starts at unknown node " + std::to_string(segnodname[1][iseg]));
        if (to == index.end())
            throw py::value_error(label + " ends at unknown node " + std::to_string(segnodname[2][iseg]));
        if (from->second == to->second) throw py::value_error(label + " starts and ends at the same node");
        if (!std::isfinite(diam[iseg])) throw py::value_error(label + " has a non-finite diameter");
        if (active) {
            if (!(diam[iseg] > 0.0f)) throw py::value_error(label + " has a non-positive diameter");
            if (!(hd[iseg] >= 0.0f && hd[iseg] < 1.0f))
                throw py::value_error(label + " has a hematocrit outside [0, 1)");
            used++;
        }
        for (int inod : {from->second, to->second}) {
            if (++degree[inod] > nodsegm)
                throw py::value_error("node " + std::to_string(nodname[inod]) + " has more than nodsegm = " +
                                      std::to_string(nodsegm) + " segments; raise nodsegm");
        }
    }
    if (used == 0) throw py::value_error("the network has no segments of type 4 or 5");

    bool pressure_boundary = false;
    std::unordered_set<int> seen;
    for (int inodbc = 1; inodbc <= nnodbc; inodbc++) {
        const std::string label = "boundary node " + std::to_string(bcnodname[inodbc]);
        if (bcnodname[inodbc] < 1) throw py::value_error("boundary node names must be positive integers");
        if (!seen.insert(bcnodname[inodbc]).second) throw py::value_error(label + " is listed more than once");
        const auto node = index.find(bcnodname[inodbc]);
        if (node == index.end()) throw py::value_error(label + " is not in the node list");
        if (flowing_only && degree[node->second] > 1)
            throw py::value_error(label + " is connected to more than one segment");
        if (flowing_only && degree[node->second] == 0 && bctyp[inodbc] != 0 && bcprfl[inodbc] != 0.0f)
            throw py::value_error(label + " injects flow but has no flowing segment, so the flow cannot enter the network");
        if (!(bchd[inodbc] >= 0.0f && bchd[inodbc] < 1.0f))
            throw py::value_error(label + " has a hematocrit outside [0, 1)");
        if (!std::isfinite(bcprfl[inodbc])) throw py::value_error(label + " has a non-finite pressure or flow");
        if (bctyp[inodbc] == 0) pressure_boundary = true;
    }
    if (!pressure_boundary)
        throw py::value_error("at least one boundary node must have a pressure condition (bctyp = 0)");
}

// ---------------------------------------------------------------------------
// Running upstream code
// ---------------------------------------------------------------------------
// Wraps a function so it runs under the global try-lock; this is the single place that serializes access to the
// upstream globals. It is applied to every function exposed to Python and the lock is held for the whole call.
// Args: fn - the function to expose. Returns: a callable with fn's signature that throws StateError if another
// thread is inside NetFlow or if the calling thread already is (a std::mutex must not be locked twice by one
// thread, which can happen when echoed output reaches a Python stdout that calls NetFlow).
template <class R, class... A>
auto locked(R (*fn)(A...)) {
    return [fn](A... args) -> R {
        if (g_owner.load() == std::this_thread::get_id())
            throw StateError("NetFlow was called again by the thread that is already inside it (for example from a "
                             "Python stdout that receives NetFlow's echoed output); calls cannot be nested");
        std::unique_lock<std::mutex> lock(g_mutex, std::try_to_lock);
        if (!lock.owns_lock())
            throw StateError("NetFlow is already running in another thread; it holds global state and cannot run "
                             "two calls at once");
        g_owner.store(std::this_thread::get_id());
        struct ClearOwner {
            ~ClearOwner() { g_owner.store(std::thread::id()); }
        } clear_owner;
        return fn(std::forward<A>(args)...);
    };
}

// Runs upstream code with the GIL released (the caller already holds the lock from `locked`), stores its
// console output for last_output() and echoes it to Python when enabled.
// Args: body - callable that calls the upstream routines. Returns: nothing; rethrows what the body threw once
// the output has been captured.
template <class Body>
void run(Body &&body) {
    std::exception_ptr error;
    {
        py::gil_scoped_release release;
        try {
            body();
        } catch (...) {
            error = std::current_exception();
            rt::close_open_files();
        }
    }
    rt::set_group(rt::GROUP_STATE);
    g_last_output = rt::take_output();
    if (g_echo && !g_last_output.empty()) py::print(g_last_output, py::arg("end") = "", py::arg("flush") = true);
    if (error) std::rethrow_exception(error);
}

// ---------------------------------------------------------------------------
// Array access
// ---------------------------------------------------------------------------
// Length category of an array.
enum class Len { Seg, Nod, Bc, N3, N4, N6, Hist };

// Element count of an array kind for the loaded network.
// Args: len - length category. Returns: the number of elements.
int length_of(Len len) {
    switch (len) {
        case Len::Seg: return nseg;
        case Len::Nod: return nnod;
        case Len::Bc: return nnodbc;
        case Len::N3: return 3;
        case Len::N4: return 4;
        case Len::N6: return 6;
        case Len::Hist: return std::max(nseg, nnod);
    }
    return 0;
}

// A named global int vector. `index` marks arrays holding 1-based positions into other arrays; Python sees them
// 0-based, with -1 for "unset". `computed_by` names the routine that fills a derived array (nullptr if the array is
// input data); derived arrays are read-only from Python.
struct IntArray { const char *name; int **ptr; Len len; bool index; const char *computed_by; };
// A named global float vector.
struct FloatArray { const char *name; float **ptr; Len len; };
// A named global int matrix stored [component][item]; `per_node` matrices have nodsegm components per node,
// the others two per segment. `index` and `computed_by` are as for IntArray.
struct IntMatrix { const char *name; int ***ptr; bool per_node; bool index; const char *computed_by; };

const IntArray kIntArrays[] = {
    {"segtyp", &segtyp, Len::Seg, false, nullptr},         {"segname", &segname, Len::Seg, false, nullptr},
    {"ista", &ista, Len::Seg, true, "analyzenet"},         {"iend", &iend, Len::Seg, true, "analyzenet"},
    {"nodname", &nodname, Len::Nod, false, nullptr},       {"nodtyp", &nodtyp, Len::Nod, false, "analyzenet"},
    {"nodrank", &nodrank, Len::Nod, true, "putrank"},      {"nodout", &nodout, Len::Nod, false, "putrank"},
    {"nk", &nk, Len::Nod, false, "putrank"},               {"bcnodname", &bcnodname, Len::Bc, false, nullptr},
    {"bcnod", &bcnod, Len::Bc, true, "analyzenet"},        {"bctyp", &bctyp, Len::Bc, false, nullptr},
};

const FloatArray kFloatArrays[] = {
    {"diam", &diam, Len::Seg},         {"q", &q, Len::Seg},           {"hd", &hd, Len::Seg},
    {"lseg", &lseg, Len::Seg},         {"qold", &qold, Len::Seg},     {"hdold", &hdold, Len::Seg},
    {"cond", &cond, Len::Seg},         {"segpress", &segpress, Len::Seg},
    {"segvar", &segvar, Len::Seg},     {"qq", &qq, Len::Seg},         {"tau", &tau, Len::Seg},
    {"qinput", &qinput, Len::Seg},     {"hdinput", &hdinput, Len::Seg},
    {"nodvar", &nodvar, Len::Nod},     {"length_weight", &length_weight, Len::Nod},
    {"bcprfl", &bcprfl, Len::Bc},      {"bchd", &bchd, Len::Bc},
    {"bifpar", &bifpar, Len::N3},      {"cpar", &cpar, Len::N4},      {"viscpar", &viscpar, Len::N6},
    {"xsl0", &xsl0, Len::N3},          {"xsl1", &xsl1, Len::N3},      {"xsl2", &xsl2, Len::N3},
    {"histogramdisplay", &histogramdisplay, Len::Hist},
    {"histogramweight", &histogramweight, Len::Hist},
};

// Upstream stores matrices as [component][item]; Python sees (item, component).
const IntMatrix kIntMatrices[] = {
    {"segnodname", &segnodname, false, false, nullptr},
    {"nodnod", &nodnod, true, true, "analyzenet"},
    {"nodseg", &nodseg, true, true, "analyzenet"},
};

// Lists the names accepted by get_array and set_array. Args: none. Returns: the names.
std::vector<std::string> array_names() {
    std::vector<std::string> names;
    for (const auto &a : kIntArrays) names.emplace_back(a.name);
    for (const auto &a : kFloatArrays) names.emplace_back(a.name);
    for (const auto &a : kIntMatrices) names.emplace_back(a.name);
    names.emplace_back("cnode");
    names.emplace_back("nodpress");
    return names;
}

// Copies a global array to Python (index arrays 0-based, -1 meaning unset).
// Args: name - array name. Returns: a NumPy array, or None if the array is not allocated;
// throws KeyError for an unknown name.
py::object get_array(const std::string &name) {
    for (const auto &a : kIntArrays) {
        if (name != a.name) continue;
        if (*a.ptr == nullptr) return py::none();
        const int n = length_of(a.len);
        py::array_t<int> out(n);
        auto view = out.mutable_unchecked<1>();
        for (int i = 0; i < n; i++) view(i) = (*a.ptr)[i + 1] - (a.index ? 1 : 0);
        return std::move(out);
    }
    for (const auto &a : kFloatArrays) {
        if (name != a.name) continue;
        if (*a.ptr == nullptr) return py::none();
        const int n = length_of(a.len);
        py::array_t<float> out(n);
        auto view = out.mutable_unchecked<1>();
        for (int i = 0; i < n; i++) view(i) = (*a.ptr)[i + 1];
        return std::move(out);
    }
    for (const auto &a : kIntMatrices) {
        if (name != a.name) continue;
        if (*a.ptr == nullptr) return py::none();
        const int rows = a.per_node ? nnod : nseg;
        const int cols = a.per_node ? nodsegm : 2;
        py::array_t<int> out({rows, cols});
        auto view = out.mutable_unchecked<2>();
        for (int i = 0; i < rows; i++)
            for (int k = 0; k < cols; k++) view(i, k) = (*a.ptr)[k + 1][i + 1] - (a.index ? 1 : 0);
        return std::move(out);
    }
    if (name == "cnode") {
        if (cnode == nullptr) return py::none();
        py::array_t<float> out({nnod, 3});
        auto view = out.mutable_unchecked<2>();
        for (int i = 0; i < nnod; i++)
            for (int k = 0; k < 3; k++) view(i, k) = cnode[k + 1][i + 1];
        return std::move(out);
    }
    if (name == "nodpress") {
        if (nodpress == nullptr) return py::none();
        py::array_t<double> out(nnod);
        auto view = out.mutable_unchecked<1>();
        for (int i = 0; i < nnod; i++) view(i) = nodpress[i + 1];
        return std::move(out);
    }
    throw py::key_error("unknown NetFlow array '" + name + "'");
}

using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

// Throws ValueError unless an array has the required shape.
// Args: values - the array; name - array name for the message; shape - required shape. Returns: nothing.
void expect_shape(const py::array &values, const std::string &name, std::vector<py::ssize_t> shape) {
    bool ok = values.ndim() == static_cast<py::ssize_t>(shape.size());
    for (std::size_t i = 0; ok && i < shape.size(); i++) ok = values.shape(static_cast<py::ssize_t>(i)) == shape[i];
    if (ok) return;
    std::string wanted = "(";
    for (std::size_t i = 0; i < shape.size(); i++) wanted += (i ? ", " : "") + std::to_string(shape[i]);
    wanted += shape.size() == 1 ? ",)" : ")";
    throw py::value_error("array '" + name + "' must have shape " + wanted);
}

// Overwrites a global array from Python (same layout get_array returns).
// Args: name - array name; values - new contents. Returns: nothing; throws KeyError for an unknown name,
// StateError if the array is not allocated and ValueError for a wrong shape, a derived array (those are computed by
// analyzenet or putrank) or a non-finite value in an integer array.
void set_array(const std::string &name, const DoubleArray &values) {
    for (const auto &a : kIntArrays) {
        if (name != a.name) continue;
        if (a.computed_by) throw py::value_error("array '" + name + "' is computed by " + a.computed_by + "() and is read-only");
        if (*a.ptr == nullptr) throw StateError("array '" + name + "' is not allocated yet");
        const int n = length_of(a.len);
        expect_shape(values, name, {n});
        auto view = values.unchecked<1>();
        for (int i = 0; i < n; i++)
            if (!(std::fabs(view(i)) < 2147483647.0)) throw py::value_error("array '" + name + "' needs finite integer values");
        for (int i = 0; i < n; i++) (*a.ptr)[i + 1] = static_cast<int>(std::lround(view(i)));
        if (name == "segtyp") g_topology = g_ranked = false;
        return;
    }
    for (const auto &a : kFloatArrays) {
        if (name != a.name) continue;
        if (*a.ptr == nullptr) throw StateError("array '" + name + "' is not allocated yet");
        const int n = length_of(a.len);
        expect_shape(values, name, {n});
        auto view = values.unchecked<1>();
        for (int i = 0; i < n; i++) (*a.ptr)[i + 1] = static_cast<float>(view(i));
        return;
    }
    for (const auto &a : kIntMatrices) {
        if (name != a.name) continue;
        if (a.computed_by) throw py::value_error("array '" + name + "' is computed by " + a.computed_by + "() and is read-only");
        if (*a.ptr == nullptr) throw StateError("array '" + name + "' is not allocated yet");
        const int rows = a.per_node ? nnod : nseg;
        const int cols = a.per_node ? nodsegm : 2;
        expect_shape(values, name, {rows, cols});
        auto view = values.unchecked<2>();
        for (int i = 0; i < rows; i++)
            for (int k = 0; k < cols; k++)
                if (!(std::fabs(view(i, k)) < 2147483647.0)) throw py::value_error("array '" + name + "' needs finite integer values");
        for (int i = 0; i < rows; i++)
            for (int k = 0; k < cols; k++) (*a.ptr)[k + 1][i + 1] = static_cast<int>(std::lround(view(i, k)));
        if (name == "segnodname") g_topology = g_ranked = false;
        return;
    }
    if (name == "cnode") {
        if (cnode == nullptr) throw StateError("array 'cnode' is not allocated yet");
        expect_shape(values, name, {nnod, 3});
        auto view = values.unchecked<2>();
        for (int i = 0; i < nnod; i++)
            for (int k = 0; k < 3; k++) cnode[k + 1][i + 1] = static_cast<float>(view(i, k));
        g_topology = g_ranked = false;
        return;
    }
    if (name == "nodpress") {
        if (nodpress == nullptr) throw StateError("array 'nodpress' is not allocated yet");
        expect_shape(values, name, {nnod});
        auto view = values.unchecked<1>();
        for (int i = 0; i < nnod; i++) nodpress[i + 1] = view(i);
        return;
    }
    throw py::key_error("unknown NetFlow array '" + name + "'");
}

// ---------------------------------------------------------------------------
// Scalar access
// ---------------------------------------------------------------------------
// Reads every scalar global. Args: none. Returns: a dict from name to value.
py::dict get_scalars() {
    py::dict out;
    for (const auto &s : kIntScalars) out[s.name] = *s.ptr;
    for (const auto &s : kFloatScalars) out[s.name] = *s.ptr;
    return out;
}

// Sets one writable scalar global.
// Args: name - scalar name; value - new value. Returns: nothing; throws KeyError for an unknown name and
// ValueError for a read-only one or for an integer scalar given a value that is not an integer within the
// 32-bit range.
void set_scalar(const std::string &name, double value) {
    for (const auto &s : kIntScalars) {
        if (name != s.name) continue;
        if (!s.writable) throw py::value_error("'" + name + "' is read-only; it is fixed by the loaded network");
        if (!(std::floor(value) == value && std::fabs(value) <= 2147483647.0))
            throw py::value_error("'" + name + "' needs an integer value within the 32-bit range");
        *s.ptr = static_cast<int>(value);
        return;
    }
    for (const auto &s : kFloatScalars) {
        if (name != s.name) continue;
        if (!s.writable) throw py::value_error("'" + name + "' is read-only");
        *s.ptr = static_cast<float>(value);
        return;
    }
    throw py::key_error("unknown NetFlow scalar '" + name + "'");
}

// ---------------------------------------------------------------------------
// Building state from Python
// ---------------------------------------------------------------------------
// Sets the rheology and solver parameters like input() does for RheolParams.dat, including the derived
// facfp and mcvcorr. Args: the values in file order; mcv_in is the mean cell volume. Returns: nothing;
// throws ValueError if the mean cell volume is not positive.
void set_params(std::array<float, 3> bifpar_in, std::array<float, 4> cpar_in, std::array<float, 6> viscpar_in,
                int nitmax_in, float tol_in, float omega_in, int nitmax1_in, float qtol_in, float hdtol_in,
                float optw_in, float optlam_in, float constvisc_in, float vplas_in, float mcv_in, float consthd_in,
                int varyviscosity_in, int phaseseparation_in) {
    if (!(mcv_in > 0.0f)) throw py::value_error("mcv (mean cell volume) must be positive");
    fill(ensure_vector(bifpar, 3), bifpar_in);
    fill(ensure_vector(cpar, 4), cpar_in);
    fill(ensure_vector(viscpar, 6), viscpar_in);
    nitmax = nitmax_in;
    tol = tol_in;
    omega = omega_in;
    nitmax1 = nitmax1_in;
    qtol = qtol_in;
    hdtol = hdtol_in;
    optw = optw_in;
    optlam = optlam_in;
    constvisc = constvisc_in;
    vplas = vplas_in;
    consthd = consthd_in;
    varyviscosity = varyviscosity_in;
    phaseseparation = phaseseparation_in;
    // Same expressions as input().
    facfp = pi1 * 1333. / 128. / 0.01 * 60. / 1.e6;
    mcvcorr = pow(92. / mcv_in, 0.33333);
}

using FloatInput = py::array_t<float, py::array::c_style | py::array::forcecast>;

// Converts an integer-valued argument of set_network, refusing values an int cast would silently change.
// Args: values - the array (any numeric dtype); name - argument name for the message. Returns: the values in C
// order; throws ValueError for a non-finite, non-integral or out of 32-bit range value.
std::vector<int> to_ints(const DoubleArray &values, const char *name) {
    std::vector<int> out(static_cast<std::size_t>(values.size()));
    for (std::size_t i = 0; i < out.size(); i++) {
        const double v = values.data()[i];
        if (!(std::floor(v) == v && std::fabs(v) <= 2147483647.0))
            throw py::value_error(std::string("argument '") + name +
                                  "' must contain integers within the 32-bit range (found " + std::to_string(v) + ")");
        out[i] = static_cast<int>(v);
    }
    return out;
}

// Loads a network from arrays instead of Network.dat, replacing any previous network but keeping the
// parameters. Args: the columns of Network.dat (names, not indices, for node references); q_in and hd_in
// are optional initial flows and hematocrits. Returns: nothing; throws ValueError for bad shapes, a name or type
// that is not an integer within the 32-bit range, sizes upstream cannot index, or an invalid network (in which
// case no network stays loaded).
void set_network(const DoubleArray &segname_in, const DoubleArray &segtyp_in, const DoubleArray &segnodname_in,
                 const FloatInput &diam_in, const DoubleArray &nodname_in, const FloatInput &cnode_in,
                 const DoubleArray &bcnodname_in, const DoubleArray &bctyp_in, const FloatInput &bcprfl_in,
                 const FloatInput &bchd_in, int nodsegm_in, const py::object &q_in, const py::object &hd_in) {
    if (segname_in.ndim() != 1 || segname_in.shape(0) < 1) throw py::value_error("segname must be a non-empty 1-D array");
    if (nodname_in.ndim() != 1 || nodname_in.shape(0) < 2) throw py::value_error("nodname must list at least two nodes");
    if (bcnodname_in.ndim() != 1 || bcnodname_in.shape(0) < 1)
        throw py::value_error("bcnodname must list at least one boundary node");
    const py::ssize_t ns = segname_in.shape(0), nn = nodname_in.shape(0), nb = bcnodname_in.shape(0);
    expect_shape(segtyp_in, "segtyp", {ns});
    expect_shape(diam_in, "diam", {ns});
    expect_shape(segnodname_in, "segnodname", {ns, 2});
    expect_shape(cnode_in, "cnode", {nn, 3});
    expect_shape(bctyp_in, "bctyp", {nb});
    expect_shape(bcprfl_in, "bcprfl", {nb});
    expect_shape(bchd_in, "bchd", {nb});
    check_sizes(ns, nn, nodsegm_in);
    const std::vector<int> names = to_ints(segname_in, "segname"), types = to_ints(segtyp_in, "segtyp"),
                           ends = to_ints(segnodname_in, "segnodname"), node_names = to_ints(nodname_in, "nodname"),
                           bc_names = to_ints(bcnodname_in, "bcnodname"), bc_types = to_ints(bctyp_in, "bctyp");
    FloatInput q_arr, hd_arr;
    if (!q_in.is_none()) {
        q_arr = q_in.cast<FloatInput>();
        expect_shape(q_arr, "q", {ns});
    }
    if (!hd_in.is_none()) {
        hd_arr = hd_in.cast<FloatInput>();
        expect_shape(hd_arr, "hd", {ns});
    }

    reset_all(true);
    nseg = static_cast<int>(ns);
    nnod = static_cast<int>(nn);
    nnodbc = static_cast<int>(nb);
    nodsegm = nodsegm_in;
    segname = ivector(1, nseg);
    segtyp = ivector(1, nseg);
    segnodname = imatrix(1, 2, 1, nseg);
    diam = vector(1, nseg);
    q = vector(1, nseg);
    hd = vector(1, nseg);
    nodname = ivector(1, nnod);
    cnode = matrix(1, 3, 1, nnod);
    bcnodname = ivector(1, nnodbc);
    bcnod = ivector(1, nnodbc);
    bctyp = ivector(1, nnodbc);
    bcprfl = vector(1, nnodbc);
    bchd = vector(1, nnodbc);

    auto diams = diam_in.unchecked<1>();
    for (int i = 0; i < nseg; i++) {
        segname[i + 1] = names[i];
        segtyp[i + 1] = types[i];
        segnodname[1][i + 1] = ends[2 * i];
        segnodname[2][i + 1] = ends[2 * i + 1];
        diam[i + 1] = diams(i);
        q[i + 1] = q_in.is_none() ? 0.0f : q_arr.at(i);
        hd[i + 1] = hd_in.is_none() ? 0.0f : hd_arr.at(i);
    }
    auto coords = cnode_in.unchecked<2>();
    for (int i = 0; i < nnod; i++) {
        nodname[i + 1] = node_names[i];
        for (int k = 0; k < 3; k++) cnode[k + 1][i + 1] = coords(i, k);
    }
    auto bc_values = bcprfl_in.unchecked<1>();
    auto bc_hd = bchd_in.unchecked<1>();
    for (int i = 0; i < nnodbc; i++) {
        bcnodname[i + 1] = bc_names[i];
        bctyp[i + 1] = bc_types[i];
        bcprfl[i + 1] = bc_values(i);
        bchd[i + 1] = bc_hd(i);
    }
    try {
        validate_network(false);
    } catch (...) {
        reset_all(true);
        throw;
    }
}

// ---------------------------------------------------------------------------
// Wrappers
// ---------------------------------------------------------------------------
// Python input(): reads RheolParams.dat, Network.dat and ContourParams.dat from the working directory.
// Any failure leaves no state behind (a half-read file would otherwise look like a loaded network).
// Args: none. Returns: nothing; throws OSError if a file cannot be opened and ValueError if Network.dat
// has no counts, an invalid nodsegm or sizes upstream cannot index.
void py_input() {
    reset_all(false);
    try {
        run([] { input(); });
        if (nseg <= 0 || nnod <= 0 || nnodbc <= 0)
            throw py::value_error("Network.dat could not be parsed: segment, node or boundary node count is missing");
        check_sizes(nseg, nnod, nodsegm);
        g_from_files = true;
    } catch (...) {
        reset_all(false);
        throw;
    }
}

// Python setuparrays1(): allocates the per-segment and per-node work arrays.
// Args: nseg_in, nnod_in - optional sizes that must match the loaded network. Returns: nothing; throws ValueError
// for sizes that do not match or that upstream cannot index (checked before anything is allocated).
void py_setuparrays1(const py::object &nseg_in, const py::object &nnod_in) {
    require(Stage::Network);
    check_sizes(nseg, nnod, nodsegm);
    if ((!nseg_in.is_none() && nseg_in.cast<int>() != nseg) || (!nnod_in.is_none() && nnod_in.cast<int>() != nnod))
        throw py::value_error("setuparrays1 sizes must match the loaded network (nseg = " + std::to_string(nseg) +
                              ", nnod = " + std::to_string(nnod) + ")");
    rt::free_group(rt::GROUP_ARRAYS);
    nodtyp = nodrank = nodout = nk = ista = iend = nullptr;
    nodnod = nodseg = nullptr;
    lseg = qold = hdold = cond = segpress = segvar = nodvar = nullptr;
    qq = tau = length_weight = histogramdisplay = histogramweight = nullptr;
    nodpress = nullptr;
    g_topology = g_ranked = false;
    run([] {
        rt::set_group(rt::GROUP_ARRAYS);
        setuparrays1(nseg, nnod);
    });
}

// Python flowtest(): sets segtyp to 0 for segments that cannot carry flow. Args: none. Returns: nothing.
void py_flowtest() {
    require(Stage::Arrays);
    validate_network(false);
    g_topology = g_ranked = false;
    run([] {
        std::srand(1);  // flowtest() draws rand() pressures; reseed so every call behaves like a fresh process
        flowtest();
    });
}

// Python analyzenet(): builds connectivity and segment lengths. Args: none. Returns: nothing.
void py_analyzenet() {
    require(Stage::Arrays);
    validate_network(true);
    g_topology = g_ranked = false;
    run([] { analyzenet(); });
    for (int iseg = 1; iseg <= nseg; iseg++) {
        if (flowing(iseg) && !(lseg[iseg] > 0.0f))
            throw py::value_error("segment " + std::to_string(segname[iseg]) +
                                  " has zero length: its two nodes share the same coordinates");
    }
    g_topology = true;
}

// Python flow(): nonlinear solve for flows, pressures and hematocrits.
// Args: none. Returns: nothing; throws RuntimeError if the result contains NaN or infinity.
void py_flow() {
    require(Stage::Topology);
    require(Stage::Params);
    run([] { flow(); });
    g_ranked = phaseseparation == 1;
    bool finite = true;
    for (int iseg = 1; iseg <= nseg; iseg++)
        if (flowing(iseg)) finite = finite && std::isfinite(q[iseg]) && std::isfinite(hd[iseg]);
    for (int inod = 1; inod <= nnod; inod++) finite = finite && std::isfinite(nodpress[inod]);
    if (!finite)
        throw std::runtime_error(
            "flow() produced non-finite flows, hematocrits or pressures; check the diameters, hematocrits and "
            "viscosity parameters");
}

// Python solve(): linear pressure solve for the current conductances.
// Args: pressures - optional starting nodpress. Returns: nodpress after the solve; throws StateError if a flowing
// segment has no positive finite conductance (call flow() or set cond first).
py::object py_solve(const py::object &pressures) {
    require(Stage::Topology);
    require(Stage::Params);
    for (int iseg = 1; iseg <= nseg; iseg++)
        if (flowing(iseg) && !(cond[iseg] > 0.0f && std::isfinite(cond[iseg])))
            throw StateError("segment " + std::to_string(segname[iseg]) +
                             " has no positive finite conductance: call flow() or set the cond array first");
    if (!pressures.is_none()) set_array("nodpress", pressures.cast<DoubleArray>());
    run([] { solve(nodpress); });
    return get_array("nodpress");
}

// Python putrank(): orders nodes by flow direction. Args: none. Returns: nothing.
void py_putrank() {
    require(Stage::Topology);
    run([] { putrank(); });
    g_ranked = true;
}

// Python dishem(): hematocrit partition at bifurcations. Args: none. Returns: nothing.
void py_dishem() {
    require(Stage::Ranking);
    require(Stage::Params);
    run([] { dishem(); });
}

// Python dishem_generalized(): hematocrit partition at nodes with any number of segments.
// Args: none. Returns: nothing.
void py_dishem_generalized() {
    require(Stage::Ranking);
    require(Stage::Params);
    run([] { dishem_generalized(); });
}

// Python viscor(): apparent viscosity law, vectorized over its arguments.
// Args: d - diameter(s) in um; h - discharge hematocrit(s). Returns: viscosity in cP (scalar or array).
py::object py_viscor(const py::object &d, const py::object &h) {
    require(Stage::Params);
    return py::cpp_function(py::vectorize([](float dd, float hh) { return viscor(dd, hh); }))(d, h);
}

// Python writeflow(): writes Current/NetworkNew.dat with the computed flows. It merges the in-memory flows into the
// Network.dat of the working directory, so the network must have been loaded from it by input().
// Args: none. Returns: nothing.
void py_writeflow() {
    require(Stage::Network);
    if (!g_from_files)
        throw StateError(
            "writeflow() merges the computed flows into the Network.dat of the working directory, which only matches "
            "a network loaded with input(); to save a network given to set_network() use Network.to_file");
    run([] { writeflow(); });
}

// Python analyzeresults(): statistics, Current/Results.out and the histogram files.
// Args: none. Returns: nothing; throws StateError unless all flowing segments have finite flows (at least one
// nonzero) that match the nodal pressures, and all nodal pressures are finite with magnitude below 1e6.
void py_analyzeresults() {
    require(Stage::Topology);
    require(Stage::Params);
    bool any_flow = false, finite = true, consistent = true;
    for (int iseg = 1; iseg <= nseg; iseg++) {
        if (!flowing(iseg)) continue;
        finite = finite && std::isfinite(q[iseg]);
        any_flow = any_flow || q[iseg] != 0.0f;
        consistent = consistent && !(q[iseg] != 0.0f && nodpress[ista[iseg]] == nodpress[iend[iseg]]);
    }
    for (int inod = 1; inod <= nnod; inod++) finite = finite && std::fabs(nodpress[inod]) < 1e6;
    if (!finite)
        throw StateError("some segment flows or nodal pressures are not finite (or exceed 1e6): the flow solution failed");
    if (!consistent)
        throw StateError("a segment has flow but equal end pressures: the flows and pressures are inconsistent, rerun flow()");
    if (!any_flow) throw StateError("all segment flows are zero: call flow() before analyzeresults()");
    run([] { analyzeresults(); });
}

// Python histogram(): writes a weighted histogram table and PostScript plot.
// Args: var - values; weight - weights; filename - output table path. Returns: nothing; throws ValueError for
// a path longer than 95 characters (upstream copies it into a 100 character buffer; use set_workdir and a short
// relative name), non-finite values or weights, negative weights or values above 1e8 in magnitude.
void py_histogram(const FloatInput &var, const FloatInput &weight, const std::string &filename) {
    if (var.ndim() != 1 || weight.ndim() != 1 || var.shape(0) != weight.shape(0) || var.shape(0) < 1)
        throw py::value_error("var and weight must be non-empty 1-D arrays of equal length");
    if (filename.size() > 95)
        throw py::value_error("histogram file name is longer than 95 characters; use set_workdir() and a short relative name");
    const int n = static_cast<int>(var.shape(0));
    std::vector<float> v(static_cast<std::size_t>(n) + 1), w(static_cast<std::size_t>(n) + 1);
    double total = 0.0;
    for (int i = 0; i < n; i++) {
        v[i + 1] = var.at(i);
        w[i + 1] = weight.at(i);
        if (!std::isfinite(v[i + 1]) || !std::isfinite(w[i + 1]))
            throw py::value_error("histogram values and weights must be finite");
        if (w[i + 1] < 0.0f) throw py::value_error("histogram weights must not be negative");
        if (std::fabs(v[i + 1]) > 1e8f) throw py::value_error("histogram values must not exceed 1e8 in magnitude");
        total += w[i + 1];
    }
    if (!(total > 0.0)) throw py::value_error("histogram weights must sum to a positive value");
    run([&] { histogram(v.data(), w.data(), n, filename.c_str()); });
}

// Chooses the data a cmgui or picturenetwork call uses: a 1-based copy of a Python array or the global array.
// Args: values - Python array or None; global - global array used for None; n - length; name - for messages;
// buffer - storage for the copy. Returns: pointer to a 1-based array of n floats.
float *resolve_var(const py::object &values, float *global, int n, const char *name, std::vector<float> &buffer) {
    if (values.is_none()) {
        if (global == nullptr) throw StateError(std::string(name) + " is not allocated: call setuparrays1() first");
        return global;
    }
    const FloatInput arr = values.cast<FloatInput>();
    expect_shape(arr, name, {n});
    buffer.assign(static_cast<std::size_t>(n) + 1, 0.0f);
    for (int i = 0; i < n; i++) buffer[i + 1] = arr.at(i);
    return buffer.data();
}

// Python cmgui(): writes Current/network.exelem and network.exnode.
// Args: segvar_in - per-segment values or None for the global segvar. Returns: nothing.
void py_cmgui(const py::object &segvar_in) {
    require(Stage::Topology);
    std::vector<float> buffer;
    float *values = resolve_var(segvar_in, segvar, nseg, "segvar", buffer);
    run([&] { cmgui(values); });
}

// Python picturenetwork(): writes a PostScript projection of the network.
// Args: nodvar_in, segvar_in - per-node and per-segment values or None for the globals; fname - output path.
// Returns: nothing.
void py_picturenetwork(const py::object &nodvar_in, const py::object &segvar_in, const std::string &fname) {
    require(Stage::Topology);
    if (!xsl0 || !xsl1 || !xsl2)
        throw StateError("projection plane is not set: call input() or set_contour_plane() first");
    std::vector<float> node_buffer, seg_buffer;
    float *node_values = resolve_var(nodvar_in, nodvar, nnod, "nodvar", node_buffer);
    float *seg_values = resolve_var(segvar_in, segvar, nseg, "segvar", seg_buffer);
    run([&] { picturenetwork(node_values, seg_values, fname.c_str()); });
}

// Runs an upstream header writer on a newly created file.
// Args: path - file to create; writer - upstream routine taking the FILE*. Returns: nothing.
template <class Writer>
void write_header(const std::string &path, Writer writer) {
    run([&] {
        FILE *fp = rt::open_file(path.c_str(), "w");
        writer(fp);
        rt::close_file(fp);
    });
}

// Reports which parts of the pipeline state exist, judged by the same rules require() enforces.
// Args: none. Returns: a dict of booleans.
py::dict stage() {
    const auto exists = [](Stage needed) {
        try {
            require(needed);
            return true;
        } catch (const StateError &) {
            return false;
        }
    };
    py::dict out;
    out["params"] = exists(Stage::Params);
    out["contour_plane"] = xsl0 && xsl1 && xsl2;
    out["network"] = exists(Stage::Network);
    out["arrays"] = exists(Stage::Arrays);
    out["topology"] = exists(Stage::Topology);
    out["ranked"] = exists(Stage::Ranking);
    return out;
}

}  // namespace

PYBIND11_MODULE(_netflow, m) {
    m.doc() = "Bindings for NetFlowV2 (Secomb): blood flow in microvascular networks.";

    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const rt::FileError &e) {
            PyErr_SetString(PyExc_OSError, e.what());
        }
    });

    // Upstream routines, in the order main() calls them.
    m.def("input", locked(&py_input),
          "Read RheolParams.dat, Network.dat and ContourParams.dat from the working directory. "
          "Discards any previously loaded state.");
    m.def("setuparrays1", locked(&py_setuparrays1), py::arg("nseg") = py::none(), py::arg("nnod") = py::none(),
          "Allocate the per-segment and per-node work arrays for the loaded network.");
    m.def("flowtest", locked(&py_flowtest),
          "Identify segments that cannot carry flow and set their segtyp to 0.");
    m.def("analyzenet", locked(&py_analyzenet),
          "Build node/segment connectivity (ista, iend, nodtyp, nodseg, nodnod) and segment lengths.");
    m.def("flow", locked(&py_flow),
          "Nonlinear solve for flows, pressures and hematocrits (viscosity law and phase separation). "
          "Raises RuntimeError if the result is not finite.");
    m.def("solve", locked(&py_solve), py::arg("nodpress") = py::none(),
          "Linear SOR solve for nodal pressures given the current conductances. Returns nodpress.");
    m.def("putrank", locked(&py_putrank), "Order nodes by flow direction (nodrank, nodout).");
    m.def("dishem", locked(&py_dishem), "Hematocrit partition at bifurcations (original version).");
    m.def("dishem_generalized", locked(&py_dishem_generalized),
          "Hematocrit partition for nodes with any number of segments.");
    m.def("viscor", locked(&py_viscor), py::arg("d"), py::arg("h"),
          "Apparent viscosity in cP for diameter d (um) and discharge hematocrit h. Accepts arrays.");
    m.def("writeflow", locked(&py_writeflow),
          "Copy Network.dat to Current/NetworkNew.dat with the computed flows and hematocrits. "
          "Only valid for a network loaded with input().");
    m.def("analyzeresults", locked(&py_analyzeresults),
          "Compute segpress, tau and statistics; write Current/Results.out and the histogram files.");
    m.def("histogram", locked(&py_histogram), py::arg("var"), py::arg("weight"), py::arg("filename"),
          "Write a weighted histogram table to `filename` and a PostScript plot to `filename`.ps.");
    m.def("cmgui", locked(&py_cmgui), py::arg("segvar") = py::none(),
          "Write Current/network.exelem and Current/network.exnode colored by segvar.");
    m.def("picturenetwork", locked(&py_picturenetwork), py::arg("nodvar") = py::none(), py::arg("segvar") = py::none(),
          py::arg("fname") = "Current/SegPress.ps",
          "Write a PostScript projection of the network onto the contour plane, colored by segvar.");
    m.def("write_exnode_header",
          locked(+[](const std::string &path) { write_header(path, &WriteExnodeHeader); }), py::arg("path"),
          "Write the cmgui .exnode header (WriteExnodeHeader) to a new file.");
    m.def("write_exelem_header",
          locked(+[](const std::string &path) { write_header(path, &WriteExelemHeader); }), py::arg("path"),
          "Write the cmgui .exelem header (WriteExelemHeader) to a new file.");

    // State construction without data files.
    m.def("set_params", locked(&set_params), py::arg("bifpar"), py::arg("cpar"), py::arg("viscpar"),
          py::arg("nitmax"), py::arg("tol"), py::arg("omega"), py::arg("nitmax1"), py::arg("qtol"), py::arg("hdtol"),
          py::arg("optw"), py::arg("optlam"), py::arg("constvisc"), py::arg("vplas"), py::arg("mcv"),
          py::arg("consthd"), py::arg("varyviscosity"), py::arg("phaseseparation"),
          "Set the rheology and solver parameters (the contents of RheolParams.dat).");
    m.def("set_contour_plane", locked(&set_contour_plane), py::arg("origin"), py::arg("corner1"), py::arg("corner2"),
          "Set the projection plane used by picturenetwork (the contents of ContourParams.dat).");
    m.def("set_network", locked(&set_network), py::arg("segname"), py::arg("segtyp"), py::arg("segnodname"),
          py::arg("diam"), py::arg("nodname"), py::arg("cnode"), py::arg("bcnodname"), py::arg("bctyp"),
          py::arg("bcprfl"), py::arg("bchd"), py::arg("nodsegm"), py::arg("q") = py::none(),
          py::arg("hd") = py::none(),
          "Load a network from arrays (the contents of Network.dat). Keeps parameters, drops everything else.");

    // State inspection and control. Every function takes the lock, so none of them can run while another
    // thread is inside NetFlow.
    m.def("array_names", locked(&array_names), "Names accepted by get_array and set_array.");
    m.def("get_array", locked(&get_array), py::arg("name"),
          "Copy of a global array, or None if it is not allocated. Index arrays are 0-based (-1 = unset).");
    m.def("set_array", locked(&set_array), py::arg("name"), py::arg("values"),
          "Overwrite a global array. Arrays computed by analyzenet or putrank are read-only.");
    m.def("get_scalars", locked(&get_scalars), "All scalar globals as a dict.");
    m.def("set_scalar", locked(&set_scalar), py::arg("name"), py::arg("value"), "Set one writable scalar global.");
    m.def("stage", locked(&stage), "Which parts of the pipeline state currently exist.");
    m.def("reset", locked(+[] { reset_all(false); }),
          "Free all NetFlow memory and forget the loaded network, the parameters and the projection plane "
          "(writable scalar parameters are zeroed).");
    m.def("set_workdir", locked(&rt::set_workdir), py::arg("path"),
          "Directory against which NetFlow resolves its relative file names. Empty string = process cwd.");
    m.def("get_workdir", locked(&rt::workdir), "The directory NetFlow resolves relative file names against.");
    m.def("set_echo", locked(+[](bool echo) { g_echo = echo; }), py::arg("echo"),
          "Whether text printed by NetFlow is forwarded to Python's stdout.");
    m.def("get_echo", locked(+[] { return g_echo; }), "Whether NetFlow output is forwarded to Python's stdout.");
    m.def("last_output", locked(+[] { return g_last_output; }), "Text printed by the most recent NetFlow call.");
    m.def("live_allocations", locked(&rt::live_allocations), "Number of live NetFlow heap blocks (for leak checks).");
}
