// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <hip/hip_runtime_api.h>
#include <hip/hip_version.h>
#include <map>
#include <mutex>
#include <sys/mman.h>
#include <vector>

static size_t limit = 64UL << 20;
static unsigned device_flags = 0;

extern "C" {
void **__hipRegisterFatBinary(const void *) {
    static void *handle;
    return &handle;
}
void __hipUnregisterFatBinary(void **) {}
void __hipRegisterFunction(void **, const void *, char *, const char *, unsigned, uint3 *, uint3 *,
                           dim3 *, dim3 *, int *) {}
hipError_t hipGetDevice(int *dev) {
    *dev = 0;
    return hipSuccess;
}
hipError_t hipGetDeviceFlags(unsigned *flags) {
    *flags = device_flags;
    return hipSuccess;
}
hipError_t hipSetDeviceFlags(unsigned flags) {
    device_flags = flags;
    return hipSuccess;
}
hipError_t hipGetDeviceCount(int *count) {
    *count = 1;
    return hipSuccess;
}
const char *hipGetErrorName(hipError_t error) {
    return error == hipErrorOutOfMemory ? "hipErrorOutOfMemory" : "unknown shim error";
}
hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_tR0600 *p, int dev) {
    if (dev != 0)
        return hipErrorInvalidDevice;
    *p = {};
    std::strcpy(p->gcnArchName, "gfx1151");
    std::strcpy(p->name, "SnowLLM CPU control-flow test");
    p->multiProcessorCount = 20;
    p->totalGlobalMem = limit;
    p->maxThreadsPerBlock = 1024;
    p->l2CacheSize = 2 << 20;
    p->warpSize = 32;
    return hipSuccess;
}
hipError_t hipDeviceGetAttribute(int *value, hipDeviceAttribute_t attr, int dev) {
    if (dev != 0)
        return hipErrorInvalidDevice;
    if (attr != hipDeviceAttributeL2CacheSize) {
        std::fprintf(stderr, "unsupported device attribute %d\n", int(attr));
        std::abort();
    }
    *value = 2 << 20;
    return hipSuccess;
}
}

extern "C" hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessor(int *blocks, const void *, int,
                                                                   size_t) {
    *blocks = 2;
    return hipSuccess;
}
static void *model_mode;
static std::map<const void *, std::vector<unsigned char>> readbacks;
static unsigned model_launches, replays;
static hipStream_t capturing;
static unsigned long long capture_id;
static size_t first_launch;
static size_t used;
static size_t registrations;
static auto &allocations() {
    static auto *a = new std::map<void *, size_t>;
    return *a;
}
static std::mutex guard;

static bool contains(const void *p, size_t bytes);

static bool device_range(const void *p, size_t bytes) {
    std::lock_guard<std::mutex> lock(guard);
    auto it = allocations().upper_bound(const_cast<void *>(p));
    if (it == allocations().begin())
        return false;
    --it;
    size_t offset = uintptr_t(p) - uintptr_t(it->first);
    if (offset >= it->second)
        return false;
    if (bytes > it->second - offset) {
        std::fprintf(stderr, "HIP copy exceeds allocation\n");
        std::abort();
    }
    return true;
}

extern "C" {
hipError_t hipStreamCreateWithPriority(hipStream_t *out, unsigned, int) {
    if (!model_mode)
        std::abort();
    *out = reinterpret_cast<hipStream_t>(new char);
    return hipSuccess;
}
hipError_t hipStreamDestroy(hipStream_t stream) {
    if (!model_mode)
        std::abort();
    delete reinterpret_cast<char *>(stream);
    return hipSuccess;
}
hipError_t hipLaunchHostFunc(hipStream_t, hipHostFn_t fn, void *arg) {
    if (!model_mode)
        std::abort();
    fn(arg);
    return hipSuccess;
}
hipError_t hipStreamWaitEvent(hipStream_t, hipEvent_t e, unsigned flags) {
    if (!model_mode || flags)
        std::abort();
    return hipEventSynchronize(e);
}
hipError_t hipDeviceSynchronize() {
    // Mapped weight teardown synchronizes before unregistering the backing pages.
    std::lock_guard<std::mutex> lock(guard);
    if (registrations)
        return hipSuccess;
    return hipStreamSynchronize(nullptr);
}
hipError_t hipStreamSynchronize(hipStream_t stream) {
    if (!model_mode)
        std::abort();
    return hipSuccess;
}
hipError_t hipEventQuery(hipEvent_t e) {
    if (!model_mode)
        std::abort();
    return hipEventSynchronize(e);
}
void shim_clear_readbacks() { readbacks.clear(); }
void shim_readback(const void *src, const unsigned char *data, size_t size) {
    if (!model_mode || !src || !data || !size)
        std::abort();
    readbacks[src].assign(data, data + size);
}
hipError_t hipMemcpyAsync(void *dst, const void *src, size_t size, hipMemcpyKind kind, hipStream_t stream) {
    if (kind == hipMemcpyDefault) {
        bool from = device_range(src, size), to = device_range(dst, size);
        kind = to ? (from ? hipMemcpyDeviceToDevice : hipMemcpyHostToDevice)
                  : (from ? hipMemcpyDeviceToHost : hipMemcpyHostToHost);
    }
    if (model_mode && kind == hipMemcpyHostToHost) {
        std::lock_guard<std::mutex> lock(guard);
        if (contains(src, size)) {
            std::memmove(dst, src, size);
            return hipSuccess;
        }
    }
    if (model_mode && !stream && kind == hipMemcpyDeviceToHost) {
        auto it = readbacks.find(src);
        if (it != readbacks.end() && size <= it->second.size()) {
            std::memcpy(dst, it->second.data(), size);
            return hipSuccess;
        }
    }
    if (!model_mode || (kind != hipMemcpyHostToDevice && kind != hipMemcpyDeviceToDevice)) {
        std::fprintf(stderr, "unexpected HIP copy kind=%d bytes=%zu\n", int(kind), size);
        std::abort();
    }
    return hipSuccess;
}
hipError_t hipMemcpyWithStream(void *dst, const void *src, size_t size, hipMemcpyKind kind, hipStream_t stream) {
    return hipMemcpyAsync(dst, src, size, kind, stream);
}
hipError_t hipMemset(void *ptr, int value, size_t size) {
    return hipMemsetAsync(ptr, value, size, nullptr);
}
hipError_t hipMemsetAsync(void *, int, size_t, hipStream_t stream) {
    return hipStreamSynchronize(stream);
}
void __hipRegisterVar(void **, void *, char *, char *, int, size_t, int, int) {}
hipError_t hipSetDevice(int dev) { return dev == 0 ? hipSuccess : hipErrorInvalidDevice; }
hipError_t hipGetLastError() { return hipSuccess; }
hipError_t hipDriverGetVersion(int *out) {
    *out = HIP_VERSION;
    return hipSuccess;
}
hipError_t hipRuntimeGetVersion(int *out) {
    *out = HIP_VERSION;
    return hipSuccess;
}
hipError_t hipDeviceGetStreamPriorityRange(int *low, int *high) {
    *low = 0;
    *high = 0;
    return hipSuccess;
}
// Graph handles store the number of recorded dispatches.
unsigned shim_replays() { return replays; }
hipError_t hipThreadExchangeStreamCaptureMode(hipStreamCaptureMode *mode) {
    if (!model_mode)
        std::abort();
    static thread_local hipStreamCaptureMode current = hipStreamCaptureModeGlobal;
    std::swap(current, *mode);
    return hipSuccess;
}
hipError_t hipStreamBeginCapture(hipStream_t stream, hipStreamCaptureMode) {
    if (!model_mode || !stream || capturing)
        std::abort();
    capturing = stream;
    ++capture_id;
    first_launch = model_launches;
    return hipSuccess;
}
hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t *graph) {
    if (!capturing || capturing != stream)
        std::abort();
    *graph = reinterpret_cast<hipGraph_t>(new size_t(model_launches - first_launch));
    capturing = nullptr;
    return hipSuccess;
}
hipError_t hipStreamIsCapturing(hipStream_t stream, hipStreamCaptureStatus *status) {
    if (stream && !model_mode)
        std::abort();
    *status = capturing && stream == capturing ? hipStreamCaptureStatusActive : hipStreamCaptureStatusNone;
    return hipSuccess;
}
hipError_t hipStreamGetCaptureInfo(hipStream_t stream, hipStreamCaptureStatus *status,
                                   unsigned long long *id) {
    if (id)
        *id = capturing && stream == capturing ? capture_id : 0;
    return hipStreamIsCapturing(stream, status);
}
hipError_t hipGraphGetNodes(hipGraph_t graph, hipGraphNode_t *nodes, size_t *count) {
    if (!model_mode || nodes || !graph)
        std::abort();
    *count = *reinterpret_cast<size_t *>(graph);
    return hipSuccess;
}
hipError_t hipGraphInstantiateWithFlags(hipGraphExec_t *out, hipGraph_t graph, unsigned long long) {
    size_t count;
    if (hipGraphGetNodes(graph, nullptr, &count) != hipSuccess)
        std::abort();
    *out = reinterpret_cast<hipGraphExec_t>(new size_t(count));
    return hipSuccess;
}
hipError_t hipGraphInstantiate(hipGraphExec_t *out, hipGraph_t graph, hipGraphNode_t *error,
                               char *log, size_t size) {
    if (error || log || size)
        std::abort();
    return hipGraphInstantiateWithFlags(out, graph, 0);
}
hipError_t hipGraphLaunch(hipGraphExec_t graph, hipStream_t) {
    if (!model_mode || !graph || !*reinterpret_cast<size_t *>(graph) || capturing)
        std::abort();
    ++replays;
    return hipSuccess;
}
hipError_t hipGraphDestroy(hipGraph_t graph) {
    if (!model_mode)
        std::abort();
    delete reinterpret_cast<size_t *>(graph);
    return hipSuccess;
}
hipError_t hipGraphExecDestroy(hipGraphExec_t graph) {
    if (!model_mode)
        std::abort();
    delete reinterpret_cast<size_t *>(graph);
    return hipSuccess;
}
hipError_t hipMemGetInfo(size_t *avail, size_t *total) {
    std::lock_guard<std::mutex> lock(guard);
    *avail = limit - used;
    *total = limit;
    return hipSuccess;
}
hipError_t hipMalloc(void **ptr, size_t size) {
    std::lock_guard<std::mutex> lock(guard);
    if (!size) {
        *ptr = nullptr;
        return hipSuccess;
    }
    if (size > limit - used)
        return hipErrorOutOfMemory;
    auto p = mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED)
        return hipErrorOutOfMemory;
    allocations()[p] = size;
    used += size;
    *ptr = p;
    return hipSuccess;
}
hipError_t hipFree(void *ptr) {
    if (!ptr)
        return hipSuccess;
    std::lock_guard<std::mutex> lock(guard);
    auto &a = allocations();
    auto it = a.find(ptr);
    if (it == a.end() || munmap(ptr, it->second) != 0)
        std::abort();
    used -= it->second;
    a.erase(it);
    return hipSuccess;
}
}
extern "C" hipError_t hipDevicePrimaryCtxGetState(hipDevice_t dev, unsigned *flags, int *active) {
    if (dev != 0)
        return hipErrorInvalidDevice;
    *flags = 0;
    *active = 1;
    return hipSuccess;
}

// Registered weights belong to the caller. Only hipHostMalloc transfers ownership to HIP.
struct HostRange {
    size_t bytes;
    bool registered;
};
static auto &pinned() {
    static auto *a = new std::map<void *, HostRange>;
    return *a;
}
static bool contains(const void *p, size_t bytes = 1) {
    auto it = pinned().upper_bound(const_cast<void *>(p));
    if (it == pinned().begin())
        return false;
    --it;
    return bytes <= it->second.bytes && uintptr_t(p) - uintptr_t(it->first) <= it->second.bytes - bytes;
}
extern "C" {
hipError_t hipHostRegister(void *p, size_t size, unsigned) {
    std::lock_guard<std::mutex> lock(guard);
    if (!p || !size || !pinned().emplace(p, HostRange{size, true}).second)
        return hipErrorInvalidValue;
    ++registrations;
    return hipSuccess;
}
hipError_t hipHostUnregister(void *p) {
    std::lock_guard<std::mutex> lock(guard);
    auto it = pinned().find(p);
    if (it == pinned().end() || !it->second.registered)
        return hipErrorInvalidValue;
    pinned().erase(it);
    --registrations;
    return hipSuccess;
}
hipError_t hipHostMalloc(void **ptr, size_t size, unsigned) {
    std::lock_guard<std::mutex> lock(guard);
    if (size > limit || posix_memalign(ptr, 4096, size))
        return hipErrorOutOfMemory;
    pinned().emplace(*ptr, HostRange{size, false});
    return hipSuccess;
}
hipError_t hipHostFree(void *p) {
    std::lock_guard<std::mutex> lock(guard);
    auto it = pinned().find(p);
    if (it == pinned().end() || it->second.registered)
        std::abort();
    pinned().erase(it);
    std::free(p);
    return hipSuccess;
}
hipError_t hipHostGetDevicePointer(void **out, void *p, unsigned) {
    std::lock_guard<std::mutex> lock(guard);
    if (!contains(p))
        return hipErrorInvalidValue;
    *out = p;
    return hipSuccess;
}
hipError_t hipPointerGetAttributes(hipPointerAttribute_t *attr, const void *ptr) {
    std::lock_guard<std::mutex> lock(guard);
    if (!contains(ptr))
        return hipErrorInvalidValue;
    *attr = {};
    attr->type = hipMemoryTypeHost;
    attr->devicePointer = attr->hostPointer = const_cast<void *>(ptr);
    return hipSuccess;
}

// All streams execute synchronously in the model tests.
hipError_t hipEventCreateWithFlags(hipEvent_t *out, unsigned) {
    *out = reinterpret_cast<hipEvent_t>(new bool(false));
    return hipSuccess;
}
hipError_t hipEventRecord(hipEvent_t e, hipStream_t stream) {
    if (stream && !model_mode)
        std::abort();
    *reinterpret_cast<bool *>(e) = true;
    return hipSuccess;
}
hipError_t hipEventRecordWithFlags(hipEvent_t e, hipStream_t stream, unsigned flags) {
    if (flags)
        std::abort();
    return hipEventRecord(e, stream);
}
hipError_t hipEventSynchronize(hipEvent_t e) {
    if (!*reinterpret_cast<bool *>(e))
        std::abort();
    return hipSuccess;
}
hipError_t hipEventDestroy(hipEvent_t e) {
    delete reinterpret_cast<bool *>(e);
    return hipSuccess;
}
}

static thread_local struct {
    dim3 grid, block;
    hipStream_t stream;
    size_t shared;
    bool pending;
    int remaining;
    void *library;
    int64_t *output;
    std::vector<int64_t> tokens;
} launch{};

extern "C" {
// The unit suite allows a fixed launch count. The model process also checks library origins.
void shim_expect(const void *symbol, int count) {
    Dl_info info{};
    if (count < 0 || launch.remaining || launch.pending || !dladdr(symbol, &info))
        std::abort();
    launch.library = info.dli_fbase;
    launch.remaining = count;
}
void shim_argmax(int64_t *output, const int64_t *tokens, unsigned rows) {
    std::lock_guard<std::mutex> lock(guard);
    if (launch.remaining != 1 || !rows || !tokens || !contains(output, rows * sizeof(int64_t)))
        std::abort();
    launch.output = output;
    launch.tokens.assign(tokens, tokens + rows);
}
int shim_remaining() { return launch.remaining; }
void shim_model(const void *symbol) {
    shim_expect(symbol, 0);
    model_mode = launch.library;
    limit = 96UL << 30;
}
void shim_model_capacity(size_t bytes) { limit = bytes; }
unsigned shim_model_launches() { return model_launches; }
hipError_t __hipPushCallConfiguration(dim3 g, dim3 b, size_t shared, hipStream_t stream) {
    if ((!model_mode && !launch.remaining) || launch.pending || (stream && !model_mode)) {
        std::fprintf(stderr, "unexpected HIP kernel submission\n");
        std::abort();
    }
    launch.stream = stream;
    launch.grid = g;
    launch.block = b;
    launch.shared = shared;
    launch.pending = true;
    return hipSuccess;
}
hipError_t __hipPopCallConfiguration(dim3 *g, dim3 *b, size_t *shared, hipStream_t *stream) {
    if (!launch.pending)
        std::abort();
    *g = launch.grid;
    *b = launch.block;
    *shared = launch.shared;
    *stream = launch.stream;
    launch.pending = false;
    return hipSuccess;
}
hipError_t hipLaunchKernel(const void *fn, dim3 grid, dim3 block, void **args, size_t,
                           hipStream_t stream) {
    Dl_info info{};
    if (!dladdr(fn, &info) || !args || (stream && !model_mode) || !grid.x || !grid.y || !grid.z ||
        !block.x || !block.y || !block.z) {
        std::fprintf(stderr, "unexpected HIP kernel or invalid launch\n");
        std::abort();
    }
    if (model_mode && !launch.remaining) {
        if (info.dli_fbase == model_mode)
            ++model_launches;
        else {
            std::fprintf(stderr, "unexpected kernel library %s\n", info.dli_fname);
            std::abort();
        }
        return hipSuccess;
    }
    if (!launch.remaining || info.dli_fbase != launch.library)
        std::abort();
    if (launch.output) {
        // The greedy sampler passes (logits, mapped token IDs, vocabulary size).
        if (grid.x != launch.tokens.size() || !args[1] ||
            *static_cast<int64_t **>(args[1]) != launch.output) {
            std::fprintf(stderr, "unexpected argmax destination or batch size\n");
            std::abort();
        }
        std::memcpy(launch.output, launch.tokens.data(), launch.tokens.size() * sizeof(int64_t));
        launch.output = nullptr;
        launch.tokens.clear();
    }
    --launch.remaining;
    return hipSuccess;
}

hipError_t hipFuncGetAttributes(hipFuncAttributes *attributes, const void *kernel) {
    if (!attributes || !kernel) return hipErrorInvalidValue;
    *attributes = {};
    return hipSuccess;
}
}
