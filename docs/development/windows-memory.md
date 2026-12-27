# Windows HIP memory admission

SnowLLM plans tensor shapes, storage lifetimes, mapped weights, staging buffers and KV capacity before loading. Windows can change the remaining memory budget during the load. The runtime checks the cost of a new backing allocation at the last point SnowLLM controls.

## Allocations and reuse

Snow Tensor requests storage through `tensor/cuda.py`. The Windows guard routes device allocations through `snowllm_device_alloc` and `snowllm_device_free` in the kernel DLL. Mapped host allocations use separate host functions. With an older DLL the worker warns and retains Python checks.

Static activation plans assign workspace offsets. Views share their underlying allocation, so the planner counts it once. The KV and weight budgets use the allocated bytes with no credit for idle blocks in a caching allocator.

The CLI and the model registry use the same scheduler. With the default GPU allocator, each model owns a persistent block for its device weights, draft weights, KV cache, state and fixed runtime buffers. The scheduler serializes execution on each GPU, so models on the same worker share one activation workspace. The `model GPU buffer` line reports the private block, including alignment padding. With `--host-alloc`, tensors use mapped host memory.

Before reading target weights, the unified loader reserves the private model block, the shared activation workspace and any separate packing buffer. The target can borrow unwritten weight, draft and KV regions. Target and draft packing run in sequence and can reuse the same buffer. The full workspace must fit while reader buffers are still live. See [Snow Tensor and static workspaces](./snow.md).

Within a startup, changing CPU offload layers reuses the weight trace and activation layout when allocation structure and execution shapes stay the same. The planner recomputes alignment, mapped host bytes and both peaks. Switching to a disk expert backend can require a different trace.

## How UMA shares the budget

SnowLLM first checks that required host mappings fit in available RAM, the configured host limit, the shared segment and the current DXGI budget. It then gives the device as much of the remaining budget as `--max-gpu-mem` allows. Only the remainder can hold optional offloaded weights.

With the default allocator, `host=0.000 B` on the initial `[planner] available` line means there is no room for optional offload at the current device allowance. A required reader can still open if its buffers fit and the device allowance shrinks accordingly.

Loading and inference have separate peaks. The planner counts open checkpoint readers once, then replaces them with runtime buffers for the inference estimate. Mapped weights persist across both phases. Pageable CPU buffers use only the RAM budget.

Mapped weights also appear as `cuda` tensors. `ops.host_mapped(t)` recognizes SnowLLM's registered weights and `--host-alloc` pool allocations. Scheduler messages use a separate mapping table. For their GPU views, `snowllm.engine.host_io.host_view(t)` returns the corresponding CPU view.

## What the checks cover

- The worker identifies the HIP device by its adapter LUID. It passes the matching DXGI adapter and query functions to the DLL, retaining those handles for the worker lifetime.
- A device allocation must fit the current DXGI local budget, available system commit, and the configured segment ceiling. The DLL tracks live guarded allocations and the workspace reserved before capture. The planner accounts for other driver and graph overhead using process measurements.
- On UMA, D3DKMT resident counters constrain device growth by the combined remaining dedicated and shared space. Host mappings need shared space specifically. This adapter-wide measurement already includes current mappings. If the query is unavailable, the DXGI and process checks still apply.
- Python checks page-rounded, aligned weight storage before `hipHostRegister`. Native reader buffers and `--host-alloc` segments also pass through a check before `hipHostMalloc`. Pinned host buffers are rounded up to system pages. Pageable buffers count against the host budget alone.
- Windows snapshots can race other clients. A successful HIP call does not guarantee subsequent residency. These checks cannot prevent every asynchronous launch failure.

## GPU access after allocation

On Windows, `device_alloc.ensure_resident` checks the model block, shared arena and separate scratch together before the target loader starts. When growing a shared arena, the worker checks the new buffer before attaching it to existing models. The GPU touches one byte per page without changing its value and synchronizes the current stream once per batch. Windows can change residency after this check.

If the check fails or HIP reports 719 during later loading or inference, the worker prints four lines. The first gives the stage and original HIP error. The second shows Windows commit usage and limit, and available and total RAM. It shows `unavailable` if the query fails. For a failed check, this line also gives the buffer count and total bytes in the batch. The last two lines link to the [page file guide](../guides/windows-pagefile.md) and the [GitHub bug report form](https://github.com/SnowLLM/SnowLLM/issues/new?template=01-bug.yml). The daemon preserves all four lines when reporting the worker's exit.

HIP 719 alone cannot identify the cause. Save the first error even if releasing the buffers also fails, check the page file and restart the affected worker.

## Graph lifetime and recovery

When a model needs a larger shared workspace, the worker keeps the old buffer alive until the new allocation succeeds. Both must fit at the same time. The worker invalidates graphs that reference the old address, rebinds the arenas and recaptures graphs after the batch of models has loaded. Unloading the largest model leaves the workspace at its high-water mark until the last user releases it.

When graphs are enabled, the worker creates the capture stream early and reuses it. A small pinned allocation on Windows can open a much larger HIP pool. The worker measures the resident memory released by a sample buffer and the transfer stream. Only disk offload incurs the transfer stream cost. The planner tracks changes in the DXGI budget separately from graph residency.

A small HIP warmup graph can measure zero on Windows. In Flash-Next tests on a Radeon 8060S, the largest increase in resident memory for one capture was 27 MiB rounded down. For each planned target shape the default GPU path uses the larger of the warmup measurement and 28 MiB. Eight shapes with a zero-byte warmup give an estimate of 224 MiB. SnowLLM checks actual usage at each capture. Automatic disk placement also probes the dependencies between compute and transfer streams to size the expert cache.

The planner subtracts the applicable driver estimate and graph reserve from runtime room. The registry reports `runtime_overhead_bytes` as a baseline measured before the first model load. It does not subtract this field again. `--max-gpu-mem` sets the ceiling.

Startup captures planned target graphs before optional draft graphs. If the budget runs out during target capture, startup fails. Shapes outside the capture plan and uncaptured draft steps run eagerly. Use `--enforce-eager` to disable graphs.

HIP graphs retain allocations created during capture. The runtime frees the storage when the graph and the last tensor view have released it. Mapped host allocations and device allocations have separate counters.

When the DLL rejects a request, the worker reads the thread-local failure record. On the unified startup path, automatic placement can increase offload within the configured limits for an identified GPU shortfall before target weight loading begins. After that point a capacity error propagates to the caller without an automatic reload. Explicit layouts remain fixed. Shared-memory, commit and unidentified HIP failures do not trigger further host offload. HIP 719 stops the affected executor.

If a large `hipMalloc` returns HIP error 2 with enough system commit and DXGI budget, check the process and job memory limits on the Windows Job Object. Some drivers charge the allocation against job commit. The native guard reports the configured limits when it can query them. When using `SNOWLLM_SANDBOX_MEMORY_MIB`, account for peak job commit during startup.

## Validation

Use the HIP shim tests for budget arithmetic, mapping lifetime, fixed layouts and retry progress. Run `NativeGuardTests` in `tests/test_windows_device_alloc.py` in a fresh Windows HIP process with `SNOWLLM_NATIVE_MEMORY_TEST=1`. The tests verify weight and KV contents after migration and exercise rejection, reuse, eviction, worker handoff, graph replay and teardown under a small process budget.

Run `NativeWindowsAccountingTests` in `tests/test_windows_memory_accounting.py` in another fresh process. These tests check scratch release after the two-stream probe, subsequent capture stream use and the accounting of mapped host weights.
