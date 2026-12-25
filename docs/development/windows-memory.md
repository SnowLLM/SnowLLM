# Windows HIP memory admission

SnowLLM plans tensor shapes, storage lifetimes, mapped weights, staging buffers and KV capacity before loading. Windows can change the remaining memory budget during the load. The runtime checks the cost of a new backing allocation at the last point SnowLLM controls.

## Which layer knows the allocation size?

A 63 MiB tensor can cause PyTorch to request a 64 MiB segment. The same tensor can cost zero additional bytes when a matching block is free. The Windows worker uses PyTorch's native caching allocator with a `MemPool` backed by `snowllm_device_alloc` and `snowllm_device_free`. PyTorch calls the DLL on segment growth and release.

Only fully idle segments in regular worker pools count as generally reclaimable. When weights move to the host, the worker keeps the current pool so other tensors can reuse blocks in segments that still hold live weights. The KV planner matches each slab to a contiguous inactive block in the same pool, device, stream and size class. With PyTorch's default rounding and splitting rules, one block can supply several slabs. The planner credits only the matching slab bytes in partially occupied segments. Fully idle segments count once, and graph pools stay separate.

PyTorch may place a later slab in the unused tail of a newly allocated segment. The planner models that choice without counting the tail as pre-existing capacity. When equal-sized blocks could come from either an idle or a partially occupied segment, it counts only the reuse guaranteed in either order.

The DLL owns the callbacks and counters. It never calls Python or PyTorch from an allocator callback. The ABI is additive. With an older DLL, SnowLLM logs a startup warning and retains Python-side checks. The new native checks require a matching Windows DLL. The guard does not change GPU computation, the Python wheel format or the Linux allocator.

## How UMA shares the budget

SnowLLM first checks that required host mappings fit in available RAM, the configured host limit, the shared segment and the current DXGI budget. It then gives the device as much of the remaining budget as `--max-gpu-mem` allows. Only the remainder can hold optional offloaded weights. Reusable PyTorch device blocks can satisfy device requests without growing the pool, but cannot back host mappings.

With the default allocator, `host=0.000 B` on the initial `[planner] available` line means there is no room for optional offload at the current device allowance. A required reader can still open if its buffers fit and the device allowance shrinks accordingly.

Loading and inference have separate peaks. The planner counts open checkpoint readers once, then replaces them with runtime buffers for the inference estimate. Mapped weights persist across both phases. Pageable CPU buffers use only the RAM budget.

Mapped weights also appear as `cuda` tensors. `ops.host_mapped(t)` recognizes SnowLLM's registered weights and `--host-alloc` pool allocations. Scheduler messages use a separate mapping table. For their GPU views, `snowllm.engine.host_io.host_view(t)` returns the corresponding CPU view.

## What the checks cover

- The worker identifies the HIP device by its adapter LUID. It passes the matching DXGI adapter and query functions to the DLL, retaining those handles for the worker lifetime.
- A device allocation must fit the current DXGI local budget, available system commit, and the configured segment ceiling. The DLL tracks live backing bytes across regular and graph pools, including the device workspace allocated before graph capture. The planner accounts for other driver and graph overhead using process measurements.
- On UMA, D3DKMT resident counters constrain device growth by the combined remaining dedicated and shared space. Host mappings need shared space specifically. This adapter-wide measurement already includes current mappings. If the query is unavailable, the DXGI and process checks still apply.
- Python checks page-rounded, aligned weight storage before `hipHostRegister`. Native reader buffers and `--host-alloc` segments also pass through a check before `hipHostMalloc`. PyTorch pinned CPU buffers use a conservative cache-miss estimate since the pinned allocator does not expose available blocks by size. Pageable buffers count against the host budget alone.
- Windows snapshots can race other clients. A successful HIP call does not guarantee subsequent residency. These checks cannot prevent every asynchronous launch failure.

## Pool lifetime and recovery

A worker task borrows one pool. Serial tasks can reuse the same pool across threads. Concurrent tasks need distinct pools. Graph capture suspends ordinary routing and uses an independent pool whose owner lives with the graphs. On Windows PyTorch 2.12, destroying a pool during another recording can abort the process. Graph owners queue their pools for release at a safe boundary.

After many pool changes, querying a single pool can crash PyTorch 2.12. For device and mapped host pools, SnowLLM takes a snapshot without traces and filters the segments by pool ID in Python.

The DLL returns a null pointer with a thread-local failure record. The worker consumes that record when PyTorch raises OOM. When fully idle segments can cover a rejected device-budget request, an explicit tensor factory may retry once after synchronization and pool release. Live tensors keep their backing allocations. Cache release, placement changes, and retries happen outside the native callback and graph capture.

If an in-place adjustment leaves blocks too small for the KV slabs, automatic placement can reload with the adjusted host target. Loading those weights directly into host memory avoids leaving gaps in live device segments. Before reloading, the worker drops partial weights, releases expired mappings and trims idle segments. Each retry must advance the initial host or disk target within the configured ceilings. Explicit layouts remain fixed. Shared-memory, commit, and unidentified HIP failures do not justify further host offload. HIP 719 stops the affected executor.

## Validation

Use the HIP shim tests for budget arithmetic, mapping lifetime, fixed layouts and retry progress. Run `NativeGuardTests` in `tests/test_windows_device_alloc.py` in a fresh Windows HIP process with `SNOWLLM_NATIVE_MEMORY_TEST=1`. The tests verify weight and KV contents after migration and exercise rejection, reuse, eviction, worker handoff, graph replay and teardown under a small process budget.
