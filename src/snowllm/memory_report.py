# SPDX-License-Identifier: Apache-2.0
import contextvars
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps


_current = contextvars.ContextVar('memory_report', default=None)


def current():
    return _current.get()


@contextmanager
def suspended():
    token = _current.set(None)
    try:
        yield
    finally:
        _current.reset(token)


def size(n):
    if n is None:
        return 'n/a'
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if abs(n) < 1024 or unit == 'TiB':
            return f'{n:.3f} {unit}'
        n /= 1024


def warn_windows_gpu_budget(device, total, limit):
    from ._platform import windows_segment_room
    room = windows_segment_room(device)
    if room is None:
        return
    dedicated_free, _ = room
    if dedicated_free is None or limit <= dedicated_free:
        return
    used = total - dedicated_free
    print(f'[planner] WARNING: WDDM dedicated GPU memory in use ({size(used)}) '
          f'+ SnowLLM limit ({size(limit)}) = {size(used + limit)}, '
          f'above the dedicated capacity of {size(total)}. '
          'Paging may slow prefill. Lower --max-gpu-mem or close other GPU applications. '
          'See https://snowllm.dev/docs/guides/performance#windows-gpu-memory', flush=True)


def reconcile_device_ple(values, runner):
    if 'device_ple_bytes' in values:
        ple = getattr(runner, 'device_ple', None)
        resident = ple.resident_bytes if ple is not None else 0
        values['total'] += resident - values['device_ple_bytes']
        values['device_ple_bytes'] = resident


@dataclass
class MemoryReport:
    values: dict = field(default_factory=dict)
    suggestion: int | None = None
    max_host_offload: int | None = None
    weight_lower_bound: tuple[int, int, int] | None = None

    def available(self, gpu, host, *, pagefile=None):
        print(f'[planner] available GPU={size(gpu)}, host={size(host)}', flush=True)
        if pagefile is not None:
            current, installed = pagefile
            if current < installed:
                from ._platform import WINDOWS_PAGEFILE_GUIDE
                actual, target = size(current), size(installed)
                if actual == target:
                    actual, target = (f'{n >> 10} KiB' for n in pagefile)
                print(f'[planner] WARNING: Windows page file is {actual}. '
                      f'SnowLLM recommends {target} to match installed RAM. '
                      f'See {WINDOWS_PAGEFILE_GUIDE}', flush=True)

    def startup_layout(self, layout, external):
        v = self.values
        extra = layout.snapshots - v['snapshot_count']
        v['snapshots'] += extra * v['snapshot_each']
        v['cache'] += extra * v['cache_snapshot_each']
        # The logical room credits an existing arena. Incremental peaks omit that credit.
        reused = layout.workspace - layout.growth
        v.pop('measured_room', None)
        v.update(total=layout.total + external, snapshot_count=layout.snapshots, startup_padding=layout.padding,
                 load_peak=layout.load_peak, startup_bytes=layout.size, runtime_peak=layout.runtime_peak,
                 runtime_room=v['room'] - reused - external,
                 vision_external_bytes=external - v.get('device_ple_bytes', 0),
                 workspace_alloc_bytes=layout.growth,
                 draft_extra_bytes=layout.draft_extra)

    def ready(self, *, weights, host_weights, workspace, snapshot_count, device_used, runner=None):
        v = self.values
        if not v:
            return
        # Some runners already include output buffers in act_bytes. Use the arena alone as the base.
        if 'static_outputs' in v and hasattr(runner, 'arena_bytes'):
            workspace = runner.arena_bytes + v['static_outputs']
        workspace += v.get('fixed_workspace', 0)
        padding = getattr(runner.model, '_startup_padding', 0) if runner is not None else 0
        reconcile_device_ple(v, runner)
        graph = getattr(runner, 'graph_tensor_bytes', 0)
        v['graph_driver_bytes'] = getattr(getattr(runner, 'budget', None), 'driver_bytes', 0)
        each = v['snapshot_each']
        snapshots = each * snapshot_count
        cache = v.get('cache_snapshot_each', 0) * (snapshot_count-v['snapshot_count'])
        v['cache'] += cache
        v['total'] += (weights - v['weights'] + workspace - v['workspace'] + snapshots - v['snapshots'] + cache
                       + padding - v.get('startup_padding', 0) + graph - v.get('graph_tensor_bytes', 0))
        v.update(weights=weights, host_weights=host_weights, workspace=workspace,
                 startup_padding=padding, graph_tensor_bytes=graph,
                 snapshots=snapshots, snapshot_count=snapshot_count, device_used=device_used)

    def shortfall(self, nbytes):
        if 'total' in self.values:
            self.values['room'] = self.values['total'] - nbytes
            self.values['measured_room'] = True

    def lines(self, status):
        v = self.values
        if not v:
            if self.weight_lower_bound is not None:
                weights, gpu, host = self.weight_lower_bound
                yield (f'weights need at least {size(weights)}; available: '
                       f'GPU {size(gpu)} + host up to {size(host)}')
                yield (f'{status}: at least {size(max(0, weights-gpu-host))} more memory needed '
                       '(KV cache and workspace not included)')
                return
            yield f'{status} memory=n/a'
            return
        target = v.get('allocation', 'GPU')
        gpu = 0 if target == 'host' else v['weights']
        host = v['host_weights'] + (v['weights'] if target == 'host' else 0)
        weights = f'weights {size(gpu+host)}'
        if self.max_host_offload is not None and target != 'host':
            weights += f', max host offload={size(self.max_host_offload)}'
        yield weights
        yield f'weights GPU={size(gpu)}, host={size(host)}'
        context = f'ctx={v["context"]}'
        if v.get('per_request', v['context']) != v['context']:
            context += f', max/request={v["per_request"]}'
        yield f'{context}, KV={size(v["cache"])}, {size(v["cache_100k"])} per 100K tok'
        if v['snapshot_each']:
            cached = v['snapshot_count'] / v['requests']
            average = '~' if v['snapshot_count'] % v['requests'] else ''
            copies = f'{average}{cached:g} cached'
            if v['linear']:
                copies = f'{v["slots"]} live + {copies}'
            states = v['linear'] + v['snapshots']
            line = (f'reqs={v["requests"]}, state snapshots={size(states)}, '
                    f'{size(v["snapshot_each"])} per snapshot, {copies} per req')
            yield line
        workspace = f'workspace={size(v["workspace"])}, extra/request~{size(v["other"] / v["requests"])}'
        if v.get('device_ple_bytes'):
            workspace += f', device PLE table={size(v["device_ple_bytes"])}'
        if v.get('graph_tensor_bytes'):
            workspace += f', graph tensors={size(v["graph_tensor_bytes"])}'
        if v.get('startup_padding'):
            workspace += f', allocation padding={size(v["startup_padding"])}'
        yield workspace
        driver = []
        if v.get('startup_bytes'):
            driver.append(f'model GPU buffer={size(v["startup_bytes"])}')
        if v.get('startup_driver_bytes'):
            driver.append(f'measured driver cost for pinned buffers and I/O={size(v["startup_driver_bytes"])}')
        if v.get('graph_driver_bytes'):
            driver.append(f'driver growth during graph capture={size(v["graph_driver_bytes"])}')
        if driver:
            yield ', '.join(driver)
        if 'runtime_peak' in v:
            yield (f'planned additional GPU storage during weight loading={size(v["load_peak"])}, '
                   f'runtime setup={size(v["runtime_peak"])} '
                   f'(includes new workspace={size(v["workspace_alloc_bytes"])}, '
                   f'extra draft scratch={size(v["draft_extra_bytes"])})')
        if v.get('vision_bytes'):
            yield f'image encoding budget={size(v["vision_bytes"])} (workspace and image embeddings)'
        label = 'plan' if v.get('vision_bytes') else 'tensors'
        total = f'{status} {target} {label}={size(v["total"])}'
        if 'device_used' in v:
            total += f' (device={size(v["device_used"])})'
        if 'host_allocated' in v:
            total += f', host-pool={size(v["host_allocated"])}'
        if status == 'failed':
            missing = max(0, v['total'] - v['room'])
            if 'runtime_peak' in v and not v.get('measured_room'):
                missing = max(missing, v['runtime_peak'] - v['runtime_room'])
            loading = max(0, v['load_peak'] - v.get('load_room', v['room']))
            if missing or loading or self.suggestion:
                total += f', short={size(max(missing, loading))}'
                if self.suggestion:
                    total += f', --max-model-len {self.suggestion} (est)'
        yield total

    def emit(self, status):
        for line in self.lines(status):
            print(f'[planner] {line}', flush=True)


def startup_report(build):
    @wraps(build)
    def wrapped(*args, **kwargs):
        report = MemoryReport()
        token = _current.set(report)
        try:
            result = build(*args, **kwargs)
        except Exception:
            report.emit('failed')
            raise
        else:
            report.emit('ready')
            return result
        finally:
            _current.reset(token)
    return wrapped
