"""Temporary read-only observer for the production direct41 entry."""
from contextlib import contextmanager
import ctypes as ct
import hashlib
import json
from pathlib import Path
import time
import traceback

import subchain_runtime as runtime

CANDIDATE = 'FULL-MEGAMOE'
PENDING = {}
ORDINAL = {}


def atomic_json(path, value):
    temp = path.with_suffix('.next')
    temp.write_text(json.dumps(value))
    temp.replace(path)


def export(controller, raw, batch, a, meta, folder):
    import numpy as np
    import torch

    st, b = controller.state, controller.buf
    t, rank, layer = a.tokens, a.rank, meta['layer']
    dest = folder / meta['case'] / ('call-%04d-L%02d' % (meta['ordinal'], layer))
    dest.mkdir(parents=True, exist_ok=True)
    rank_dest = dest / f'r{rank}'
    rank_dest.mkdir(exist_ok=True)
    hip = ct.CDLL('libamdhip64.so')
    copy = hip.hipMemcpy
    copy.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int]
    bounds = hip.hipMemGetAddressRange
    bounds.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_size_t), ct.c_void_p]

    def dump(path, ptr, size):
        temporary = path.with_suffix('.partial')
        origin, extent = ct.c_void_p(), ct.c_size_t()
        if size:
            assert ptr and bounds(ct.byref(origin), ct.byref(extent), ptr) == 0
            assert origin.value <= ptr and ptr + size <= origin.value + extent.value, path.name
        digest = hashlib.sha256()
        with temporary.open('wb') as stream:
            for offset in range(0, size, 32 << 20):
                data = np.empty(min(32 << 20, size - offset), dtype=np.uint8)
                assert copy(data.ctypes.data, ptr + offset, data.size, 2) == 0
                digest.update(data)
                stream.write(data)
        temporary.replace(path)
        return dict(bytes=size, sha256=digest.hexdigest())

    # This request is exclusively for operand capture. It is never included in timing.
    torch.cuda.ExternalStream(controller.stream, device=b.x.device).synchronize()
    weights = folder / 'weights' / f'layer{layer:02d}' / f'rank{rank}'
    weights.mkdir(parents=True, exist_ok=True)
    weight_sizes = dict(w1=48*4608*5120//2, r1=4608*5120//2, w2=48*5120*2304//2,
                        r2=5120*2304//2, s1=48*4608*4, rs1=4608*4, s2=48*5120*4,
                        rs2=5120*4, sw1=5120*4608, sw2=2304*5120, swscale1=4608*4,
                        swscale2=5120*4, group=392*4)
    if not (weights/'manifest.json').exists():
        atomic_json(weights/'manifest.json', {n: dump(weights/n, getattr(a,n), size)
                                             for n,size in weight_sizes.items()})
    ptrs = dict(local_x=(b.x.data_ptr(), t*5120), local_scale=(b.x_sf.data_ptr(), t*4),
                ids=(b.topk_idx.data_ptr(), t*6*8), route_weights=(b.topk_weights.data_ptr(), t*6*4),
                shared_pack=(a.shared_pack, ((t+15)//16)*16*5120), out=(a.out,t*5120*2))
    operands = {n: dump(rank_dest/n, ptr, size) for n,(ptr,size) in ptrs.items()}
    aliases, layout = {}, {}
    for n in 'counts offsets routes experts x act scale act_scale gate inverse sg sd sq ss recv_stats shared_pack'.split():
        tensor = st['buffers'][n]
        key = tensor.untyped_storage().data_ptr()
        assert tensor.is_contiguous() and (n == 'recv_stats' or tensor.data_ptr() == getattr(a,n)), n
        layout[n] = [aliases.setdefault(key,len(aliases)), tensor.data_ptr()-key,
                     tensor.numel()*tensor.element_size()]
    meta.update(source_kernel=st['sha'], layout=layout, operands=operands,
                weight_directory=str(weights.relative_to(folder)), padded=int(st['buffers']['offsets'][49].item()),
                counts=st['buffers']['counts'][:49].cpu().tolist(), raw_mode=int(raw.reserved),
                device_error=ct.c_int.from_buffer_copy(
                    st['errors'][a.epoch % st['errors'].numel():][:1].cpu().numpy().tobytes()).value)
    assert meta['device_error'] == 0
    atomic_json(dest/f'rank{rank}.json', meta)


def process_timings(spec, pending):
    folder = Path(spec['directory'])/'timings'
    folder.mkdir(parents=True, exist_ok=True)
    if not pending:
        return
    pending[-1][2].synchronize()
    result = [dict(row, event_ms=begin.elapsed_time(end)) for row,begin,end in pending]
    atomic_json(folder/f"{spec['trial']}-rank{result[0]['rank']}.json", result)


@contextmanager
def install(module, moe, x, batch, plan):
    import torch

    parent = runtime.plugin(CANDIDATE, {'plugins': {CANDIDATE: plan['observed_parent']}})
    with parent.install(module, moe, x, batch, plan):
        spec = plan['moe_replay_observer']
        trial = spec['trial']
        if spec['mode'] == 'flush':
            for key in list(PENDING):
                stored, entries = PENDING.pop(key)
                try:
                    process_timings(stored, entries)
                except Exception:
                    (Path(spec['directory'])/f'flush-error-{key}.txt').write_text(traceback.format_exc())
            yield
            return
        base = runtime.plugin(CANDIDATE, {'plugins': {CANDIDATE: parent.PARENT}})
        ctl = base.ACTIVE.STATE.get('_direct41')
        if ctl is None:
            yield
            return
        layer = int(moe.layer_id)
        counter = trial, layer
        ordinal = ORDINAL.get(counter, 0)
        ORDINAL[counter] = ordinal + 1
        if spec['mode'] == 'capture' and [ordinal,layer] not in spec['selected']:
            yield
            return
        owner = type(ctl)
        previous = owner.launch

        def observed(self, state, raw):
            try:
                a = state['arg']
                stamp = dict(case=spec['case'], trial=trial, layer=layer, ordinal=ordinal,
                             rank=int(a.rank), tokens=int(a.tokens), cap=int(a.capacity), max_rows=int(a.max_rows),
                             depths=[int(v) for v in batch.seq_lens_cpu],
                             prefixes=[int(v) for v in batch.extend_prefix_lens_cpu],
                             fields={n:getattr(a,n) for n in ('xo','so','io','wo','co')})
                stream = torch.cuda.ExternalStream(self.stream, device=x.device)
                if spec['mode'] == 'timing':
                    begin = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    begin.record(stream)
                    start = time.monotonic_ns()
            except Exception:
                try: (Path(spec['directory'])/f'prepare-error-{trial}-{a.rank}.txt').write_text(traceback.format_exc())
                except Exception: pass
                return previous(self,state,raw)
            result = previous(self,state,raw)
            try:
                stamp.update(used=int(state['used'].value), raw_mode=int(raw.reserved))
                if spec['mode'] == 'timing':
                    stamp['cpu_submit_us'] = (time.monotonic_ns()-start)/1000
                    end.record(stream)
                    PENDING.setdefault(trial, (spec, []))[1].append((stamp,begin,end))
                else:
                    export(self,raw,batch,a,stamp,Path(spec['directory'])/'cases')
            except Exception:
                try: (Path(spec['directory'])/f'capture-error-{trial}-{a.rank}.txt').write_text(traceback.format_exc())
                except Exception: pass
            return result
        owner.launch = observed
        try:
            yield
        finally:
            owner.launch = previous
