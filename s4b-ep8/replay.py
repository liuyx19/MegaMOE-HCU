"""Replay a prepared, fully fused layer on eight private buffers and real peer links."""
import ctypes as ct
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
import torch
import torch.distributed as dist


import subprocess
CONFIG_BYTES=Path(os.environ['FRESH_REPLAY_CONFIG']).read_bytes()
CFG=json.loads(CONFIG_BYTES);OUT=Path(CFG['output'])
OWNER=dict(nonce=CFG['nonce'],config_sha256=hashlib.sha256(CONFIG_BYTES).hexdigest())
if os.environ.get('FRESH_REPLAY_WORKER') is None:
    # Exclusive parent creation rejects every stale ACK/release file.
    OUT.mkdir(parents=False,exist_ok=False)
    (OUT/'owner.json').write_text(json.dumps(dict(OWNER,parent_pid=os.getpid())))
else:
    owner=json.loads((OUT/'owner.json').read_bytes())
    assert all(owner[k]==v for k,v in OWNER.items())

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for v in iter(lambda:f.read(8<<20),b''):h.update(v)
    return h.hexdigest()


class Args(ct.Structure):
    _fields_=[(k,ct.c_void_p) for k in 'peers signals counts offsets routes experts error x act w1 w2 r1 r2 scale act_scale s1 s2 rs1 rs2 gate out group'.split()]
    _fields_ += [(k,ct.c_uint64) for k in 'xo so io wo co'.split()]
    _fields_ += [(k,ct.c_int) for k in 'rank tokens capacity max_rows epoch'.split()]
    _fields_ += [(k,ct.c_void_p) for k in 'ticks inverse sw1 sw2 swscale1 swscale2 sg sd sq ss recv_stats shared_pack audit_shared_raw'.split()]


class Raw(ct.Structure):
    _fields_=[(k,ct.c_void_p) for k in ('x','ids','weights','table')]+[(k,ct.c_int) for k in ('id_bytes','table_bytes','enabled','reserved')]


def worker_body(rank,resources):
    import megamoe
    torch.set_num_threads(1);torch.cuda.set_device(rank)
    dist.init_process_group('gloo',init_method='tcp://127.0.0.1:'+str(CFG['port']),rank=rank,world_size=8,timeout=timedelta(seconds=160))
    inp=Path(CFG['case_directory']);meta=json.loads((inp/f'rank{rank}.json').read_bytes())
    assert meta['source_kernel']==CFG['capture_kernel'] and meta['rank']==rank
    a=Args();assert ct.sizeof(a)==344 and ct.sizeof(Raw)==48
    a.rank=rank;a.tokens=meta['tokens'];a.capacity=meta['cap'];a.max_rows=meta['max_rows']
    dev=torch.device('cuda',rank);storage={};owned={};resources['storage']=(storage,owned)
    used=ct.c_int();stream=torch.cuda.current_stream().cuda_stream
    def allocate(key,n):
        t=torch.empty(n,dtype=torch.uint8,device=dev);owned[key]=t;return t
    def contents(folder,name,index):
        f=folder/name;d=index[name];assert f.stat().st_size==d['bytes']
        data=np.memmap(f,dtype=np.uint8,mode='c');assert hashlib.sha256(data).hexdigest()==d['sha256']
        return torch.from_numpy(data)
    from replay_layout import view_plan
    full_views, compact_views, full_bytes, compact_bytes = view_plan(meta)
    wp=Path(CFG['case_root'])/meta['weight_directory'];index=json.loads((wp/'manifest.json').read_bytes())
    sym_bytes,_=megamoe._C.get_symm_buffer_size_for_mega_moe(8,392,a.capacity,6,5120,2304,True,'swiglu',True)
    sym_bytes += 2*a.capacity*5120*2
    free,_=torch.cuda.mem_get_info(dev)
    # Include output checks, task state, optional stamps and process/library headroom.
    fixed=sum(x['bytes'] for x in index.values())+sym_bytes+meta['operands']['out']['bytes']+(768<<20)
    full_ok=torch.tensor([int(free>=fixed+full_bytes)],dtype=torch.int32)
    dist.all_reduce(full_ok,op=dist.ReduceOp.MIN)
    use_full=bool(int(full_ok))
    layout=full_views if use_full else compact_views
    private_bytes=full_bytes if use_full else compact_bytes
    memory=dict(free_bytes=free,fixed_budget_bytes=fixed,full_view_bytes=full_bytes,private_view_bytes=private_bytes,
                layout='production-view-extents' if use_full else 'live-view-extents-preserved-aliases')
    (OUT/f'memory-rank{rank}.json').write_text(json.dumps(memory))
    admitted=torch.tensor([int(free>=fixed+private_bytes)],dtype=torch.int32)
    dist.all_reduce(admitted,op=dist.ReduceOp.MIN)
    if not int(admitted):raise RuntimeError(('insufficient private replay memory on at least one device',memory))
    if not use_full:
        assert (2*((a.max_rows+5119)//5120)+32<1022)==(2*((meta['padded']+5119)//5120)+32<1022)
        a.max_rows=max(meta['padded'],64)
    for k,(idx,begin,size) in layout.items():
        if idx not in storage:
            extent=max(b+n for i,b,n in layout.values() if i==idx)
            storage[idx]=torch.empty(extent,dtype=torch.uint8,device=dev)
        setattr(a,k,storage[idx].data_ptr()+begin)
    for k in index:
        cpu=contents(wp,k,index);t=allocate(k,cpu.numel());t.copy_(cpu);setattr(a,k,t.data_ptr())
    source=inp/f'r{rank}';gold=contents(source,'out',meta['operands']).clone()
    out=allocate('out',gold.numel());a.out=out.data_ptr()
    a.error=allocate('error',4).data_ptr();owned['error'].zero_()
    buffers={k:storage[i][b:b+n] for k,(i,b,n) in layout.items()}
    q=contents(source,'shared_pack',meta['operands']);buffers['shared_pack'][:q.numel()].copy_(q)
    buffers['recv_stats'].zero_()
    assert len(meta['counts'])==49
    lib=ct.CDLL(CFG['library']);assert sha(CFG['library'])==CFG['kernel']
    P=ct.c_void_p;I=ct.c_int;U=ct.c_uint64
    def func(name,signature):
        f=getattr(lib,name);f.argtypes=signature;f.restype=I;return f
    init=func('initialize_task_state',[P]);lut=func('initialize_exact_bf16_silu',[P,P])
    bind=func('bind_direct41_epoch',[P,P,P,I,I,I,P,P,P]);detach=func('unbind_direct41_control',[P,P])
    run=func('launch_moe_direct41_epoch',[ct.POINTER(Args),ct.POINTER(Raw),I,I,P,ct.POINTER(I),U,U])
    host=ct.create_string_buffer(131072);assert lut(stream,host)==0
    assert hashlib.sha256(host.raw).hexdigest()=='891019f11e175dd9c1cc2c2f3c19db9cf197ea03afe6f4417259d06b109e9b8d'
    state=torch.zeros(lib.task_state_words(),dtype=torch.int32,device=dev);owned['task_state']=state
    assert init(state.data_ptr())==0
    off=lib.task_state_control_offset_words();permit=state.data_ptr()+4*off;host_epoch=ct.create_string_buffer(72)
    resources['buffer_started']=True
    b=megamoe.get_symm_buffer_for_mega_moe(dist.group.WORLD,392,a.capacity,6,5120,2304,quant_mode='w4a8')
    resources.update(buf=b,buffer_complete=True)
    local=b.buffer.data_ptr();nbytes=b.buffer.numel()*b.buffer.element_size()
    for name,tensor in zip(('xo','so','io','wo','co'),(b.x,b.x_sf,b.topk_idx,b.topk_weights,b.combine)):
        offset=tensor.data_ptr()-local;assert offset==meta['fields'][name];setattr(a,name,offset)
    for name,tensor in [('local_x',b.x),('local_scale',b.x_sf),('ids',b.topk_idx),('route_weights',b.topk_weights)]:
        h=contents(source,name,meta['operands']);tensor.contiguous().view(torch.uint8).view(-1)[:h.numel()].copy_(h)
        assert tensor.is_contiguous()
    # This harness owns all eight symmetric signal and data allocations. Every
    # rank is drained before imports close, using the existing replay controller.
    signals=list(b.handle.signal_ptrs);assert len(signals)==8
    sp=signals[rank];hip=ct.CDLL('libamdhip64.so');hip.hipMemset.argtypes=[P,I,ct.c_size_t]
    assert hip.hipMemset(sp,0,128)==0
    for k,v in [('peers',b.handle.buffer_ptrs),('signals',signals)]:
        t=torch.tensor(v,dtype=torch.int64,device=dev);owned[k]=t;setattr(a,k,t.data_ptr())
    raw=Raw(local+a.xo,local+a.io,local+a.wo,permit,8,4,1,meta['raw_mode'])
    outrows=[]
    previous=0
    try:
        for epoch in range(1,CFG['repeats']+1):
            a.epoch=epoch;out.fill_(0xa5);owned['error'].zero_();buffers['recv_stats'].zero_()
            assert bind(state.data_ptr(),a.error if previous else None,a.offsets if previous else None,a.max_rows,previous,epoch,permit,stream,host_epoch)==0
            # All preceding private work has completed. Issue the same permit word
            # the checked upstream producer publishes for this prepared descriptor.
            state[off+1:off+2].fill_(epoch);torch.cuda.synchronize();dist.barrier()
            ea=torch.cuda.Event(enable_timing=True);eb=torch.cuda.Event(enable_timing=True)
            ea.record();ret=run(ct.byref(a),ct.byref(raw),3,320,stream,ct.byref(used),local,nbytes);assert ret==0,ret
            eb.record();eb.synchronize();ms=ea.elapsed_time(eb)
            actual=out.cpu();bad=int(torch.count_nonzero(actual!=gold));device_error=int(owned['error'].view(torch.int32)[0]);counter=buffers['counts'].view(torch.int32)[:49].cpu().tolist()
            agree=bad==0 and device_error==0 and counter==meta['counts'] and (CFG['kernel']!=CFG['capture_kernel'] or used.value==meta['used'])
            outrows.append(dict(epoch=epoch,ms=ms,different_bytes=bad,device_error=device_error,counts_equal=counter==meta['counts'],used=used.value))
            (OUT/f'rank{rank}.json').write_text(json.dumps(dict(rank=rank,layer=meta['layer'],rows=a.tokens,padded=meta['padded'],kernel=CFG['kernel'],memory=memory,checks=outrows)))
            veto=torch.tensor([int(not agree)],dtype=torch.int32);dist.all_reduce(veto);assert int(veto)==0,(rank,outrows[-1])
            previous=epoch
    finally:
        torch.cuda.synchronize();dist.barrier()
        assert detach(permit,stream)==0
        assert func('release_task_state',[])()==0
    resources['completed']=True

def worker(rank):
    resources={};error=None;drained=False
    try:worker_body(rank,resources)
    except BaseException:
        error=traceback.format_exc()
        (OUT/f'error{rank}.json').write_text(json.dumps(dict(rank=rank,error=error)))
    finally:
        # A rank never frees exported memory just because its own validation
        # failed. Every peer must first confirm all of its GPU work stopped.
        try:
            torch.cuda.synchronize();drained=True
            (OUT/f'quiesced{rank}.json').write_text(json.dumps(dict(rank=rank,pid=os.getpid(),drained=True)))
        except BaseException:
            (OUT/f'drain-error{rank}.json').write_text(json.dumps(dict(rank=rank,error=traceback.format_exc())))
        while not (drained and (OUT/'release-close.json').is_file()):time.sleep(.25)
        state=resources.get('state')
        # A constructor failure can hide partially exported allocations. Keep
        # this process alive rather than asserting unknown imports are closed.
        unknown=(resources.get('buffer_started') and not resources.get('buffer_complete')) or (resources.get('initialize_started') and not resources.get('initialize_complete'))
        if unknown:
            (OUT/f'unknown-resource{rank}.json').write_text(json.dumps(dict(rank=rank,pid=os.getpid(),reason='Partial constructor; no imports-closed proof')))
            while True:time.sleep(1)
        try:
            import megamoe
            if state:megamoe._C.close_hip_ipc_handles([v for r,v in enumerate(state['sig']) if r!=rank])
            buf=resources.get('buf');handle=buf.handle if buf is not None else None
            if handle is not None:
                mode=getattr(handle,'peer_memory_mode','ipc');assert mode in ('ipc','fabric')
                closer=megamoe._C.close_hip_fabric_handles if mode=='fabric' else megamoe._C.close_hip_ipc_handles
                closer([p if r!=rank else 0 for r,p in enumerate(handle.buffer_ptrs)])
                closer([p if r!=rank else 0 for r,p in enumerate(handle.signal_ptrs)])
                buf.handle=None # fail-stop: no native destructor retries closes
            (OUT/f'imports-closed{rank}.json').write_text(json.dumps(dict(rank=rank,pid=os.getpid(),all_known_imports_closed=True)))
        except BaseException:
            (OUT/f'close-error{rank}.json').write_text(json.dumps(dict(rank=rank,pid=os.getpid(),error=traceback.format_exc())))
            while True:time.sleep(1)
        while not (OUT/'release-free.json').is_file():time.sleep(.25)
        if state:
            assert state['lib'].release_task_state()==0
            megamoe._C.free_hip_ipc_signal_buffer(state['sp'])
        if handle is not None:
            megamoe._C.free_hip_ipc_signal_buffer(handle.signal_buffer_ptr);megamoe._C.free_hip_ipc_buffer(handle.buffer_ptr)
        (OUT/f'exports-freed{rank}.json').write_text(json.dumps(dict(rank=rank,pid=os.getpid(),safe=True)))
        while not (OUT/'release-exit.json').is_file():time.sleep(.25)
        if dist.is_initialized():dist.destroy_process_group()
    if error:raise RuntimeError(error)

def main():
    rank=os.environ.get('FRESH_REPLAY_WORKER')
    if rank is not None:worker(int(rank));return
    children=[];safe_release=False;stage='quiesced'
    try:
        for r in range(8):
            args=['/usr/bin/python3',str(Path(__file__).resolve())]
            log=(OUT/f'worker{r}.log').open('w')
            children.append((subprocess.Popen(args,env=dict(os.environ,FRESH_REPLAY_WORKER=str(r)),stdout=log,stderr=subprocess.STDOUT),log))
        deadline=time.monotonic()+CFG['deadline_sec']
        while time.monotonic()<deadline:
            states=[p.poll() for p,f in children]
            if stage=='quiesced' and all((OUT/f'quiesced{r}.json').is_file() for r in range(8)):
                (OUT/'release-close.json').write_text(json.dumps(dict(all8_gpu_work_quiesced=True)));stage='imports-closed'
            if stage=='imports-closed' and all((OUT/f'imports-closed{r}.json').is_file() for r in range(8)):
                (OUT/'release-free.json').write_text(json.dumps(dict(all8_imports_closed=True)));stage='exports-freed'
            if stage=='exports-freed' and all((OUT/f'exports-freed{r}.json').is_file() for r in range(8)):
                (OUT/'release-exit.json').write_text(json.dumps(dict(all8_exports_freed=True)));safe_release=True;break
            if any(v is not None for v in states):raise RuntimeError(('Worker exited before coordinated quiescence; do not free peer buffers',states))
            time.sleep(.5)
        else:raise TimeoutError('Fresh EP8 replay quiescence deadline; retain workers and inspect, no automatic retry')
        states=[p.wait(timeout=45) for p,f in children]
        assert all(v==0 for v in states),('diagnostic validation failed; safely released after all8 drained',states)
        (OUT/'complete.json').write_text(json.dumps(dict(complete=True,diagnostic_only=True,workers=8,config=CFG)))
    except BaseException:
        if safe_release:
            (OUT/'failed-safe.json').write_text(json.dumps(dict(all8_exports_freed=True,error=traceback.format_exc())))
            raise
        (OUT/'failed-closed.json').write_text(json.dumps(dict(requires_inspection=True,stage=stage,controller_retained=True,workers_retained=True,controller_pid=os.getpid(),pids=[p.pid for p,f in children],error=traceback.format_exc(),reason='No next-stage all8 proof; keep entire allocation step alive for inspection')))
        # Keep the controller and its allocation step alive, not merely the
        # children. The SSH launcher is detached before any GPU work starts.
        while True:time.sleep(1)
    finally:
        if not safe_release:
            (OUT/'failed-closed.json').write_text(json.dumps(dict(requires_inspection=True,stage=stage,workers_retained=True,pids=[p.pid for p,f in children],reason='No next-stage all8 proof; no unapproved IPC free/terminate/kill permitted')))
        for p,f in children:f.close()

if __name__=='__main__':main()
