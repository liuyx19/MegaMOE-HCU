"""Replay captured expert inputs through production P3/F1 and complete fusion."""
import argparse
from pathlib import Path
import socket
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api.input_prefix import produce_ep

"""Same-request EP8 replay of the retained fused D and D+P3 Down paths."""
import ctypes as ct
import hashlib
import importlib.util
import inspect
import json
import os
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# Set once in main; the eight workers inherit the frozen settings via fork.
PROFILE = False


def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ScheduledDown:
    def __init__(self,original,rank,use_queue=False):
        self.original=original
        self.rank=rank
        self.cache={}
        self.substage_events=[]
        self.use_queue=use_queue
        self.last_order=None
        self.lib=ct.CDLL(str(P3_BINARY))
        self.lib.p3_keys.argtypes=[ct.c_void_p]*3+[ct.c_int]*3+[ct.c_void_p]
        self.lib.p3_order.argtypes=[ct.c_void_p]*2+[ct.c_int,ct.c_void_p]
        self.lib.launch_scheduled_down.argtypes=[ct.c_void_p]*9+[ct.c_int]*3+[ct.c_uint64,ct.c_void_p,ct.c_void_p]
        if use_queue:
            self.qlib=ct.CDLL(str(QUEUE_BINARY))
            self.qlib.p3_queue.argtypes=[ct.c_void_p]*4+[ct.c_int]*2+[ct.c_void_p]
            self.qlib.p3_merge.argtypes=[ct.c_void_p]*4+[ct.c_int]*2+[ct.c_void_p]

    def return_rows(self,p,weights,quant,scale,indices,routes,block_m,n_loop):
        assert (block_m,n_loop,quant.shape[1],len(weights[0]))==(64,4,2304,48)
        tiles=(len(routes)+63)//64
        if tiles not in self.cache:
            if self.use_queue:
                self.cache[tiles]=(torch.empty(tiles,dtype=torch.int32,device=quant.device),
                                   torch.empty(tiles,dtype=torch.int32,device=quant.device),
                                   torch.empty(9,dtype=torch.int32,device=quant.device),
                                   torch.empty(tiles,dtype=torch.int32,device=quant.device))
            else:
                self.cache[tiles]=(torch.empty(tiles,dtype=torch.int64,device=quant.device),
                                   torch.empty(8,dtype=torch.int32,device=quant.device),
                                   torch.empty(tiles,dtype=torch.int32,device=quant.device))
        stream=torch.cuda.current_stream(quant.device).cuda_stream
        self.substage_events=[]
        self.mark('entry')
        if self.use_queue:
            peers,ordinals,counters,order=self.cache[tiles]
            status=self.qlib.p3_queue(routes.data_ptr(),peers.data_ptr(),ordinals.data_ptr(),
                                      counters.data_ptr(),len(routes),p.num_max_tokens_per_rank,stream)
            if status:raise RuntimeError(f'p3_queue HIP {status}')
            self.mark('queue')
            status=self.qlib.p3_merge(peers.data_ptr(),ordinals.data_ptr(),counters.data_ptr(),
                                      order.data_ptr(),tiles,self.rank,stream)
            if status:raise RuntimeError(f'p3_merge HIP {status}')
            self.mark('merge')
        else:
            keys,counters,order=self.cache[tiles]
            status=self.lib.p3_keys(routes.data_ptr(),keys.data_ptr(),counters.data_ptr(),len(routes),p.num_max_tokens_per_rank,self.rank,stream)
            if status: raise RuntimeError(f'p3_keys HIP {status}')
            self.mark('keys')
            permutation=torch.argsort(keys,stable=True)
            self.mark('sort')
            status=self.lib.p3_order(permutation.data_ptr(),order.data_ptr(),tiles,stream)
            if status: raise RuntimeError(f'p3_order HIP {status}')
            self.mark('order')
        self.last_order=order
        args=(quant,weights[0],scale,weights[1],indices,routes,p.buffer,*self.original.down_replica)
        offset=p.combine.data_ptr()-p.buffer.data_ptr()
        status=self.lib.launch_scheduled_down(*(v.data_ptr() for v in args),len(routes),49,
                                               p.num_max_tokens_per_rank,offset,order.data_ptr(),stream)
        if status: raise RuntimeError(f'P3 down HIP {status}')
        self.mark('down')

    def mark(self,name):
        if PROFILE:
            event=torch.cuda.Event(enable_timing=True);event.record();self.substage_events.append((name,event))

    def timings(self):
        return {name:self.substage_events[i-1][1].elapsed_time(event)
                for i,(name,event) in enumerate(self.substage_events) if i}


class Recorder:
    def __init__(self):self.events=[]
    def reset(self):self.events=[]
    def mark(self,name):
        event=torch.cuda.Event(enable_timing=True);event.record();self.events.append((name,event))
    def timings(self):
        return {name:self.events[i-1][1].elapsed_time(event)
                for i,(name,event) in enumerate(self.events) if i}


class F1Activation:
    def __init__(self):
        lib=ct.CDLL(str(F1_BINARY))
        self.launch=lib.launch_wave_swiglu
        self.launch.argtypes=[ct.c_void_p]*4+[ct.c_int]*2+[ct.c_float,ct.c_int,ct.c_void_p]
        self.launch.restype=ct.c_int
    def apply(self,x,limit,rows,*,expect_m,output,scales):
        status=self.launch(x.data_ptr(),output.data_ptr(),scales.data_ptr(),rows.data_ptr(),
                           x.shape[1],expect_m,limit,1,torch.cuda.current_stream(x.device).cuda_stream)
        if status:raise RuntimeError(f'F1 activation HIP {status}')


def patched(native,projection,recorder=None,activation=None):
    source=inspect.getsource(native)
    for name in ('l1_weights','l2_weights'):
        old=f'_check_weights({name}, local_experts,'
        assert source.count(old)==1,old
        source=source.replace(old,f'_check_weights({name}, local_experts-1,',1)
    old='        grouped_gemm((x, scale), l1_weights, gate_up, indices, block_m=block_m1, n_loop=n_loop1)\n'
    assert source.count(old)==1
    source=source.replace(old,'        _proj.original.project((x, scale), l1_weights, gate_up, indices, block_m=block_m1, n_loop=n_loop1)\n'
                          if isinstance(projection,ScheduledDown) else
                          '        _proj.project((x, scale), l1_weights, gate_up, indices, block_m=block_m1, n_loop=n_loop1)\n',1)
    start='        grouped_gemm((act, act_scale), l2_weights, down, indices, block_m=block_m2, n_loop=n_loop2)\n'
    finish='    rank_barrier(p, rank_idx=rank, num_ranks=ranks, barrier_signal_slot_base=20)\n'
    assert source.count(start)==source.count(finish)==1
    head,_,tail=source.partition(start)
    old,_,rest=tail.partition(finish)
    assert 'scatter_routes' in old and 'scatter_rank_partials' in old
    source=head+'        _proj.return_rows(p,l2_weights,act,act_scale,indices,routes,block_m2,n_loop2)\n'+finish+rest
    if activation is not None:
        old='            from lightop import fuse_silu_mul_clamp_quant_ep\n            fuse_silu_mul_clamp_quant_ep(\n'
        assert source.count(old)==1
        source=source.replace(old,'            _f1_activation.apply(\n',1)
    if recorder is not None:
        marks=(
            ('    rank_barrier(p, rank_idx=rank, num_ranks=ranks, graph_max_tokens=tokens)\n',
             '    _trace.mark("entry")\n    rank_barrier(p, rank_idx=rank, num_ranks=ranks, graph_max_tokens=tokens)\n    _trace.mark("start_barrier")\n'),
            ('    offsets = w4a8_ext.count_routes(p.buffer, *args, alignment)\n',
             '    offsets = w4a8_ext.count_routes(p.buffer, *args, alignment)\n    _trace.mark("count")\n'),
            ('                           device_rows, inverse, route_weights)\n',
             '                           device_rows, inverse, route_weights)\n    _trace.mark("gather")\n'),
            ('        from lightop import fuse_silu_mul_clamp_quant\n',
             '        _trace.mark("gate")\n        from lightop import fuse_silu_mul_clamp_quant\n'),
            ('        _proj.return_rows(p,l2_weights,act,act_scale,indices,routes,block_m2,n_loop2)\n',
             '        _trace.mark("activation")\n        _proj.return_rows(p,l2_weights,act,act_scale,indices,routes,block_m2,n_loop2)\n        _trace.mark("down_return")\n'),
            ('    rank_barrier(p, rank_idx=rank, num_ranks=ranks, barrier_signal_slot_base=20)\n',
             '    rank_barrier(p, rank_idx=rank, num_ranks=ranks, barrier_signal_slot_base=20)\n    _trace.mark("end_barrier")\n'),
            ('        w4a8_ext.combine_routes(p.buffer, combine_group_map, y, *args,\n',
             '        w4a8_ext.combine_routes(p.buffer, combine_group_map, y, *args,\n'))
        for old,new in marks:
            assert source.count(old)==1,old
            source=source.replace(old,new,1)
        old='                                os.environ.get("MEGAMOE_W4A8_COMPACT_COMBINE", "1") == "1", rank_partials)\n'
        assert source.count(old)==1
        source=source.replace(old,old+'        _trace.mark("combine")\n',1)
    scope=dict(vars(native),_proj=projection,_trace=recorder,_f1_activation=activation)
    exec(compile(source,str(Path(__file__)), 'exec'),scope)
    return scope['w4a8_mega_moe']


def verify_replica(rank,normal,replica):
    checks=[]
    for receiver in range(8):
        owner,slot=divmod(PLACEMENT[receiver],48)
        for section,ordinary in (('gate',normal['l1']),('down',normal['l2'])):
            for index in (0,1):
                target=replica[section][index]
                if owner==receiver:
                    if rank==receiver: checks.append(bool(torch.equal(ordinary[index][slot],target)))
                    continue
                packet=ordinary[index][slot] if rank==owner else torch.empty_like(target)
                host_packet=packet.cpu();dist.broadcast(host_packet,src=owner);packet=host_packet.to(target.device)
                if rank==receiver: checks.append(bool(torch.equal(packet,target)))
    assert len(checks)==4 and all(checks),(rank,checks)
    return checks


def worker(rank):
    if torch.cuda.device_count() != 8:
        raise RuntimeError('Expose exactly eight gfx936 DCUs')
    torch.cuda.set_device(rank)
    architecture = torch.cuda.get_device_properties(rank).gcnArchName.split(':')[0]
    if architecture != 'gfx936':
        raise RuntimeError(f'Unexpected device architecture on rank {rank}: {architecture}')
    dist.init_process_group('gloo',init_method=RENDEZVOUS,world_size=8,rank=rank)
    import megamoe
    import megamoe.w4a8 as native
    from lightop.quant import per_token_quant_int8
    paths={name:CASES/name/STEM.format(rank=rank)
           for name in ('moe-routed-ingress','megamoe-staged')}
    ingress=torch.load(paths['moe-routed-ingress'],map_location='cpu',weights_only=False)
    staged=torch.load(paths['megamoe-staged'],map_location='cpu',weights_only=False)
    normal=torch.load(CASES/'moe-weights'/f'l{LAYER}-rank{rank}.pt',map_location='cpu',weights_only=False)['weights']
    replica_path=CASES/'moe-replica-weights'/f'l{LAYER}-rank{rank}.pt'
    replica=torch.load(replica_path,map_location='cpu',weights_only=False)['weights']
    device=f'cuda:{rank}'
    normal={k:tuple(t.to(device) for t in v) for k,v in normal.items()}
    replica={k:tuple(t.to(device) for t in v) for k,v in replica.items()}
    global PLACEMENT
    policy_path=BASELINE / 'policy.json'
    raw_policy=policy_path.read_bytes()
    assert hashlib.sha256(raw_policy).hexdigest()=='5fa69f668ba0a1106fde944215ddb66986d4a1ca3cefc1553222d9a552a540c3'
    PLACEMENT=json.loads(raw_policy)['topology'][str(LAYER)]
    assert hashlib.sha256(P3_BINARY.read_bytes()).hexdigest()=='299ed77165da2920ac796ed5422a3d4956d2aea1ff3015c07925f82f396cda81'
    replica_checks=verify_replica(rank,normal,replica)
    x=ingress['inputs']['hidden'].to(device)
    qx,scale=per_token_quant_int8(x)
    qx_exact=bool(torch.equal(qx,staged['inputs']['x'].to(device)))
    weight_exact=bool(torch.equal(ingress['inputs']['weights'].to(device),staged['inputs']['topk_weights'].to(device)))
    output_exact=bool(torch.equal(ingress['outputs'].to(device),staged['outputs'].to(device)))
    assert qx_exact and weight_exact,(rank,qx_exact,weight_exact)
    ids=staged['inputs']['topk_idx'].to(device)
    canonical_ids=ingress['inputs']['ids'].to(device)
    groups=staged['inputs']['kwargs']['combine_group_map'].to(device)
    policy_file=BASELINE / 'policy.json'
    policy=json.loads(policy_file.read_text())['policies'][f'{LENGTH}:{LAYER}:{CONTEXT}']
    table=torch.arange(384,dtype=torch.int64)
    table=(table//48*49+table%48)[None].expand(16,384).clone()
    for source,bucket,expert,target in policy['source_bucket_targets']:
        if source==rank:table[bucket,expert]=target*49+48
    remap=load_module(BASELINE / 'f7_remap.py','megamoe_f7_remap')
    redirected=remap.fused_stripe(canonical_ids,table.to(device))
    remap_exact=bool(torch.equal(redirected,ids))
    assert remap_exact,(rank,'retained D remap differs from staged IDs')
    valid=canonical_ids>=0
    route_canonical=bool(torch.equal(groups[ids[valid]],(canonical_ids[valid]//48).int()))
    # The group map follows model logical ownership, which can differ from
    # physical ID // 48 under EPLB. The captured staged IDs are authoritative.
    local_counts=torch.bincount(ids[ids>=0].reshape(-1),minlength=392).to(torch.int32)
    local_counts=local_counts.cpu();dist.all_reduce(local_counts,op=dist.ReduceOp.SUM)
    rank_counts=local_counts.view(8,49)
    route_stats=dict(valid_routes_by_rank=rank_counts.sum(1).cpu().tolist(),
                     active_experts_by_rank=(rank_counts>0).sum(1).cpu().tolist(),
                     padded_rows_by_rank=(((rank_counts+63)//64)*64).sum(1).cpu().tolist())
    by_target=torch.bincount((ids[ids>=0]//49).reshape(-1),minlength=8).to(torch.int64)
    by_target=by_target.cpu()
    all_sources=[torch.empty_like(by_target) for _ in range(8)]
    dist.all_gather(all_sources,by_target)
    route_stats['routes_source_to_target']=[v.cpu().tolist() for v in all_sources]
    buf=megamoe.get_symm_buffer_for_mega_moe(dist.group.WORLD,392,4096,6,5120,2304,quant_mode='w4a8')
    buf.x[:len(x)].copy_(qx)
    buf.x_sf[:len(x)].copy_(scale.reshape(-1))
    buf.topk_idx[:len(x)].copy_(ids)
    buf.topk_weights[:len(x)].copy_(staged['inputs']['topk_weights'].to(device))
    helper=load_module(BASELINE / 'f33_projections.py','megamoe_compact_projection')
    compact=helper.CompactProjections(KERNEL_ROOT,replica['gate'],replica['down'])
    projection=ScheduledDown(compact,rank)
    assert len(x) in (3828,3962,4096),len(x)
    f1_path=F1_BINARY
    assert hashlib.sha256(f1_path.read_bytes()).hexdigest()=='2c3996d3e8cad2a6a2f34dfe60de4bcf1c27e890a5e1136ee3b4db8fab84230f'
    parent=patched(native,projection,activation=F1Activation())
    complete_measure(rank,buf,x,normal,replica,groups,ids,rank_counts,ingress,staged,parent,native,table,remap)
    dist.barrier();buf.destroy();dist.destroy_process_group()
"""Eight-rank complete-operator harness. Enter with immutable symm buffers ready."""
def bitwise_diff(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError('reference shape or dtype mismatch')
    integer_type = {torch.bfloat16: torch.int16, torch.float32: torch.int32}.get(actual.dtype, actual.dtype)
    left = actual.view(integer_type)
    right = expected.view(integer_type)
    if torch.equal(left, right):
        return 0
    # Mismatch accounting stays outside timed CUDA events and bounds temporaries.
    return sum(int(torch.count_nonzero(a != b)) for a, b in zip(left.split(32), right.split(32)))


def complete_measure(rank, buf, x, normal, replica, groups, ids, counts, ingress, staged,parent,native,table,remap):
    import hashlib, megamoe
    from lightop import fuse_silu_mul_clamp_quant
    from sglang.srt.layers.quantization.compressed_tensors import quant_ops
    from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import W8A8_TRITONJSON
    dev=x.device; cap=buf.num_max_tokens_per_rank; M=len(x)
    def alloc(dims, dtype):return torch.empty(dims,device=dev,dtype=dtype)
    base=CASES
    def item(name):return torch.load(base/name/STEM.format(rank=rank),map_location='cpu',weights_only=False)
    sw=torch.load(base/'shared-weights'/f'l{LAYER}-rank{rank}.pt',map_location='cpu',weights_only=False)
    gate_ref=item('shared-gate').to(dev); down_ref=item('shared-output').to(dev); gold=item('post-add-buffer').to(dev)
    routed_ref=staged['outputs'].to(dev)
    assert torch.equal(routed_ref*1.5+down_ref,gold)
    q_ref,scale_ref=fuse_silu_mul_clamp_quant(gate_ref,10.)
    g1,s1=(v.to(dev) for v in sw['gate']); g2,s2=(v.to(dev) for v in sw['down'])
    def dense(q,w,sa,sb):
        k,n=w.shape
        lut=W8A8_TRITONJSON.get_triton_cache(W8A8_TRITONJSON.get_w8a8json_name(n,k),n,k) or {}
        bucket=2048 if M<4096 else 4096
        cfg=lut.get(f'{bucket}_{n}_{k}') if f'1_{n}_{k}' in lut else None
        return quant_ops.triton_scaled_mm(q,w,sa,sb,out_dtype=torch.bfloat16,bias=None,best_config=cfg)
    inp=buf.x[:M];ins=buf.x_sf[:M].view(-1,1)
    gate=dense(inp,g1,ins,s1);down=dense(q_ref,g2,scale_ref,s2)
    base_checks=dict(gate=bitwise_diff(gate,gate_ref),down=bitwise_diff(down,down_ref))
    del gate,down
    C=megamoe._C; sp,handle=C.allocate_hip_ipc_signal_buffer(128)
    hs=[None]*8;dist.all_gather_object(hs,handle)
    signals=C.open_hip_ipc_handles(hs,rank);signals[rank]=sp
    hip=ct.CDLL('libamdhip64.so');hip.hipMemset.argtypes=[ct.c_void_p,ct.c_int,ct.c_size_t]
    assert hip.hipMemset(sp,0,128)==0
    ptrs='peers signals counts offsets routes experts error x act w1 w2 r1 r2 scale act_scale s1 s2 rs1 rs2 gate out group'.split()
    tail='ticks inverse sw1 sw2 swscale1 swscale2 sg sd sq ss recv_stats shared_pack audit_shared_raw'.split()
    class Args(ct.Structure):
        _fields_=[(n,ct.c_void_p) for n in ptrs]+[(n,ct.c_uint64) for n in 'xo so io wo co'.split()]+[(n,ct.c_int) for n in 'rank tokens capacity max_rows epoch'.split()]+[(n,ct.c_void_p) for n in tail]
    def packed(w):
        k,n=w.shape
        return w.T.contiguous().view(n//16,16,k//32,4,8).permute(0,2,3,1,4).contiguous()
    i=torch.int32;f=torch.float32;b=torch.bfloat16;qi=torch.int8
    rows=int((((counts.view(8,49)+63)//64).sum(1).max()*64).item())
    bufs=dict(peers=torch.tensor(buf.handle.buffer_ptrs,device=dev,dtype=torch.int64),signals=torch.tensor(signals,device=dev,dtype=torch.int64),
        counts=alloc(512,i),offsets=alloc(50+2*M,i),routes=alloc(rows,i),experts=alloc(rows,i),error=alloc(1,i),
        x=alloc((max(rows,(M+15)//16*16),5120),qi),act=alloc((rows,2304),qi),w1=normal['l1'][0],w2=normal['l2'][0],r1=replica['gate'][0],r2=replica['down'][0],
        scale=alloc(rows,f),act_scale=alloc(rows,f),s1=normal['l1'][1],s2=normal['l2'][1],rs1=replica['gate'][1],rs2=replica['down'][1],
        gate=alloc((rows,2304),b),out=alloc((M,5120),b),group=groups,inverse=alloc(8*cap*6,i),sw1=packed(g1),sw2=packed(g2),
        swscale1=s1,swscale2=s2,sg=alloc((M,4608),b),sd=alloc((M,5120),b),sq=alloc(((M+15)//16*16,2304),qi),ss=alloc(M,f),shared_pack=alloc(((M+15)//16*16,5120),qi),recv_stats=torch.zeros(49,device=dev,dtype=i))
    # Retain the production launch geometry and device-side row count.
    # Valid tags guard inactive Gate rows, activation reads the row count,
    # and P3 stores Down results directly into the return buffer.
    nominal=((8*cap*6+49*63+63)//64)*64
    native_x=alloc((nominal,5120),qi)
    native_scale=alloc(nominal,f)
    native_tags=alloc(nominal,i);native_routes=alloc(nominal,i)
    native_gate=alloc((rows,4608),b)
    buf._w4a8_workspace=((nominal,5120,2304),native_routes,native_tags,native_x,native_scale,native_gate,
        native_x.view(-1)[:nominal*2304].view(nominal,2304),native_scale.view(-1,1),bufs['out'])
    bufs.update(x=native_x,scale=native_scale,routes=native_routes,experts=native_tags)
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    layouts=[v.data_ptr()-buf.buffer.data_ptr() for v in (buf.x,buf.x_sf,buf.topk_idx,buf.topk_weights,buf.combine)]
    arg=Args(*(bufs[n].data_ptr() for n in ptrs),*layouts,rank,M,cap,rows,0,*(bufs[n].data_ptr() if n in bufs else 0 for n in tail))
    libs={};identities={}
    for name,entry in CANDIDATES.items():
        path,sha=entry
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha
        lib=ct.CDLL(path);lib.launch_moe.argtypes=[ct.POINTER(Args),ct.c_int,ct.c_int,ct.c_void_p,ct.POINTER(ct.c_int)]
        lim=(ct.c_int*3)();assert lib.prepare_moe(3,ct.byref(lim))==0
        libs[name]=lib;identities[name]=[sha,list(lim)]
    def interleave(parameters):
        w,s=parameters
        assert w.is_contiguous() and s.is_contiguous()
        wc=w.view(torch.uint8).view(-1,5120//64,2,9,256*32).transpose(2,3).contiguous()
        sc=s.view(-1,2,9,256).transpose(1,2).contiguous()
        return wc,sc
    if any(hasattr(l,'needs_paired_weights') for l in libs.values()):
        all_packed=(*interleave(normal['l1']),*interleave(replica['gate']))
    def panel_weights(base):
        # base is [N/16, K/32, 4, 16, 8]. Keep dtype and lane ownership.
        a,b,*tail=base.shape
        encoded=base.view(a//8,8,b,*tail).transpose(1,2).contiguous()
        assert torch.equal(encoded.transpose(1,2).reshape_as(base),base)
        return encoded
    panel=[panel_weights(bufs[key]) for key in ('sw1','sw2')]
    original_ptrs=(bufs['sw1'].data_ptr(),bufs['sw2'].data_ptr())
    panel_ptrs=tuple(v.data_ptr() for v in panel)
    by_name={name:(panel_ptrs if hasattr(lib,'shared_weight_panel_8') else original_ptrs)
             for name,lib in libs.items()}
    nt=bufs['sw1'].shape[0]
    order=torch.arange(nt,device=dev).reshape(2,-1,4).transpose(0,1).reshape(-1)
    assert torch.equal(order.sort()[0],torch.arange(nt,device=dev))
    paired=panel_weights(bufs['sw1'].index_select(0,order))
    for name,lib in libs.items():
        if hasattr(lib,'pairs_shared_panels'):by_name[name]=(paired.data_ptr(),panel_ptrs[1])
    def fragment_pairs(x):
        groups,blocks,nfrag=x.shape[:3]
        assert nfrag==8 and x.numel()==groups*blocks*8*64*8
        old=x.view(groups,blocks,4,2,64,8)
        paired_columns=old.transpose(3,4).contiguous()
        assert torch.equal(paired_columns.transpose(3,4),old)
        return paired_columns
    gate_columns=fragment_pairs(paired)
    down_columns=fragment_pairs(panel[1])
    for key,lib in libs.items():
        g,d=by_name[key]
        if hasattr(lib,'pairs_w8_fragments_gate'):g=gate_columns.data_ptr()
        if hasattr(lib,'pairs_w8_fragments_down'):d=down_columns.data_ptr()
        by_name[key]=(g,d)
    raw_gate=torch.empty_like(gate_ref)
    local_count=counts.view(8,49)[rank].to(device=dev,dtype=i)
    stream=torch.cuda.current_stream().cuda_stream;used=ct.c_int()
    import struct
    table_receipts={}
    for name,lib in libs.items():
        if not hasattr(lib,'initialize_exact_bf16_silu'):continue
        host=ct.create_string_buffer(2*65536)
        init=lib.initialize_exact_bf16_silu
        init.argtypes=[ct.c_void_p,ct.c_void_p];init.restype=ct.c_int
        assert init(stream,ct.addressof(host))==0
        data=host.raw
        vals=struct.unpack('<65536H',data)
        assert vals[0]==0 and vals[0x8000]==0x8000 and vals[0x4120]==vals[0x7f80]
        table_receipts[name]=hashlib.sha256(data).hexdigest()
    assert len(set(table_receipts.values()))==1
    (OUT/f'silu_table{rank}.json').write_text(json.dumps(table_receipts))
    lut=torch.frombuffer(bytearray(data),dtype=torch.bfloat16).clone().to(dev)
    g,u=gate_ref.chunk(2,dim=1)
    product_ref=(lut[g.contiguous().view(torch.int16).int().bitwise_and(65535)].float()*u.float().clamp(-10,10)).bfloat16()
    def run(name):
        if hasattr(libs[name],'needs_paired_weights'):
            arg.w1,arg.s1,arg.r1,arg.rs1=[v.data_ptr() for v in all_packed]
        else:
            arg.w1,arg.s1,arg.r1,arg.rs1=[bufs[k].data_ptr() for k in ('w1','s1','r1','rs1')]
        arg.sw1,arg.sw2=by_name[name]
        arg.epoch+=1
        rc=libs[name].launch_moe(ct.byref(arg),3,320,stream,ct.byref(used))
        if rc:raise RuntimeError(('launch',name,rc))
        if name=='split':
            g=dense(inp,g1,ins,s1);q,sc=fuse_silu_mul_clamp_quant(g,10.)
            d=dense(q,g2,sc,s2)
            bufs['out'].mul_(1.5).add_(d)
            bufs['recv_stats'].add_(bufs['counts'][:49])
    assert base_checks==dict(gate=0,down=0), (rank,base_checks)
    from lightop.quant import per_token_quant_int8
    canonical=ingress['inputs']['ids'].to(dev)
    weights=ingress['inputs']['weights'].to(dev)
    table=table.to(dev)
    valid=ids[ids>=0]
    route_matrix=torch.bincount(valid//49,minlength=8).cpu().tolist()
    def stage():
        selected=remap.fused_stripe(canonical,table)
        native._stage_w4a8_inputs(x,selected,weights,buf)
    def run_parent():
        shared_q,shared_scale=per_token_quant_int8(x)
        shared_gate=dense(shared_q,g1,shared_scale.reshape(-1,1),s1)
        shared_act,shared_act_scale=fuse_silu_mul_clamp_quant(shared_gate,10.)
        shared_out=dense(shared_act,g2,shared_act_scale,s2)
        stage()
        parent(bufs['out'],normal['l1'],normal['l2'],buf,activation_clamp=10.,combine_group_map=groups)
        bufs['out'].mul_(1.5).add_(shared_out)
    samples = []
    candidate_names = list(libs)
    if PROTOCOL == 'current':
        selected = candidate_names[0]
        libs['FUSED-STAGED'] = libs[selected]
        identities['FUSED-STAGED'] = identities[selected]
        by_name['FUSED-STAGED'] = by_name[selected]
    OUT.mkdir(parents=True,exist_ok=True)
    def save():
        (OUT/f'rank{rank}.json').write_text(json.dumps(dict(rank=rank,source=str(base),length=LENGTH,context=CONTEXT,base_checks=base_checks,
             identities=identities,samples=samples,hist=local_count.tolist(),tokens=M,route_matrix=route_matrix)))
    save()
    warm_path = str(BASELINE / 'warm.so')
    warm_sha = ASSET_SHA['baseline/warm.so']
    assert hashlib.sha256(Path(warm_path).read_bytes()).hexdigest()==warm_sha
    warm=ct.CDLL(warm_path);warm.warm_collective.argtypes=[ct.c_void_p,ct.c_void_p]
    assert warm.warm_collective(bufs['error'].data_ptr(),stream)==0
    torch.cuda.synchronize();dist.barrier()
    for group in range(GROUPS + 1):
        if PROTOCOL == 'current':
            # Same iteration order as the latest unit. The legacy staging arm
            # calls the same library and is kept outside the primary result.
            order = ['P3', 'FUSED-STAGED', candidate_names[0], 'P3']
            rotate_by = group % len(order)
            order = order[rotate_by:] + order[:rotate_by]
        else:
            rotate_by = group % len(candidate_names)
            rotated = candidate_names[rotate_by:] + candidate_names[:rotate_by]
            if group % 2 == 0:
                rotated.reverse()
            order = ['P3', *rotated, 'P3']
        for name in order:
            if name in libs and hasattr(libs[name],'emits_shared_product'):
                arg.audit_shared_raw=raw_gate.data_ptr() if group==0 else None
                if group==0:raw_gate.fill_(float('nan'))
            else:arg.audit_shared_raw=None
            bufs['recv_stats'].fill_(17);bufs['out'].fill_(float('nan'));torch.cuda.synchronize();dist.barrier()
            begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            inner=torch.cuda.Event(enable_timing=True)
            cpu_start=time.perf_counter_ns()
            begin.record()
            if name=='P3':
                run_parent()
            else:
                if name == 'FUSED-STAGED':
                    stage()
                else:
                    produce_ep(x, canonical, weights, table, buf)
                inner.record()
                run(name)
            end.record()
            submitted=time.perf_counter_ns()
            end.synchronize()
            done=time.perf_counter_ns()
            neq = bitwise_diff
            res=dict(group=group,name=name,ms=begin.elapsed_time(end),different=neq(bufs['out'],gold),
                     error=bufs['error'].item() if name in libs else 0,
                     stats=neq(bufs['recv_stats'],local_count+17) if name in libs else 0,
                     host_submit_us=(submitted-cpu_start)/1e3,host_until_output_us=(done-cpu_start)/1e3,
                     kernel_ms=inner.elapsed_time(end) if name in libs else None)
            if name in libs:
                q=bufs['sq']
                if hasattr(libs[name],'emits_packed_activation'):
                    q=q.view(-1,2304//32,4,16,8).permute(0,3,1,2,4).reshape(-1,2304)
                if name in libs and hasattr(libs[name],'emits_shared_product'):
                    prod=bufs['sg'].view(-1)[:M*2304].view(M,2304)
                    if hasattr(libs[name],'shared_wave_product_layout'):
                        aligned=M//16*16
                        body=prod[:aligned].reshape(-1,2304//16,4,16,4).permute(0,3,1,4,2).reshape(aligned,2304)
                        prod=torch.cat((body,prod[aligned:]))
                    res['product']=neq(prod,product_ref)
                    if group==0:res['raw_shared_gate']=neq(raw_gate,gate_ref)
                    gate_errors=res['product']+res.get('raw_shared_gate',0)
                else:gate_errors=neq(bufs['sg'],gate_ref)
                res.update(gate=gate_errors,activation=neq(q[:M],q_ref),scale=neq(bufs['ss'],scale_ref.reshape(-1)),
                    down=neq(bufs['sd'].view(M,320,4,4).transpose(2,3).reshape(M,5120) if hasattr(libs[name],'emits_shared_down_transposed_four') else bufs['sd'],down_ref),stats=neq(bufs['recv_stats'],local_count+17))
            if group == 0 and name in libs and name != 'FUSED-STAGED':
                ref_x=staged['inputs']['x'].to(dev)
                ref_s=staged['inputs']['x_sf'].to(dev).reshape(-1)
                res['input_quant_wrong']=neq(buf.x[:M],ref_x)
                res['input_scale_wrong']=neq(buf.x_sf[:M].reshape(-1),ref_s)
                res['route_wrong']=neq(buf.topk_idx[:M],ids)
                res['weight_wrong']=neq(buf.topk_weights[:M],weights)
                res['error']+=sum(res[k] for k in ('input_quant_wrong','input_scale_wrong','route_wrong','weight_wrong'))
            samples.append(res);save()
            errs=torch.tensor([int(any(v for k,v in res.items() if k in ('different','error','gate','activation','scale','down','stats')))])
            dist.all_reduce(errs)
            if errs.item():raise RuntimeError(('native or fused output mismatch',rank,res))
    dist.barrier();torch.cuda.synchronize()
    C.close_hip_ipc_handles([v for i,v in enumerate(signals) if i!=rank]);C.free_hip_ipc_signal_buffer(sp)

def file_sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    global LENGTH, CONTEXT, LAYER, STEM, CASES, BASELINE, OUT, GROUPS, RENDEZVOUS
    global CANDIDATES, ASSET_SHA, KERNEL_ROOT, P3_BINARY, F1_BINARY, QUEUE_BINARY, PROTOCOL
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, required=True, help='Extracted assets directory containing manifest.json')
    parser.add_argument('--case', required=True, metavar='LENGTH:CONTEXT:LAYER')
    parser.add_argument('--candidate', action='append', required=True, metavar='NAME=PATH')
    parser.add_argument('--out', type=Path, required=True, help='New directory for receipts from this window')
    parser.add_argument('--groups', type=int, default=5)
    parser.add_argument('--protocol', choices=('current', 'screen'), default='current')
    parser.add_argument('--verify-assets', action='store_true', help='Check capture digests as well as baseline helper digests')
    args = parser.parse_args()

    assets = args.assets.resolve()
    manifest = json.loads((assets / 'manifest.json').read_bytes())
    LENGTH, CONTEXT, LAYER = map(int, args.case.split(':'))
    if [LENGTH, CONTEXT, LAYER] not in manifest['windows']:
        parser.error('unknown captured window; see assets/manifest.json')
    GROUPS = args.groups
    PROTOCOL = args.protocol
    if GROUPS < 1:
        parser.error('--groups must be positive')
    CASES = assets / 'cases'
    BASELINE = assets / 'baseline'
    KERNEL_ROOT = BASELINE
    P3_BINARY = BASELINE / 'p3_down.so'
    F1_BINARY = BASELINE / 'wave_swiglu.so'
    QUEUE_BINARY = BASELINE / 'p3_queue.so'  # Dormant alternate path in the retained adapter.
    STEM = f'n{LENGTH}-c{CONTEXT}-l{LAYER}-r{{rank}}.pt'
    ASSET_SHA = {}
    for entry in manifest['files']:
        name = entry['path']
        if not name.startswith('baseline/') and not Path(name).name.startswith((f'n{LENGTH}-c{CONTEXT}-l{LAYER}-', f'l{LAYER}-rank')):
            continue
        path = assets / name
        if path.stat().st_size != entry['bytes']:
            raise ValueError(f'Asset size mismatch: {name}')
        if (name.startswith('baseline/') or args.verify_assets) and file_sha(path) != entry['sha256']:
            raise ValueError(f'Asset SHA-256 mismatch: {name}')
        ASSET_SHA[name] = entry['sha256']

    CANDIDATES = {}
    for spec in args.candidate:
        name, sep, path = spec.partition('=')
        if not sep or not name or name in ('P3', 'split', 'FUSED-STAGED') or name in CANDIDATES:
            parser.error(f'invalid or duplicate candidate: {spec}')
        library = Path(path).resolve()
        CANDIDATES[name] = (str(library), file_sha(library))
    if PROTOCOL == 'current' and len(CANDIDATES) != 1:
        parser.error('the current timing protocol takes exactly one candidate library')

    if torch.version.hip is None:
        parser.error('Use the compatible HIP container with eight gfx936 DCUs')
    # Do not create runtime GPU state in the parent before fork.
    OUT = args.out.resolve()
    OUT.mkdir(parents=True, exist_ok=False)
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        RENDEZVOUS = f'tcp://127.0.0.1:{listener.getsockname()[1]}'
    os.environ.setdefault('K3_USE_ASM_TAIL_REDUCE', '0')
    os.environ['MEGAMOE_W4A8_RANK_PARTIALS'] = '0'
    try:
        from importlib.metadata import version
        packages = {name: version(name) for name in ('sglang', 'megamoe', 'deepgemm', 'lightop', 'triton')}
    except ImportError:
        packages = {}
    (OUT / 'run.json').write_text(json.dumps(dict(
        torch=torch.__version__, hip=torch.version.hip, groups=GROUPS, case=args.case,
        packages=packages, capture=manifest['capture'], capture_digest=file_sha(assets/'manifest.json'),
        candidates=CANDIDATES, required_devices=['gfx936'] * 8, protocol=PROTOCOL,
        diagnostic_arms=['FUSED-STAGED'] if PROTOCOL == 'current' else [],
    ), indent=2) + '\n')
    mp.start_processes(worker, nprocs=8, start_method='fork', join=True)
    from summarize import summarize
    result = summarize(OUT)
    (OUT / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['medians'], indent=2), flush=True)


if __name__ == '__main__':
    main()
