"""Produce the final striped routes and quantized EP operands in one upstream dispatch."""
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _produce_ep(x, ids, weights, choices, out_x, out_scale, out_ids, out_weights,
                H:tl.constexpr, TOPK:tl.constexpr, BLOCK:tl.constexpr):
    row=tl.program_id(0)
    col=tl.arange(0,BLOCK)
    values=tl.load(x+row*H+col,col<H,other=0).to(tl.float32)
    high=tl.maximum(tl.max(tl.abs(values)),1.e-10)
    scale=high/127.
    quant=libdevice.nearbyint(values*(127./high)).to(tl.int8)
    tl.store(out_x+row*H+col,quant,col<H)
    tl.store(out_scale+row,scale)
    slot=tl.arange(0,8)
    expert=tl.load(ids+row*TOPK+slot,slot<TOPK,other=-1)
    weight=tl.load(weights+row*TOPK+slot,slot<TOPK,other=0)
    bucket=((row*0x45d9f3b)>>7)&15
    physical=tl.load(choices+bucket*384+tl.maximum(expert,0),(slot<TOPK)&(expert>=0),other=-1)
    tl.store(out_ids+row*TOPK+slot,physical,slot<TOPK)
    tl.store(out_weights+row*TOPK+slot,weight,slot<TOPK)


def produce_ep(x, ids, weights, choices, buffer):
    assert x.shape[1]==5120 and ids.shape==(len(x),6) and weights.shape==ids.shape and choices.shape==(16,384)
    assert all(v.is_contiguous() and v.device==x.device for v in (x,ids,weights,choices))
    _produce_ep[(len(x),)](x,ids,weights,choices,buffer.x,buffer.x_sf,buffer.topk_idx,buffer.topk_weights,
                          5120,6,8192,num_warps=8,num_stages=1)
