"""Plan private diagnostic views, preserving aliases for every byte used by this capture."""
def view_plan(meta):
    original = meta['layout']
    rows, tokens, cap = meta['padded'], meta['tokens'], meta['cap']
    assert rows >= 0 and rows % 64 == 0 and 0 < tokens <= cap
    # Tiny ragged tails can assign no routed experts to a rank. Keep backing
    # storage for one tile so all descriptor pointers still address valid memory.
    rows = max(rows, 64)
    shared = (tokens + 63) // 64 * 64
    sizes = dict(counts=original['counts'][2], offsets=original['offsets'][2],
                 routes=4*rows, experts=4*rows, x=5120*rows, scale=4*rows,
                 gate=2*4608*rows, act=2304*rows, act_scale=4*rows,
                 inverse=4*8*cap*6, sg=2*4608*shared, sd=2*5120*shared,
                 sq=2304*shared, ss=4*shared, recv_stats=original['recv_stats'][2],
                 shared_pack=5120*shared)
    assert set(sizes)==set(original)
    full = {}; compact = {}; groups = {}; key = 0
    for name,(idx,offset,size) in original.items():
        # Some workspace views expose a larger backing allocation than their declared
        # Tensor length. Use the actual maximum referenced by both layout and kernel.
        full[idx]=max(full.get(idx,0), offset+max(size,sizes[name]))
        groups.setdefault(idx,[]).append((offset,offset+sizes[name],name))
    for intervals in groups.values():
        end=-1
        for lo,hi,name in sorted(intervals):
            if lo>=end:
                start=lo//4096*4096
                key+=1
            compact[name]=[key,lo-start,hi-lo]
            end=max(hi,end)
    def extent(layout):
        out={}
        for idx,offset,size in layout.values():
            out[idx]=max(out.get(idx,0),offset+size)
        return sum(out.values())
    full_views={k:[i,o,max(n,sizes[k])] for k,(i,o,n) in original.items()}
    for a,(i,x,s) in original.items():
        for b,(j,y,t) in original.items():
            if i==j and max(x,y)<min(x+sizes[a],y+sizes[b]):
                assert compact[a][0]==compact[b][0] and compact[a][1]-compact[b][1]==x-y
    return full_views,compact,extent(full_views),extent(compact)
