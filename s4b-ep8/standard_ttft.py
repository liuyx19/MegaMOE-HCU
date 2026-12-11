"""DeepSeek Prefill TTFT v1. Python 3.10+ standard library."""
import argparse
import concurrent.futures
import gzip
import hashlib
import json
import random
import statistics
import threading
import time
import urllib.request
import uuid
from pathlib import Path

HOME=Path(__file__).resolve().parent
POOL=(671,4787,13769,46012,54994,1060,270,41638,6397,603,35,8205,294,17229,3947,3345,7226,455,3287,304)
QUERY=(201,10375,28,1999,344,223,1002,940,223,1069,33,9361,418,270,1167,1353,603,7805,28)
ARGS={'temperature':0,'max_new_tokens':16,'ignore_eos':True}
HIST={130000:'9391a1735e2de94f3d2265607365473b1d50afd1b7ff52eb50676b6eb1d25714',
      260000:'5878d5d3bbdd75b27a51803eda9fce2d5e9562406ebc2808fe52a9993067d5b4'}
BASE={130000:1707.6706276275218,260000:3453.9643339812756}
GROUPS={**{f'regression-{n}':[n] for n in HIST},
        **{f'single-{k}k':[k*1024] for k in (4,8,16,32,64,128,256,512)},
        **{f'odd-{n}':[n] for n in (4099,32769,65539,262147)},
        'equal-2x4k':[4096,4096],'ragged-3':[4099,8193,16385],
        'mixed-4k-64k':[4096,65536],'mixed-4k-512k':[4096,524288]}
def compact(obj):return json.dumps(obj,separators=(',',':')).encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def make(path):
    path.mkdir(parents=True,exist_ok=True)
    fixtures={};cases={}
    for name,lengths in GROUPS.items():
        items=[]
        for member,n in enumerate(lengths):
            index=8+member;key=f'{n}-{index}'
            if key not in fixtures:
                rng=random.Random(410000+n*100+index)
                ids=rng.choices(POOL,k=n-len(QUERY))+list(QUERY)
                data=compact(dict(input_ids=ids,sampling_params=ARGS,stream=True))
                if index==8 and n in HIST:assert sha(data)==HIST[n]
                filename=key+'.json.gz'
                (path/filename).write_bytes(gzip.compress(data,compresslevel=5,mtime=0))
                fixtures[key]=dict(file=filename,length=n,index=index,request_sha256=sha(data),ids_sha256=sha(compact(ids)))
            items.append(key)
        cases[name]=items
    manifest=dict(version='gfx936-prefill-ttft-v1',warmup=8,measured=16,statistic='median',output_tokens=16,
                  cold_cache=True,fixtures=fixtures,cases=cases)
    (path/'manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest
def load(path):
    m=json.loads((path/'manifest.json').read_bytes());payloads={}
    for k,f in m['fixtures'].items():
        b=gzip.decompress((path/f['file']).read_bytes());p=json.loads(b)
        assert sha(b)==f['request_sha256'] and len(p['input_ids'])==f['length']
        assert sha(compact(p['input_ids']))==f['ids_sha256'] and p['sampling_params']==ARGS and p['stream'] is True
        payloads[k]=b
    return m,payloads
def once(url,fixture,body,barrier,tag,prefix=None):
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    rid=tag+'-'+uuid.uuid4().hex
    # The single-request clock matches one()/Cold.open(). Groups release all
    # prepared HTTP requests together so long JSON encoding cannot stagger them.
    start=time.perf_counter();first=None;final={};done=False
    salt=prefix or rid
    payload=dict(json.loads(body),cache_salt=salt,extra_key=salt,rid=rid)
    req=urllib.request.Request(url,data=compact(payload),headers={'Content-Type':'application/json'})
    if barrier:
        barrier.wait(timeout=60)
        start=time.perf_counter()
    with opener.open(req,timeout=240) as resp:
        for raw in resp:
            if not raw.startswith(b'data:'):continue
            data=raw[5:].strip()
            if data==b'[DONE]':done=True;break
            if not data:continue
            final=json.loads(data)
            if final.get('error'):raise RuntimeError(str(final['error'])[:400])
            if first is None and final.get('output_ids'):first=time.perf_counter()
    end=time.perf_counter();meta=final.get('meta_info',{});out=final.get('output_ids',[])
    assert done and first is not None and meta.get('prompt_tokens')==fixture['length'],(rid,done,meta)
    assert len(out)==meta['completion_tokens']==16 and meta['finish_reason']['type']=='length',(rid,meta)
    assert prefix is not None or meta['cached_tokens']==0,(rid,meta['cached_tokens'])
    return dict(rid=rid,request_sha256=fixture['request_sha256'],prompt_tokens=meta['prompt_tokens'],
                output_ids=out,cached_tokens=meta['cached_tokens'],finish_reason=meta['finish_reason'],
                started=start,first=first,ttft_ms=1000*(first-start),e2e_ms=1000*(end-start))
def wave(url,name,manifest,bodies):
    members=manifest['cases'][name]
    barrier=threading.Barrier(len(members)) if len(members)>1 else None
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(members)) as pool:
        futures=[pool.submit(once,url,manifest['fixtures'][k],bodies[k],barrier,name) for k in members]
        return [f.result() for f in futures]
def measure(url,fixtures,dest,names,reference=None):
    m,b=load(fixtures);dest.mkdir(parents=True,exist_ok=True);result={}
    for name in names:
        target=dest/(name+'.jsonl')
        samples=[]
        with target.open('x',buffering=1) as f:
            for phase,count in [('warmup',8),('measured',16)]:
                for i in range(count):
                    rows=wave(url,name,m,b)
                    if reference is not None:
                        assert [r['output_ids'][0] for r in rows]==reference[name],(name,i,'first token')
                    f.write(json.dumps(dict(phase=phase,index=i,members=rows))+'\n')
                    if phase=='measured':samples.append(rows)
        med=[statistics.median(r[j]['ttft_ms'] for r in samples) for j in range(len(samples[0]))]
        last=statistics.median(max(z['first'] for z in r)-min(z['started'] for z in r) for r in samples)*1000
        result[name]=dict(member_medians_ms=med,last_member_first_token_ms=last,measured_waves=len(samples))
        (dest/'results.json').write_text(json.dumps(result,indent=2));print(name,med,flush=True)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fixtures',type=Path,default=HOME/'fixtures')
    p.add_argument('--make',action='store_true');p.add_argument('--verify',action='store_true')
    p.add_argument('--url');p.add_argument('--out',type=Path);p.add_argument('--cases',nargs='+',choices=GROUPS)
    a=p.parse_args()
    if a.make:make(a.fixtures)
    m,_=load(a.fixtures)
    if a.make or a.verify:print(len(m['cases']),'cases;',len(m['fixtures']),'verified fixtures')
    if a.url:
        if not a.out:p.error('--url requires --out')
        measure(a.url,a.fixtures,a.out,a.cases or list(GROUPS))
