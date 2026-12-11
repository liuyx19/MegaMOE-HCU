"""Capture representative real inputs, and collect a separate service timing series."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import mmap
import os
import struct
import sys
import time
import traceback

parser = ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--shared-root',type=Path,required=True)
parser.add_argument('--shared-mount',default='/experiment')
parser.add_argument('--release',type=Path,required=True,help='S4b release directory with manifest.json and s4b-plan.json')
parser.add_argument('--fixture-dir',type=Path,required=True)
parser.add_argument('--baseline',type=Path,required=True)
parser.add_argument('--router-url',required=True)
options = parser.parse_args()
source = Path(__file__).resolve().parent
here = options.output.resolve()
shared = options.shared_root.resolve()
record_directory = str(Path(options.shared_mount) / here.relative_to(shared))
manifest = json.loads((options.release/'manifest.json').read_bytes())
control = Path(manifest['control_root'])
original = (options.release/'s4b-plan.json').read_bytes()
assert (control/'suite-plan.json').read_bytes() == original
assert hashlib.sha256(original).hexdigest() == manifest['active_plan_sha256']
from standard_ttft import load, wave
fixtures, bodies = load(options.fixture_dir)
reference = json.loads(options.baseline.read_bytes())['cases']
assert len(fixtures['cases']) == 18
url = options.router_url
here.mkdir(parents=True,exist_ok=False)


def write(name, value):
    file = here/name
    temporary = file.with_suffix('.next')
    temporary.write_text(json.dumps(value,indent=2))
    temporary.replace(file)


def publish(raw):
    file = control/'s4b-moe-replay.next'
    file.write_bytes(raw)
    with (control/'suite-control.bin').open('r+b') as stream, mmap.mmap(stream.fileno(),4096) as mm:
        next_epoch = struct.unpack_from('<Q',mm,8)[0]+1
        mm[0] = 0
        file.replace(control/'suite-plan.json')
        struct.pack_into('<Q', mm, 8, next_epoch)
        mm[0] = 3
        mm.flush()


def params(case, trial, mode, selected=()):
    plan = json.loads(original)
    plan['observed_parent'] = plan['plugins']['FULL-MEGAMOE']
    plan['plugins']['FULL-MEGAMOE'] = plugin
    plan['moe_replay_observer'] = dict(case=case, trial=trial, mode=mode, selected=selected,
                                      directory=record_directory)
    publish(json.dumps(plan,separators=(',',':')).encode())


def request(case):
    rows = wave(url,case,fixtures,bodies)
    assert [r['output_ids'][0] for r in rows] == reference[case]['reference_first_per_member'],case
    return rows


def flush():
    params('single-4k','flush','flush')
    request('single-4k')
    publish(original)


def errors():
    return [(f.name,f.read_text()[-1200:]) for f in here.glob('*error*.txt')]


plugin_bytes = (source/'capture.py').read_bytes()
sha = hashlib.sha256(plugin_bytes).hexdigest()
plugin = dict(file='moe-realcase-'+sha[:18]+'.py',sha256=sha)
plugin_path = control/'plugins'/plugin['file']
if not plugin_path.exists():
    plugin_path.write_bytes(plugin_bytes)
else:
    assert plugin_path.read_bytes() == plugin_bytes

result = {}
try:
    disk = os.statvfs(here)
    assert disk.f_bavail*disk.f_frsize >= 40*(1<<30),'capture needs space for real packed weights and activations'
    write('fixtures.json',fixtures)
    # Start with short and a full-chunk case to qualify every ABI field quickly.
    names = ['single-4k','single-32k'] + [k for k in fixtures['cases'] if k not in ('single-4k','single-32k')]
    for case in names:
        print('inventory',case,flush=True)
        write('state.json',dict(stage='timing',case=case,complete=list(result)))
        request(case)
        official = [request(case) for _ in range(3)]
        timed = []
        for i in range(3):
            trial = f'{case}-t{i}'
            params(case,trial,'timing')
            timed.append(request(case))
        flush()
        assert not errors(),errors()
        pattern = json.loads((here/'timings'/f'{case}-t0-rank0.json').read_bytes())
        layer10 = [r for r in pattern if r['layer']==10]
        assert layer10,case
        ordinals = [r['ordinal'] for r in layer10]
        selected = sorted({(ordinals[j],10) for j in [0,(len(ordinals)-1)//2,len(ordinals)-1]})
        if case in ('single-4k','single-32k'):
            selected.extend((ordinals[0],layer) for layer in (1,19))
        print('capture',case,selected,flush=True)
        write('state.json',dict(stage='capturing',case=case,selected=selected,complete=list(result)))
        params(case,f'{case}-data','capture',selected)
        captured = request(case)
        publish(original)
        assert not errors(),errors()
        cases = []
        for ordinal,layer in selected:
            name = f'call-{ordinal:04d}-L{layer:02d}'
            snapshots = [here/'cases'/case/name/f'rank{rank}.json' for rank in range(8)]
            # Real batching may differ across waves. Keep only complete observed launches.
            if all(f.is_file() for f in snapshots):
                cases.append(dict(key=f'{case}/{name}', ranks=[json.loads(f.read_bytes()) for f in snapshots]))
            elif any(f.is_file() for f in snapshots):
                raise RuntimeError(('incomplete EP8 snapshot',case,ordinal,layer))
        assert cases,case
        result[case]=dict(cases=cases,client=official,instrumented_client=timed,capture_client=captured,
                          planned=selected,service_call_count_rank0=len(pattern))
        write('case-index.json',result)
    write('state.json',dict(stage='captured',complete=list(result)))
finally:
    publish(original)
    assert (control/'suite-plan.json').read_bytes()==original
    print('restored S4b',flush=True)
