"""Run each captured invocation using eight real peer-accessible GPUs."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import os
import socket
import statistics
import subprocess
import sys
from uuid import uuid4


def write(path, item):
    temp = path.with_suffix('.next')
    temp.write_text(json.dumps(item, indent=2))
    temp.replace(path)


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    config_dir = args.output/'config'
    config_dir.mkdir(exist_ok=True)
    repo = Path(__file__).resolve().parent
    library_hash = hashlib.sha256(args.library.read_bytes()).hexdigest()
    original_hash = json.loads((repo/'kernel/build.json').read_bytes())['sha256']
    report_path = args.output/'summary.json'
    result = json.loads(report_path.read_bytes()) if report_path.exists() else {}
    for group, info in json.loads(args.index.read_bytes()).items():
        if args.groups and group not in args.groups:
            continue
        for sample in info['cases']:
            if (args.output/'stop-after-current').exists():
                write(args.output/'state.json',dict(stage='stopped_after_case',complete=len(result)))
                return
            key = sample['key']
            if key in result:
                assert result[key]['library_sha256'] == library_hash
                continue
            label = key.replace('/','--')
            run_dir = args.output/label
            with socket.socket() as reserver:
                reserver.bind(('127.0.0.1', 0))
                port = reserver.getsockname()[1]
            config = dict(nonce=uuid4().hex, library=str(args.library.resolve()), kernel=library_hash,
                          capture_kernel=original_hash, case_root=str(args.dataset.resolve()),
                          case_directory=str((args.dataset/key).resolve()), port=port,
                          repeats=args.warmup+args.repeat, output=str(run_dir.resolve()), deadline_sec=180)
            cfg = config_dir/(label+'.json')
            write(cfg,config)
            write(args.output/'state.json',dict(stage='replay',key=key,complete=len(result)))
            print('replay',key,flush=True)
            with (config_dir/(label+'.log')).open('w') as log:
                subprocess.run([sys.executable,'-u',str(repo/'replay.py')],
                               env=dict(os.environ,FRESH_REPLAY_CONFIG=str(cfg.resolve())),
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            assert (run_dir/'complete.json').is_file()
            ranks = [json.loads((run_dir/f'rank{rank}.json').read_bytes()) for rank in range(8)]
            values = [[row['ms'] for row in r['checks'][args.warmup:]] for r in ranks]
            assert all(len(v)==args.repeat for v in values)
            result[key] = dict(library_sha256=library_hash, median_max_rank_ms=statistics.median(map(max,zip(*values))),
                               rank_ms=[statistics.median(r) for r in values], ranks=ranks,
                               warmup=args.warmup, measured=args.repeat)
            write(report_path,result)
    write(args.output/'state.json',dict(stage='complete',complete=len(result)))


if __name__ == '__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--index',type=Path,required=True)
    p.add_argument('--library',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--groups',nargs='*')
    p.add_argument('--warmup',type=int,default=8)
    p.add_argument('--repeat',type=int,default=16)
    args = p.parse_args()
    if args.warmup<0 or args.repeat<1:
        p.error('require warmup >= 0 and repeat >= 1')
    run(args)
