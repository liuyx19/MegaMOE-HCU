"""Match timings by observed eight-rank input/launch metadata."""
from argparse import ArgumentParser
from pathlib import Path
import collections
import json
import statistics


def load(path):
    return json.loads(path.read_bytes())


def stats(values):
    return dict(median=statistics.median(values), smallest=min(values), largest=max(values), samples=len(values)) if values else None


def signature(row):
    return tuple(row['depths']), tuple(row['prefixes']), row['tokens'], row['cap'], row['max_rows'], row['used'], row['raw_mode']


def compare(directory, replay_path):
    index = load(directory/'case-index.json')
    replayed = load(replay_path)
    out = {}
    for name, info in index.items():
        # Correlate by trial and invocation. Never pair divergent batching by ordinal alone.
        timing = collections.defaultdict(dict)
        for f in (directory/'timings').glob(name+'-t*-rank*.json'):
            for row in load(f):
                timing[(row['trial'],row['ordinal'],row['layer'])][row['rank']] = row
        samples = {}
        for entry in info['cases']:
            rows = entry['ranks']
            expected = {int(r['rank']):signature(r) for r in rows}
            matched = [runs for (_,_,layer),runs in timing.items()
                       if layer==rows[0]['layer'] and {r:signature(x) for r,x in runs.items()}==expected]
            actual = [max(x['event_ms'] for x in arm.values()) for arm in matched]
            replay = replayed.get(entry['key'])
            online = stats(actual)
            item = dict(key=entry['key'],layer=rows[0]['layer'],rank_tokens=[r['tokens'] for r in rows],
                        rank_padded=[r['padded'] for r in rows],rank_valid_routes=[sum(r['counts']) for r in rows],
                        depths=rows[0]['depths'],prefixes=rows[0]['prefixes'],raw_mode=rows[0]['raw_mode'],
                        service=online,
                        service_min_rank=stats([min(x['event_ms'] for x in arm.values()) for arm in matched]),
                        service_rank_spread=stats([max(x['event_ms'] for x in arm.values())-min(x['event_ms'] for x in arm.values()) for arm in matched]),
                        replay_ms=replay['median_max_rank_ms'] if replay else None,
                        scratch_layout=[r['memory']['layout'] for r in replay['ranks']] if replay else None,
                        correctness_pass=all(c['different_bytes']==c['device_error']==0 and c['counts_equal']
                                             for r in replay['ranks'] for c in r['checks']) if replay else None)
            item['delta_pct'] = 100*(item['replay_ms']/online['median']-1) if replay and online else None
            samples[entry['key']] = item
        sums = collections.defaultdict(float)
        for (trial,_,_), participants in timing.items():
            if len(participants)==8:
                sums[trial] += max(x['event_ms'] for x in participants.values())
        out[name] = dict(samples=samples, calls_rank0=info['service_call_count_rank0'],
                         service_megamoe_sum_ms=stats(list(sums.values())),
                         ttft_member_ms=[statistics.median(w[i]['ttft_ms'] for w in info['client'])
                                         for i in range(len(info['client'][0]))],
                         service_span_clock='GPU events on the production owner stream',
                         max_rank_statistic='max of eight local elapsed intervals, not absolute critical path')
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('capture',type=Path)
    parser.add_argument('replay_summary',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(compare(args.capture,args.replay_summary),indent=2))
