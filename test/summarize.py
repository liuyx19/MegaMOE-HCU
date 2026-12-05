"""Reduce an EP8 replay to paired complete-operator and fused-kernel timings."""
import json
from pathlib import Path
from statistics import median
import sys


CHECKS = {'different', 'error', 'stats', 'product', 'raw_shared_gate', 'gate',
          'activation', 'scale', 'down', 'input_quant_wrong', 'input_scale_wrong',
          'route_wrong', 'weight_wrong'}


def summarize(folder):
    run = json.loads((folder / 'run.json').read_bytes())
    ranks = [json.loads((folder / f'rank{rank}.json').read_bytes()) for rank in range(8)]
    candidates = list(run['candidates'])
    diagnostic = set(run.get('diagnostic_arms', []))
    assert [rank['rank'] for rank in ranks] == list(range(8))
    expected_samples = (len(candidates) + len(diagnostic) + 2) * (run['groups'] + 1)
    for rank in ranks:
        assert len(rank['samples']) == expected_samples
        assert not any(rank['base_checks'].values())
        for sample in rank['samples']:
            assert not any(sample.get(key, 0) for key in CHECKS), sample
            if sample['name'] in candidates and sample['group'] == 0:
                assert CHECKS <= sample.keys()
        for name in candidates:
            assert rank['identities'][name][0] == run['candidates'][name][1]
    groups = []
    for group in range(1, run['groups'] + 1):
        native = []
        complete_ms = {}
        kernel_ms = {}
        for index, sample in enumerate(ranks[0]['samples']):
            if sample['group'] != group:
                continue
            name = sample['name']
            peers = [rank['samples'][index] for rank in ranks]
            assert all(peer['group'] == group and peer['name'] == name for peer in peers)
            maximum = max(peer['ms'] for peer in peers)
            if name == 'P3':
                native.append(maximum)
            elif name not in diagnostic:
                assert name not in complete_ms
                complete_ms[name] = maximum
                kernel_ms[name] = max(peer['kernel_ms'] for peer in peers)
        assert len(native) == 2 and set(complete_ms) == set(candidates)
        groups.append(dict(group=group, native_a1_ms=native[0], native_a2_ms=native[1],
                           native_ms=sum(native) / 2, complete_ms=complete_ms, kernel_ms=kernel_ms))
    medians = dict(native_ms=median(group['native_ms'] for group in groups),
                   native_a1_a2_abs_delta_ms=median(abs(g['native_a1_ms'] - g['native_a2_ms']) for g in groups),
                   candidates={})
    for name in candidates:
        delta = [g['complete_ms'][name] - g['native_ms'] for g in groups]
        medians['candidates'][name] = dict(
            complete_ms=median(g['complete_ms'][name] for g in groups),
            fused_kernel_ms=median(g['kernel_ms'][name] for g in groups),
            paired_delta_ms=median(delta),
            faster_groups=sum(change < 0 for change in delta),
        )
    return dict(case=run['case'], group_count=run['groups'], bitwise_eight_ranks=True,
                medians=medians, samples=groups,
                resources={str(r['rank']): r['identities'] for r in ranks})


if __name__ == '__main__':
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
