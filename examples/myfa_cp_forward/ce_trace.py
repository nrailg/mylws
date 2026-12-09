"""Measure incoming P2P copy overlap using the sender and receiver Kineto traces."""

import argparse
import gzip
import json
from pathlib import Path


def summarize(directory, method):
    traces = []
    for rank in range(2):
        with gzip.open(directory / f'{method}-rank{rank}.json.gz', 'rt') as f:
            traces.append(json.load(f))
    for rank, receiver in enumerate(traces):
        sender = traces[1 - rank]
        # Chrome trace ts and dur are in microseconds, baseTimeNanoseconds is in ns.
        offset = (sender['baseTimeNanoseconds'] - receiver['baseTimeNanoseconds']) / 1000
        kernels = [
            (e['ts'], e['ts'] + e['dur'])
            for e in receiver['traceEvents']
            if e.get('cat') == 'kernel' and e['name'] == 'attention_kernel'
        ]
        copies = [
            (e['ts'] + offset, e['ts'] + offset + e['dur'])
            for e in sender['traceEvents']
            if e.get('cat') == 'gpu_memcpy'
            and e['args'].get('toDevice') == rank
            and e['args'].get('fromDevice') == 1 - rank
        ]
        if not kernels or not copies:
            raise ValueError(
                f'missing attention kernel or incoming P2P copy for {method} rank {rank}'
            )
        # Each list is from one stream. Its own intervals are disjoint.
        transfer = sum(end - start for start, end in copies)
        overlap = sum(max(0, min(b, d) - max(a, c)) for a, b in copies for c, d in kernels)
        print(
            f'{method} rank={rank} incoming_us={transfer / len(kernels):.2f} '
            f'overlap_us={overlap / len(kernels):.2f} incoming_overlap={100 * overlap / transfer:.2f}%'
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    for method in ('ce_serial', 'ce_overlap'):
        summarize(args.directory, method)
