"""Audit the five bounded full-cohort protocols, including saved clean splits."""
import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from RecSys.data import split_interactions
from RecSys.data.benchmark import load_benchmark, matrix_hash
from RecSys.visualization.report import load_runs

EXPECTED = {'ml1m_controls': 645, 'ml1m_neural': 60,
            'lastfm_robustness': 240, 'lastfm_controls': 485, 'amazon_beauty_focused': 90}


def audit(root, data):
    cohorts, inventory = load_runs(root)
    sources, records = {}, []
    for name, count in EXPECTED.items():
        directory = root / name
        manifest = json.loads((directory / 'manifest.json').read_text())
        if manifest['status'] != 'complete' or manifest['completed_runs'] != count:
            raise ValueError(f'Incomplete bounded protocol: {name}')
        if manifest['subset'] or manifest['args']['max_users'] or manifest['args']['max_items']:
            raise ValueError(f'Unexpected dataset cap: {name}')
        if manifest['args']['seeds'] != [42, 43, 44, 45, 46]:
            raise ValueError(f'Incorrect five-seed protocol: {name}')
        dataset = manifest['dataset_key']
        if dataset not in sources:
            sources[dataset] = load_benchmark(data / dataset, dataset, with_timestamps=manifest["args"]["split"] == "temporal")
        source, _, mapping, *times = sources[dataset]
        for field in ('source_files', 'raw_user_ids', 'raw_item_ids', 'matrix_sha256'):
            if manifest[field] != mapping[field]:
                raise ValueError(f'Source provenance mismatch: {name}/{field}')
        for seed in manifest['args']['seeds']:
            split = {part: sp.load_npz(directory / f'split_{seed}' / f'{part}.npz')
                     for part in ('train', 'validation', 'test')}
            expected = split_interactions(source, seed=seed, timestamps=times[0] if times else None)
            for part, matrix in split.items():
                if matrix.shape != source.shape or matrix_hash(matrix) != manifest['splits'][str(seed)][part]:
                    raise ValueError(f'Clean split checksum/shape mismatch: {name}/{seed}/{part}')
                if not np.all(matrix.data == 1):
                    raise ValueError(f'Nonbinary clean split: {name}/{seed}/{part}')
                if (matrix != getattr(expected, part)).nnz:
                    raise ValueError(f'Incorrect global split: {name}/{seed}/{part}')
            train, val, test = [split[p] for p in ('train', 'validation', 'test')]
            if train.multiply(val).nnz or train.multiply(test).nnz or val.multiply(test).nnz:
                raise ValueError(f'Split overlap: {name}/{seed}')
            if matrix_hash(train + val + test) != mapping['matrix_sha256']:
                raise ValueError(f'Splits do not reconstruct full cohort: {name}/{seed}')
        records.append(dict(protocol=name, dataset=dataset, evaluations=count, seeds=5,
                            shape=manifest['shape'], full_source_and_splits_verified=True))
    if len(cohorts) != len(EXPECTED):
        raise ValueError('Unexpected complete protocol count; inspect cohort separation')
    return dict(status='passed', protocols=records, evaluations=sum(EXPECTED.values()),
                user_metrics='all aggregates, unique raw IDs and condition seed coverage checked by load_runs; paired groups checked during report generation',
                excluded=[r for r in inventory if not r['included']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.input, args.data)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f"Audited {result['evaluations']} evaluations in five full-cohort protocols")
