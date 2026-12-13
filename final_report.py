"""Audit and report schema-3 experiments without retraining or changing raw data.

Accept a run, a directory of seed shards, or the whole output/final tree.
Incomplete runs are listed but excluded. Compatible shards are paired by raw
user ID and seed; different cohorts or protocols are never pooled.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .benchmark_data import matrix_hash
from .kt2_experiments import terciles
from .paired_statistics import align_user_metrics, paired_bootstrap

CONDITION = ('suite', 'population', 'model', 'noise_type', 'noise', 'history',
             'outer', 'initialization', 'mixture_seed', 'folds', 'floor', 'grid', 'sampling')
METRICS = ('ndcg', 'recall', 'auroc', 'ap', 'error_auroc', 'error_ap',
           'weighting_error_auroc', 'weighting_error_ap', 'prevalence',
           'train_seconds', 'inference_seconds')


def read_csv(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def checksum(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def key(row):
    return tuple(row.get(field, '') for field in CONDITION)


def selected(row, **conditions):
    return all(str(row.get(field, '')) == str(value) for field, value in conditions.items())


def load_runs(root):
    manifests = [root / 'manifest.json'] if (root / 'manifest.json').exists() else sorted(root.rglob('manifest.json'))
    cohorts, inventory = {}, []
    for path in manifests:
        manifest = json.loads(path.read_text(encoding='utf-8'))
        if manifest.get('schema') != 3:
            continue
        entry = {'directory': str(path.parent.resolve()), 'status': manifest.get('status'),
                 'runs': manifest.get('completed_runs', 0), 'included': False,
                 'reason': manifest.get('stop_reason', '')}
        inventory.append(entry)
        if manifest.get('status') != 'complete':
            continue
        args = {k: v for k, v in manifest['args'].items() if k not in {'data', 'output', 'seeds'}}
        signature = json.dumps([manifest['dataset_key'], manifest['matrix_sha256'],
                                manifest['raw_user_ids'], manifest['raw_item_ids'],
                                manifest['source_files'], manifest['protocol'], args], sort_keys=True)
        cohort_id = f"{manifest['dataset_key']}-{'subset' if manifest['subset'] else 'full'}-{hashlib.sha256(signature.encode()).hexdigest()[:8]}"
        cohort = cohorts.setdefault(cohort_id, {'manifest': manifest, 'rows': [], 'seeds': set(),
                                               'directories': [], 'users': {}})
        seeds = set(map(int, manifest['args']['seeds']))
        if cohort['seeds'] & seeds:
            raise ValueError(f'Duplicate seed shards for {cohort_id}: {path}')
        rows = read_csv(path.parent / 'metrics.csv')
        if not rows or len(rows) != manifest['completed_runs']:
            raise ValueError(f'Completed-run count mismatch: {path}')
        observed = set()
        recovered_groups = {}
        for row in rows:
            seed = int(row['seed'])
            identity = (seed, key(row))
            if identity in observed:
                raise ValueError(f'Duplicate experimental condition: {path} {identity}')
            observed.add(identity)
            if seed not in seeds or row['dataset'] != manifest['dataset_key']:
                raise ValueError(f'Row does not match manifest: {path}')
            user_path = (path.parent / row['user_metrics']).resolve()
            if not user_path.is_relative_to(path.parent.resolve()):
                raise ValueError(f'User metric path outside run: {user_path}')
            with np.load(user_path, allow_pickle=False) as saved:
                arrays = {name: saved[name].copy() for name in saved.files}
            ids = arrays['user_ids']
            if ids.ndim != 1 or len(np.unique(ids)) != len(ids) or len(ids) != int(row['users']):
                raise ValueError(f'Invalid user IDs/count: {user_path}')
            if not np.isin(ids, manifest['raw_user_ids']).all():
                raise ValueError(f'Unknown raw user ID: {user_path}')
            # Early schema-3 runs saved degrees but not memberships. Recover
            # them from the immutable clean splits, never from noisy inputs.
            if not {'popularity_group', 'history_group'} <= arrays.keys():
                group_key = (seed, tuple(ids))
                if group_key not in recovered_groups:
                    split_dir = path.parent / f'split_{seed}'
                    train, test = [sp.load_npz(split_dir / f'{part}.npz') for part in ('train', 'test')]
                    for part, matrix in [('train', train), ('test', test)]:
                        if matrix_hash(matrix) != manifest['splits'][str(seed)][part]:
                            raise ValueError(f'Saved split hash mismatch: {split_dir}/{part}')
                    lookup = {raw: index for index, raw in enumerate(manifest['raw_user_ids'])}
                    indices = [lookup[int(raw)] for raw in ids]
                    train, test = train[indices], test[indices]
                    degree = np.asarray(train.sum(1)).ravel()
                    if not np.array_equal(degree, arrays['train_degree']):
                        raise ValueError(f'Saved train degrees disagree with split: {user_path}')
                    recovered_groups[group_key] = {
                        'history_group': terciles(degree),
                        'popularity_group': np.asarray(test @ terciles(np.asarray(train.sum(0)).ravel())).ravel().astype(int)}
                arrays.update(recovered_groups[group_key])
                entry['groups_reconstructed_from_clean_splits'] = True
            for metric in ('ndcg', 'recall', 'train_degree', 'popularity_group', 'history_group'):
                values = arrays[metric]
                if values.shape != ids.shape or not np.isfinite(values).all():
                    raise ValueError(f'Invalid {metric}: {user_path}')
                if metric in ('ndcg', 'recall') and (np.any((values < 0) | (values > 1)) or
                        not np.isclose(values.mean(), float(row[metric]), atol=1e-10, rtol=1e-8)):
                    raise ValueError(f'Aggregate/user {metric} mismatch: {user_path}')
            row['_users'] = arrays
            cohort['rows'].append(row)
        for condition in {key(row) for row in rows}:
            if {int(row['seed']) for row in rows if key(row) == condition} != seeds:
                raise ValueError(f'Missing seeds for a completed condition: {path} {condition}')
        # A shard is comparable only if it has the same experimental cells.
        conditions = {key(row) for row in rows}
        if 'conditions' in cohort and cohort['conditions'] != conditions:
            raise ValueError(f'Shard conditions differ: {path}')
        cohort['conditions'] = conditions
        cohort['seeds'].update(seeds)
        cohort['directories'].append(path.parent)
        entry.update(included=True, cohort=cohort_id, metrics_sha256=checksum(path.parent / 'metrics.csv'),
                     manifest_sha256=checksum(path))
    if not cohorts:
        raise ValueError(f'No complete schema-3 runs under {root}')
    return cohorts, inventory


def summarize(rows, dimensions=CONDITION, metrics=METRICS):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row.get(field, '') for field in dimensions)].append(row)
    result = []
    for identity, values in sorted(buckets.items()):
        record = dict(zip(dimensions, identity))
        record['n_seeds'] = len({row['seed'] for row in values})
        for metric in metrics:
            numbers = [float(row[metric]) for row in values if row.get(metric, '') not in ('', None)]
            record[metric + '_mean'] = float(np.mean(numbers)) if numbers else ''
            record[metric + '_sd'] = float(np.std(numbers, ddof=1)) if len(numbers) > 1 else ''
        result.append(record)
    return result


def paired_contrasts(rows, samples=2000):
    """Predeclared comparisons; positive delta always favors the first variant.

    Noise sensitivity is a four-run paired contrast, not a subtraction of two
    independently estimated intervals. The same user is aligned in all runs.
    """
    cells = defaultdict(dict)
    for row in rows:
        cells[key(row)][int(row['seed'])] = row
    results, per_seed = [], []

    def compare(left_key, right_key, name, *, clean_keys=None, groups=('all',)):
        if right_key not in cells:
            return
        sets = [cells[left_key], cells[right_key]]
        if clean_keys:
            if any(k not in cells for k in clean_keys):
                return
            sets.extend(cells[k] for k in clean_keys)
        seeds = sorted(sets[0])
        if any(set(runs) != set(seeds) for runs in sets):
            raise ValueError(f'Unpaired seeds in {name}')
        differences, memberships, ids_reference = [], [], None
        for seed in seeds:
            left, right = [runs[seed]['_users'] for runs in sets[:2]]
            ids, delta = align_user_metrics(left, right)
            if ids_reference is not None and not np.array_equal(ids_reference, ids):
                raise ValueError(f'User cohort changes across seeds: {name}')
            ids_reference = ids
            order = np.argsort(left['user_ids'])
            for runs in sets[1:]:
                other = runs[seed]['_users']
                other_order = np.argsort(other['user_ids'])
                for field in ('train_degree', 'popularity_group', 'history_group'):
                    if not np.array_equal(left[field][order], other[field][other_order]):
                        raise ValueError(f'Group assignment changes within paired split: {name}')
            if clean_keys:
                clean_ids, clean_delta = align_user_metrics(sets[2][seed]['_users'], sets[3][seed]['_users'])
                if not np.array_equal(ids, clean_ids):
                    raise ValueError(f'Clean/noisy cohorts differ: {name}')
                delta -= clean_delta
            differences.append(delta)
            memberships.append({field: left[field][order] for field in
                                ('popularity_group', 'history_group', 'train_degree')})
        meta = {**dict(zip(CONDITION, left_key)), 'comparison': name,
                'reference': dict(zip(CONDITION, right_key))['model'], 'metric': 'ndcg',
                'contrast': 'difference_in_differences' if clean_keys else 'difference'}
        differences = np.stack(differences)
        for group in groups:
            masks = np.ones_like(differences, dtype=bool)
            if group == 'low_popularity':
                masks = np.stack([m['popularity_group'] == 0 for m in memberships])
            elif group.startswith('natural_'):
                band = int(group[-1])
                masks = np.stack([np.digitize(m['train_degree'], [5, 10, 20], right=True) == band for m in memberships])
            if np.any(masks.sum(1) == 0):
                results.append({**meta, 'group': group, 'status': 'empty group in at least one split'})
                continue
            estimate = paired_bootstrap(differences, masks=masks, samples=samples)
            results.append({**meta, 'group': group, 'status': 'ok', **estimate,
                            'min_group_users': int(masks.sum(1).min()), 'max_group_users': int(masks.sum(1).max())})
            for i, seed in enumerate(seeds):
                per_seed.append({**meta, 'group': group, 'seed': seed,
                                 'delta': float(differences[i, masks[i]].mean()), 'users': int(masks[i].sum())})

    for current in sorted(cells):
        row = dict(zip(CONDITION, current))
        def changed(**updates):
            return key({**row, **updates})
        suite, model = row['suite'], row['model']
        if suite == 'robustness' and model != 'unit' and float(row['noise']) in (0., .1, .2):
            # Zero noise is duplicated for the two noise types; count it once.
            if row['noise_type'] == 'noisy_0' and float(row['noise']) == 0:
                continue
            reference = changed(model='unit')
            if reference not in cells and model == 'MultVAE':
                # The separately declared neural-only protocol has its own
                # paired baseline comparison; never borrow unit from a run
                # with a different tuning budget or suite selection.
                reference = changed(model='LightFM')
                compare(current, reference, 'MultVAE - LightFM')
                if float(row['noise']) > 0:
                    compare(current, reference, 'noise change: MultVAE - LightFM',
                            clean_keys=(changed(noise='0.0'), changed(model='LightFM', noise='0.0')))
                continue
            compare(current, reference, f'{model} - unit', groups=('all', 'low_popularity'))
            if float(row['noise']) > 0:
                compare(current, reference, f'noise change: {model} - unit',
                        clean_keys=(changed(noise='0.0'), changed(model='unit', noise='0.0')))
            if model in ('student', 'cauchy'):
                compare(current, changed(model='gaussian'), f'{model} - gaussian')
        elif suite == 'floor' and model == 'gaussian':
            compare(current, changed(floor='1.0', model='unit'), 'gaussian floor - unit', groups=('all', 'low_popularity'))
            if float(row['floor']) != .02:
                compare(current, changed(floor='0.02'), 'floor - 0.02', groups=('all', 'low_popularity'))
        elif suite == 'sampling' and row['sampling'] == 'uniform':
            compare(current, changed(sampling='legacy'), 'uniform - legacy')
        elif suite == 'alpha' and row['grid'] == 'expanded':
            compare(current, changed(grid='original'), 'expanded alpha - original')
        elif suite == 'crossfit' and row['folds'] == '3':
            compare(current, changed(folds='0'), 'crossfit - training errors')
        elif suite in ('hybrid', 'natural'):
            references = {'Hybrid unit': ['CF unit', 'Shuffled genres unit', 'CF matched dimension unit'],
                          'Hybrid weights': ['CF weights', 'Hybrid unit', 'Shuffled genres', 'CF matched dimension'],
                          'CF weights': ['CF unit'], 'LightFM genres': ['LightFM CF']}
            for reference in references.get(model, []):
                groups = ('all', 'natural_0', 'natural_1', 'natural_2', 'natural_3') if suite == 'natural' else ('all',)
                compare(current, changed(model=reference), f'{model} - {reference}', groups=groups)
    return results, per_seed


def noise_changes(rows):
    robust = [row for row in rows if row['suite'] == 'robustness']
    clean = {(r['seed'], r['model'], r['noise_type']): r for r in robust if float(r['noise']) == 0}
    result = []
    for row in robust:
        baseline = clean.get((row['seed'], row['model'], row['noise_type']))
        if baseline is None or float(row['noise']) == 0:
            continue
        result.append({**{k: row.get(k, '') for k in CONDITION}, 'seed': row['seed'],
                       'clean_ndcg': float(baseline['ndcg']), 'noisy_ndcg': float(row['ndcg']),
                       'change_ndcg': float(row['ndcg']) - float(baseline['ndcg'])})
    return result


def sampling_summary(directories):
    rows = [row for directory in directories for row in read_csv(directory / 'noise_counts.csv')]
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row['seed'], row['sampling'])].append(row)
    result = []
    for (seed, sampling), values in sorted(buckets.items()):
        values.sort(key=lambda row: int(row['user']))
        observed = np.array([float(row['added']) for row in values])
        expected = np.array([float(row['uniform_expected']) for row in values])
        residual = observed - expected
        corr = float(np.corrcoef(np.arange(len(values)), residual)[0, 1]) if len(values) > 1 and residual.std() > 0 else 0.
        result.append({'seed': seed, 'sampling': sampling, 'added_total': int(observed.sum()),
                       'users': len(values), 'users_without_additions': int((observed == 0).sum()),
                       'residual_rmse': float(np.sqrt(np.mean(residual**2))),
                       'raw_id_rank_residual_correlation': corr})
    return result, rows


def table(rows, fields):
    def format_value(value):
        if isinstance(value, float):
            return f'{value:.5f}'
        return str(value)
    head = ''.join(f'<th>{html.escape(field)}</th>' for field in fields)
    body = ''.join('<tr>' + ''.join(f'<td>{html.escape(format_value(row.get(field, "")))}</td>' for field in fields) + '</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def figures(destination, summary, changes, counts):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    paths = []
    def save(fig, name):
        fig.tight_layout()
        png, pdf = destination / f'{name}.png', destination / f'{name}.pdf'
        previous = png.read_bytes() if png.exists() else None
        fig.savefig(png, dpi=150)
        # Preserve audited PDFs when only a new protocol was added elsewhere;
        # Matplotlib otherwise changes their creation timestamps on every build.
        if not pdf.exists() or previous != png.read_bytes():
            fig.savefig(pdf)
        plt.close(fig)
        paths.append(f'{name}.png')
    floors = [r for r in summary if r['suite'] == 'floor' and r['model'] == 'gaussian']
    # Group metrics are summarized separately and never pooled across conditions.
    group_rows = read_csv(destination / 'group_summary.csv')
    if floors:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for level in sorted({r['noise'] for r in floors}):
            for ax, label, values in [(axes[0], 'All users', floors), (axes[1], 'Low target popularity',
                [r for r in group_rows if r['suite'] == 'floor' and r['model'] == 'gaussian' and r['axis'] == 'popularity' and r['group'] == '0'])]:
                series = sorted([r for r in values if r['noise'] == level], key=lambda r: float(r['floor']))
                if series:
                    ax.plot([float(r['floor']) for r in series], [float(r['ndcg_mean']) for r in series], 'o-', label=f'Noisy 1: {float(level):.0%}')
                ax.set(xlabel='Minimum posterior weight', ylabel='Mean NDCG@20', title=label)
                ax.grid(alpha=.2)
                ax.legend(fontsize=8)
        fig.suptitle('Weight-floor diagnostic; means across seeds (no confidence bands)')
        save(fig, 'weight_floor')
    if changes:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        present = {row['model'] for row in changes}
        models = [model for model in ('unit', 'gaussian', 'student', 'cauchy') if model in present]
        if not models:
            models = sorted(present)
        for ax, noise_type in zip(axes, ('noisy_1', 'noisy_0')):
            for model in models:
                series = [r for r in changes if r['model'] == model and r['noise_type'] == noise_type and float(r['noise']) == .1]
                if series:
                    series.sort(key=lambda r: int(r['seed']))
                    ax.plot([int(r['seed']) for r in series], [r['change_ndcg'] for r in series], 'o-', label=model)
            ax.axhline(0, color='gray', linestyle='--')
            ax.set(xlabel='Split seed', ylabel='NDCG(noisy) - NDCG(clean)', title=f'{noise_type}: 10%')
            if ax.lines and ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8)
            ax.grid(alpha=.2)
        save(fig, 'noise_change')
    if counts:
        fig, ax = plt.subplots(figsize=(10, 4))
        seed = min(int(r['seed']) for r in counts)
        for sampling in ('legacy', 'uniform'):
            series = sorted([r for r in counts if int(r['seed']) == seed and r['sampling'] == sampling], key=lambda r: int(r['user']))
            if series:
                ax.plot([int(r['user']) for r in series], [float(r['added'])-float(r['uniform_expected']) for r in series], '.', alpha=.6, label=sampling)
        ax.axhline(0, color='gray', linestyle='--')
        ax.set(xlabel='Raw user ID', ylabel='Added count - uniform expectation', title=f'Noise sampling diagnostic, split {seed}')
        ax.legend()
        save(fig, 'noise_sampling')
    return paths


def build_report(root, output=None, samples=2000):
    if samples < 1:
        raise ValueError('bootstrap samples must be positive')
    cohorts, inventory = load_runs(root)
    output = output or root / 'report'
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'run_inventory.csv', inventory)
    coverage = []
    for name, cohort in sorted(cohorts.items()):
        manifest = cohort['manifest']
        coverage.append(dict(protocol=name, dataset=manifest['dataset'],
            scope='SUBSET' if manifest['subset'] else 'FULL ELIGIBLE COHORT',
            source_shape=' × '.join(map(str, manifest['shape'])), seeds=','.join(map(str, sorted(cohort['seeds']))),
            populations=', '.join(sorted({r['population'] for r in cohort['rows']})),
            evaluated_users=f"{min(int(r['users']) for r in cohort['rows'])}–{max(int(r['users']) for r in cohort['rows'])}",
            suites=', '.join(sorted({r['suite'] for r in cohort['rows']})),
            models=', '.join(sorted({r['model'] for r in cohort['rows']})), evaluations=len(cohort['rows'])))
    write_csv(output / 'coverage.csv', coverage)
    sections = ['<h2>Завершённые проверки по отдельным протоколам</h2>' + table(coverage,
                ['protocol', 'dataset', 'scope', 'source_shape', 'populations', 'evaluated_users', 'seeds', 'suites', 'models', 'evaluations'])]
    excluded = [r for r in inventory if not r['included']]
    if excluded:
        sections.append('<h3>Незавершённые прогоны — исключены из анализа</h3>' +
                        table(excluded, ['directory', 'status', 'runs', 'reason']))
    plan_path = root / 'full_run_plan.json'
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        sections.append('<h2>Ограничения полных прогонов</h2>' +
                        table(plan['deferred'], ['dataset', 'checks', 'status', 'reason']) +
                        '<p>Память, замеры validation и точные команды: '
                        '<a href="../full_run_protocol.md">full_run_protocol.md</a>. '
                        'Оценки времени и памяти не являются выполненными экспериментами.</p>')
    for name, cohort in sorted(cohorts.items()):
        print(f'Analyzing {name}: {len(cohort["rows"])} runs, {len(cohort["seeds"])} seeds', flush=True)
        dest = output / name
        dest.mkdir(exist_ok=True)
        rows, manifest = cohort['rows'], cohort['manifest']
        summary = summarize(rows)
        write_csv(dest / 'summary.csv', summary)
        configurations = [{field: row.get(field, '') for field in
                           ('suite', 'seed', 'model', 'grid', 'lambda', 'alpha', 'rank')}
                          for row in rows if row.get('noise') == '0.0' and
                          (row['suite'] == 'alpha' or (row['suite'] == 'robustness' and
                           row['noise_type'] == 'noisy_1')) and row.get('alpha')]
        write_csv(dest / 'selected_hyperparameters.csv', configurations)
        baseline_trials = defaultdict(list)
        for directory in cohort['directories']:
            for trial in read_csv(directory / 'tuning.csv'):
                if trial.get('variant') in ('EASE', 'SVD_AE', 'MultVAE', 'LightFM'):
                    baseline_trials[(trial['seed'], trial['variant'])].append(trial)
        write_csv(dest / 'selected_baselines.csv', [
            {'seed': seed, 'model': model, 'config': best['config'],
             'validation_ndcg': best['ndcg'], 'selection': 'first clean-validation maximum'}
            for (seed, model), trials in sorted(baseline_trials.items())
            for best in [max(trials, key=lambda trial: float(trial['ndcg']))]])
        groups = [row for directory in cohort['directories'] for row in read_csv(directory / 'groups.csv')]
        group_summary = summarize(groups, CONDITION + ('axis', 'group'), ('ndcg', 'recall', 'users'))
        write_csv(dest / 'group_summary.csv', group_summary)
        diagnostics = [row for directory in cohort['directories'] for row in read_csv(directory / 'diagnostics.csv')]
        write_csv(dest / 'weight_diagnostics.csv', summarize(diagnostics, CONDITION + ('axis', 'group', 'added'),
                  ('mean_weight', 'low_weight_fraction', 'mean_error', 'count')))
        contrasts, seed_deltas = paired_contrasts(rows, samples)
        write_csv(dest / 'paired_intervals.csv', contrasts)
        write_csv(dest / 'paired_seed_deltas.csv', seed_deltas)
        changes = noise_changes(rows)
        write_csv(dest / 'noise_changes.csv', changes)
        sampling, counts = sampling_summary(cohort['directories'])
        write_csv(dest / 'sampling_diagnostics.csv', sampling)
        image_paths = figures(dest, summary, changes, counts)
        caption = f'{manifest["dataset"]}: {manifest["shape"][0]} пользователей, {manifest["shape"][1]} объектов; {len(cohort["seeds"])} seed; {len(rows)} запусков'
        sections.append(f'<h2>{html.escape(caption)}</h2><p>{"Подвыборка; каталог ограничен популярностью до разбиения." if manifest["subset"] else "Полная допустимая когорта; без ограничения каталога по популярности."}</p>')
        sections.append('<p>Источники: ' + ', '.join(html.escape(str(d)) for d in cohort['directories']) + '</p>')
        populations = [{'population': population,
                        'evaluated_users': ', '.join(map(str, sorted({int(r['users']) for r in rows if r['population'] == population})))}
                       for population in sorted({r['population'] for r in rows})]
        sections.append('<p>Размер выше относится к исходной допустимой когорте этого протокола. '
                        'Искусственно короткие истории (eligible22) используют только пользователей '
                        'с ≥22 исходными событиями; это отдельная population.</p>' +
                        table(populations, ['population', 'evaluated_users']))
        protocol_args = {k: v for k, v in manifest['args'].items()
                         if k not in ('data', 'output', 'seeds', 'max_users', 'max_items')}
        sections.append('<details><summary>Параметры этого протокола</summary><pre>' +
                        html.escape(json.dumps(protocol_args, ensure_ascii=False, indent=2)) + '</pre></details>')
        files = sorted(dest.glob('*.csv'))
        sections.append('<p>' + ' · '.join(f'<a href="{name}/{p.name}">{p.name}</a>' for p in files) + '</p>')
        robust = [r for r in summary if r['suite'] == 'robustness' and r['noise_type'] == 'noisy_1' and float(r['noise']) in (0., .1, .2)]
        at_ten = {r['model']: r for r in robust if r['noise'] == '0.1'}
        if {'unit', 'gaussian'} <= at_ten.keys():
            unit, gaussian = (float(at_ten[model]['ndcg_mean']) for model in ('unit', 'gaussian'))
            comparison = next((r for r in contrasts if r['suite'] == 'robustness' and
                r['model'] == 'gaussian' and r['noise_type'] == 'noisy_1' and
                r['noise'] == '0.1' and r['group'] == 'all' and
                r['contrast'] == 'difference'), None)
            interval = (f" Парный 95% интервал Gaussian − unit: [{float(comparison['ci_low']):.4f}, "
                        f"{float(comparison['ci_high']):.4f}].") if comparison else ''
            sections.append(f'<p><b>Основной результат при 10% Noisy 1:</b> Gaussian {gaussian:.4f}, '
                            f'unit {unit:.4f} NDCG@20.{interval} '
                            'Эта разность включает преимущество на чистом запуске; отдельный '
                            'четырёхзапусковый контраст ниже проверяет именно устойчивость к шуму.</p>')
        sections.append('<h3>Ранжирование и внешние ориентиры</h3>' + table(robust, ['model', 'noise', 'n_seeds', 'ndcg_mean', 'recall_mean', 'train_seconds_mean', 'inference_seconds_mean']))
        primary = [r for r in contrasts if r['suite'] == 'robustness' and r['model'] in ('gaussian', 'student', 'cauchy') and r['noise_type'] == 'noisy_1' and r['noise'] == '0.1' and r['group'] == 'all']
        sections.append('<h3>Парные эффекты и устойчивость относительно чистого запуска</h3>' + table(primary, ['comparison', 'contrast', 'delta', 'ci_low', 'ci_high', 'n_seeds']))
        external = [r for r in contrasts if r['suite'] == 'robustness' and
                    r['model'] in ('EASE', 'SVD_AE', 'MultVAE', 'LightFM') and
                    r['noise_type'] == 'noisy_1' and r['group'] == 'all']
        if external:
            sections.append('<h3>Парные сравнения внешних моделей в этом протоколе</h3>' +
                            table(external, ['comparison', 'noise', 'contrast', 'delta', 'ci_low', 'ci_high', 'n_seeds']))
        detection = [r for r in robust if r['noise'] == '0.1' and r['model'] in ('unit', 'trim', 'gaussian', 'student', 'cauchy')]
        sections.append('<h3>Детекция: 1 − w, конечная ошибка e, ошибка при назначении весов</h3>' + table(detection, ['model', 'auroc_mean', 'ap_mean', 'error_auroc_mean', 'error_ap_mean', 'weighting_error_auroc_mean', 'weighting_error_ap_mean', 'prevalence_mean']))
        sections.append('<p>AUROC/AP относятся только к искусственным добавлениям. Разные ошибки сохранены отдельно, поскольку последнее обновление декодера меняет e после назначения w.</p>')
        for suite, title in [('alpha', 'Расширение сетки α'), ('floor', 'Минимальный вес и редкие объекты'), ('sampling', 'Равномерный отбор без возвращения'), ('hybrid', 'Жанры, размерность и искусственно короткие истории'), ('natural', 'Естественная длина истории'), ('crossfit', 'Ошибки исключённых событий')]:
            items = [r for r in contrasts if r['suite'] == suite]
            if items:
                sections.append(f'<details><summary>{title}</summary>' + table(items, ['model', 'comparison', 'noise', 'history', 'floor', 'group', 'delta', 'ci_low', 'ci_high', 'status']) + '</details>')
        stability = [r for r in summary if r['suite'] == 'stability']
        if stability:
            sections.append('<details><summary>Инициализация и внешние итерации</summary>' + table(stability, ['model', 'outer', 'initialization', 'mixture_seed', 'ndcg_mean', 'ndcg_sd']) + '</details>')
        sections.extend(f'<img src="{name}/{path}" alt="{html.escape(path)}">' for path in image_paths)
        if sampling:
            sections.append('<details><summary>Число добавлений по пользователям</summary>' + table(sampling, list(sampling[0])) + '</details>')
    methodology = '''<h1>RecSys: анализ сохранённых экспериментов</h1>
<p>Отчёт построен без нового обучения. Завершённые прогоны проверены по числу строк,
уникальности условий и raw ID, совпадению средних пользовательских метрик с CSV.
Подвыборки, полный каталог и различные протоколы анализируются отдельно.</p>
<h2>Системная зависимость /proc и воспроизводимость</h2>
<p><code>/proc</code> — виртуальная файловая система Linux, которую предоставляет ядро
на машине запуска. Она находится вне репозитория и не указана в его
<code>.gitignore</code>; копировать её в проект не требуется.</p>
<p>Перед обучением <code>experiment_resources.py</code> читает
<code>MemAvailable</code> из <code>/proc/meminfo</code> (KiB переводятся в байты)
и путь cgroup процесса из <code>/proc/self/cgroup</code>. Для читаемых ограничений
cgroup v2 проверяются <code>/sys/fs/cgroup/.../memory.max</code> и
<code>memory.current</code>, включая родительские группы. Доступная память — минимум
из MemAvailable и оставшихся бюджетов cgroup; swap не учитывается.
EASE допускается, если оценка <code>6 × I² × 8 + 1 GiB</code> не превышает
75% доступной памяти. Иначе запуск завершается до выделения матриц.</p>
<p>Для повторного обучения нужен Linux с доступными для чтения указанными файлами
<code>/proc</code>; в контейнере также нужны видимые ограничения cgroup v2.
Автоматического обхода отсутствующего <code>/proc</code> в текущем коде нет.
Замер доступной памяти сохраняется в <code>manifest.json</code>, поле
<code>resources</code>; исходные проверки также сохранены в
<code>extension/preflight.json</code>. На другой машине объём свободной памяти
и решение о допуске EASE могут отличаться. Эти значения используются для контроля
ресурсов, а не для выбора seed, разбиений, шума или гиперпараметров.
Пересборка этого отчёта из сохранённых результатов не читает <code>/proc</code>.
Пиковый RSS измеряется отдельно через <code>resource.getrusage</code>
и <code>/usr/bin/time</code>.</p>
<h2>Обозначения и протокол</h2><p>u — пользователь; i — объект; R — исходная бинарная матрица;
R̃ — train после зашумления; P — фиксированная проекция; fᵢ — жанровые признаки;
hᵤ — средний жанровый профиль; zᵤ∖ᵢ — признаки без целевого события; βᵢ — коэффициенты декодера;
λ — Ridge-регуляризация; α — вес ненаблюдаемых пар; eᵤᵢ = (1 − r̂ᵤᵢ)²;
xᵤᵢ = log(eᵤᵢ + 10⁻⁸); cᵤᵢ — скрытый индекс компоненты смеси;
πₖ — доля компоненты; θₖ — её параметры; ν — число степеней свободы Student-t;
wᵤᵢ = max(w_min, Pr(cᵤᵢ = signal | xᵤᵢ)); ρ — число добавлений/удалений,
делённое на исходное число train-событий. Меньшая ошибка как признак signal — гипотеза.</p>
<p>Разбиение предшествует шуму; параметры выбираются по чистому validation NDCG@20;
кандидаты исключают original train ∪ noisy train. Yelp2018 — LightGCN benchmark,
его исходные train/test объединены и разбиты заново. Last.fm — бинаризованные прослушивания,
без пользовательских тегов. Независимые жанры доступны только для MovieLens.</p>
<p>Интервалы: парный crossed bootstrap по seed и raw user ID (95%, percentile).
Один набор выбранных пользователей применяется ко всем выбранным seed реплики.
Группы определены по исходному train; natural_0/1/2/3: ≤5 / 6–10 / 11–20 / &gt;20 событий.
Это исследовательские интервалы без поправки на множественные сравнения.
Положительная разность означает преимущество первого варианта.
Для устойчивости: [M(noisy) − M(clean)] − [unit(noisy) − unit(clean)];
положительное значение означает меньшее падение. Сравнение разных floor — диагностика,
а не выбор оптимального порога по test. Floor=1 использует параметры Gaussian,
поэтому не обязан совпадать с отдельно настроенным unit.</p>
<p>Natural-группы обучены в общей когорте; это не новые пользователи.
Покрытие полных когорт указано отдельно для каждого сохранённого протокола ниже.
Ни min–max, ни SD не названы доверительным интервалом. Перенос весов на другие
архитектуры и временная генерализация не проверены. Исторический pilot_v2 использовал
старый генератор шума и другую сетку α: его нельзя объединять с новыми результатами.</p>'''
    document = '''<!doctype html><html lang="ru"><meta charset="utf-8"><title>RecSys — итоговый анализ</title>
<style>body{max-width:1200px;margin:40px auto;padding:0 24px;font:16px/1.55 system-ui;color:#182635}h1,h2,h3{line-height:1.25}h2{margin-top:48px}table{border-collapse:collapse;font-size:13px}th,td{padding:7px 10px;border-bottom:1px solid #dbe2ea;text-align:left}th{background:#eef3f8}.scroll{overflow:auto}img{max-width:100%;margin:20px 0}details{margin:18px 0}summary{cursor:pointer;font-weight:600}a{color:#165ba3}@media print{details{display:block}body{margin:0}table{font-size:10px}}</style>'''
    document += methodology + f'<p>Bootstrap replicates: {samples}; RNG seed: 1729. <a href="run_inventory.csv">Аудит всех найденных запусков</a>.</p>'
    document += ''.join(sections) + '</html>'
    (output / 'index.html').write_text(document, encoding='utf-8')
    print(f'Saved report: {output / "index.html"}', flush=True)
    return output / 'index.html'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--bootstrap-samples', type=int, default=2000)
    args = parser.parse_args()
    build_report(args.input, args.output, args.bootstrap_samples)
