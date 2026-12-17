"""Audit and report schema-3 experiments without retraining or changing raw data.

Accept a single run or a directory containing multiple runs.
Incomplete runs are listed but excluded. Compatible shards are paired by raw
user ID and seed; different cohorts or protocols are never pooled.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from ..data.benchmark import matrix_hash, sha256
from ..evaluation.metrics import terciles
from ..evaluation.statistics import align_user_metrics, paired_bootstrap
from ..evaluation.tables import read_csv, write_csv
from ..evaluation.tables import summarize as summarize_rows

CONDITION = ('suite', 'population', 'model', 'noise_type', 'noise', 'history',
             'outer', 'initialization', 'mixture_seed', 'folds', 'floor', 'grid', 'sampling')
METRICS = ('ndcg', 'recall', 'auroc', 'ap', 'error_auroc', 'error_ap',
           'weighting_error_auroc', 'weighting_error_ap', 'prevalence',
           'train_seconds', 'inference_seconds')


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
        entry = {'directory': str(path.parent), 'status': manifest.get('status'),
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
        raw_ids = np.asarray(manifest['raw_user_ids'])
        if len(np.unique(raw_ids)) != len(raw_ids):
            raise ValueError(f'Duplicate source users: {path}')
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
            if ids.ndim != 1 or len(ids) != int(row['users']):
                raise ValueError(f'Invalid user IDs/count: {user_path}')
            if np.array_equal(ids, raw_ids):
                arrays['user_ids'] = raw_ids
            elif len(np.unique(ids)) != len(ids) or not np.isin(ids, raw_ids).all():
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
                    indices = [lookup[raw] for raw in ids]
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
        entry.update(included=True, cohort=cohort_id, metrics_sha256=sha256(path.parent / 'metrics.csv'),
                     manifest_sha256=sha256(path))
    if not cohorts:
        raise ValueError(f'No complete schema-3 runs under {root}')
    return cohorts, inventory


def summarize(rows, dimensions=CONDITION, metrics=METRICS):
    summary = summarize_rows(rows, dimensions, metrics)
    return sorted(summary, key=lambda row: tuple(row[field] for field in dimensions))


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
        def changed(row=row, **updates):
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
        elif suite == 'sampling' and row['sampling'] == 'popularity':
            compare(current, changed(sampling='uniform'), 'popularity - uniform')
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
        values.sort(key=lambda row: str(row['user']))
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
        rare = [r for r in group_rows if r['suite'] == 'floor' and r['model'] == 'gaussian'
                and r['axis'] == 'popularity' and r['group'] == '0']
        panels = [('All users', floors)]
        if rare:
            panels.append(('Low target popularity', rare))
        fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4), squeeze=False)
        for ax, (label, values) in zip(axes[0], panels):
            for level in sorted({r['noise'] for r in values}):
                series = sorted([r for r in values if r['noise'] == level], key=lambda r: float(r['floor']))
                ax.plot([float(r['floor']) for r in series], [float(r['ndcg_mean']) for r in series],
                        'o-', label=f'Noisy 1: {float(level):.0%}')
            ax.set(xlabel='Minimum posterior weight', ylabel='Mean NDCG@20', title=label)
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
        fig.suptitle('Weight-floor diagnostic; means across splits (no confidence bands)')
        save(fig, 'weight_floor')
    if changes:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        present = {row['model'] for row in changes}
        models = sorted(present)
        splits = {seed: i for i, seed in enumerate(sorted({int(r['seed']) for r in changes}), 1)}
        for ax, noise_type in zip(axes, ('noisy_1', 'noisy_0')):
            for model in models:
                series = [r for r in changes if r['model'] == model and r['noise_type'] == noise_type and float(r['noise']) == .1]
                if series:
                    series.sort(key=lambda r: int(r['seed']))
                    ax.plot([splits[int(r['seed'])] for r in series], [r['change_ndcg'] for r in series], 'o-', label=model)
            ax.axhline(0, color='gray', linestyle='--')
            ax.set_xticks(list(splits.values()))
            ax.set(xlabel='Split number', ylabel='NDCG(noisy) - NDCG(clean)', title=f'{noise_type}: 10%')
            if ax.lines and ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=8)
            ax.grid(alpha=.2)
        save(fig, 'noise_change')
    if counts:
        fig, ax = plt.subplots(figsize=(10, 4))
        seed = min(int(r['seed']) for r in counts)
        for sampling in ('legacy', 'uniform', 'popularity'):
            series = sorted([r for r in counts if int(r['seed']) == seed and r['sampling'] == sampling], key=lambda r: str(r['user']))
            if series:
                ax.plot(range(len(series)), [float(r['added'])-float(r['uniform_expected']) for r in series], '.', alpha=.6, label=sampling)
        ax.axhline(0, color='gray', linestyle='--')
        ax.set(xlabel='User index', ylabel='Added count - uniform expectation', title='Noise sampling diagnostic, first split')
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
    sections = ['<h2>Сводка экспериментов</h2>' + table(coverage,
                ['protocol', 'dataset', 'scope', 'source_shape', 'populations', 'evaluated_users', 'suites', 'models', 'evaluations'])]
    excluded = [r for r in inventory if not r['included']]
    if excluded:
        sections.append('<h3>Незавершённые прогоны — исключены из анализа</h3>' +
                        table(excluded, ['directory', 'status', 'runs', 'reason']))
    plan_path = root / 'full_run_plan.json'
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        sections.append('<h2>Ограничения полных прогонов</h2>' +
                        table(plan['deferred'], ['dataset', 'checks', 'status', 'reason']) +
                        '<p>Оценка памяти, время валидации и команды запуска в '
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
        users, items = manifest["shape"]
        sections.append(f'<h2>{html.escape(manifest["dataset"])}</h2>')
        sections.append(f'<p>Пользователей — {users}, объектов — {items}, '
                        f'разбиений — {len(cohort["seeds"])}, запусков — {len(rows)}.</p>')
        if manifest['args'].get('split') == 'temporal':
            sections.append('<p>Последнее событие пользователя оставили для теста, предпоследнее для валидации. '
                            'При совпадении времени порядок определяли случайно.</p>')
        else:
            sections.append('<p>Для теста и валидации выбрали по одному случайному событию пользователя.</p>')
        sampling_name = ('с весом, равным числу взаимодействий в обучении плюс один'
                         if manifest['args'].get('sampling') == 'popularity' else 'равномерно')
        sections.append(f'<p>В основном эксперименте объекты для добавления выбирали {sampling_name}. '
                        'Удаляли события равновероятно.</p>')
        if manifest.get('skipped_suites'):
            sections.append('<p>Нет независимых признаков объектов. Пропущены проверки '
                            + html.escape(', '.join(manifest['skipped_suites'])) + '.</p>')
        if manifest['args'].get('max_items'):
            sections.append('<p>До разбиения выбрали самые популярные объекты.</p>')
        if manifest['args'].get('max_users'):
            sections.append('<p>Число пользователей ограничили случайной выборкой.</p>')
        sizes = defaultdict(set)
        for row in rows:
            sizes[row['population']].add(int(row['users']))
        if 'eligible22' in sizes:
            sections.append('<p>Для проверки коротких историй взяли пользователей с 22 и более событиями '
                            '(eligible22). Два события отложили для валидации и теста.</p>')
        populations = [{'population': group, 'evaluated_users': ', '.join(map(str, sorted(counts)))}
                       for group, counts in sorted(sizes.items())]
        sections.append(table(populations, ['population', 'evaluated_users']))
        protocol_args = {k: v for k, v in manifest['args'].items()
                         if k not in ('data', 'output', 'seeds', 'max_users', 'max_items')}
        sections.append('<details><summary>Параметры запуска</summary><pre>' +
                        html.escape(json.dumps(protocol_args, ensure_ascii=False, indent=2)) + '</pre></details>')
        files = sorted(dest.glob('*.csv'))
        sections.append('<p>' + ' · '.join(f'<a href="{name}/{p.name}">{p.name}</a>' for p in files) + '</p>')
        robust = [r for r in summary if r['suite'] == 'robustness' and r['noise_type'] == 'noisy_1' and float(r['noise']) in (0., .1, .2)]
        primary = [r for r in contrasts if r['suite'] == 'robustness'
                   and r['model'] in ('gaussian', 'student', 'cauchy')
                   and r['noise_type'] == 'noisy_1' and r['noise'] == '0.1' and r['group'] == 'all']
        at_ten = {r['model']: r for r in robust if r['noise'] == '0.1'}
        if {'unit', 'gaussian'} <= at_ten.keys():
            unit, gaussian = (float(at_ten[model]['ndcg_mean']) for model in ('unit', 'gaussian'))
            comparisons = {r['contrast']: r for r in primary if r['model'] == 'gaussian'}
            text = (f'После добавления 10% случайных событий NDCG@20 составил '
                    f'<b>{gaussian:.4f}</b> у Gaussian и <b>{unit:.4f}</b> у unit.')
            if 'difference' in comparisons:
                diff = comparisons['difference']
                text += (f" Парный 95%-й интервал для разницы Gaussian − unit "
                         f"[{float(diff['ci_low']):.4f}, {float(diff['ci_high']):.4f}].")
            if 'difference_in_differences' in comparisons:
                change = comparisons['difference_in_differences']['delta']
                text += f' По сравнению с чистой историей разница изменилась на {float(change):+.4f}.'
            sections.append(f'<p>{text}</p>')
        if robust:
            sections.append('<h3>Качество рекомендаций при добавлении случайных событий</h3>' + table(robust, ['model', 'noise', 'n_seeds', 'ndcg_mean', 'recall_mean', 'train_seconds_mean', 'inference_seconds_mean']))
        if primary:
            sections.append('<h3>Как меняется качество по сравнению с unit</h3>' + table(primary, ['comparison', 'contrast', 'delta', 'ci_low', 'ci_high', 'n_seeds']))
        external = [r for r in contrasts if r['suite'] == 'robustness' and
                    r['model'] in ('EASE', 'SVD_AE', 'MultVAE', 'LightFM') and
                    r['noise_type'] == 'noisy_1' and r['group'] == 'all']
        if external:
            sections.append('<h3>Сравнение с другими моделями</h3>' +
                            table(external, ['comparison', 'noise', 'contrast', 'delta', 'ci_low', 'ci_high', 'n_seeds']))
        detection = [r for r in robust if r['noise'] == '0.1' and r['model'] in ('unit', 'trim', 'gaussian', 'student', 'cauchy')]
        if detection:
            sections.append('<h3>Как модели распознают добавленные события</h3>' + table(detection, ['model', 'auroc_mean', 'ap_mean', 'error_auroc_mean', 'error_ap_mean', 'weighting_error_auroc_mean', 'weighting_error_ap_mean', 'prevalence_mean']))
            sections.append('<p>AUROC/AP относятся только к искусственным добавлениям. Сравниваем три способа найти такие события — по весу (1 − w), по ошибке после обучения и по ошибке на момент расчёта веса.</p>')
        for suite, title in [('alpha', 'Расширение сетки α'), ('floor', 'Минимальный вес и редкие объекты'), ('sampling', 'Как способ добавления шума влияет на качество'), ('hybrid', 'Жанры, размерность и искусственно короткие истории'), ('natural', 'Естественная длина истории'), ('crossfit', 'Ошибки исключённых событий')]:
            items = [r for r in contrasts if r['suite'] == suite]
            if items:
                sections.append(f'<details><summary>{title}</summary>' + table(items, ['model', 'comparison', 'noise', 'history', 'floor', 'group', 'delta', 'ci_low', 'ci_high', 'status']) + '</details>')
        stability = [r for r in summary if r['suite'] == 'stability']
        if stability:
            sections.append('<details><summary>Инициализация и внешние итерации</summary>' + table(stability, ['model', 'outer', 'initialization', 'mixture_seed', 'ndcg_mean', 'ndcg_sd']) + '</details>')
        sections.extend(f'<img src="{name}/{path}" alt="{html.escape(path)}">' for path in image_paths)
        if sampling:
            split_numbers = {seed: i for i, seed in enumerate(sorted(cohort['seeds']), 1)}
            displayed = [dict(split=split_numbers[int(row['seed'])], **row) for row in sampling]
            fields = ['split', *[field for field in sampling[0] if field != 'seed']]
            sections.append('<details><summary>Число добавлений по пользователям</summary>' + table(displayed, fields) + '</details>')
    methodology = """<h1>Как шум в истории влияет на рекомендации</h1>
<p>Для каждого пользователя оставляем по одному событию для валидации и теста.
Шум добавляем только в обучающую выборку. Параметры выбираем по NDCG@20 на валидации.
Из рекомендаций исключаем всё, что встречалось в исходной или изменённой истории.</p>
<p>В MovieLens и Amazon Beauty учитываем оценки 4 и 5, в Last.fm — хотя бы одно прослушивание.
Жанры используем только для фильмов.</p>
<p>Для каждой модели считаем изменение метрики относительно чистой истории.
Затем вычитаем такое же изменение у модели с единичными весами (unit).
Положительная разница означает, что модель лучше сохранила качество.</p>
<p>Для 95%-х интервалов повторно выбираем с возвращением разбиения и пользователей.
В каждом повторе набор пользователей общий для всех разбиений.
Результаты по полному каталогу и подвыборкам показаны отдельно.</p>"""
    document = '''<!doctype html><html lang="ru"><meta charset="utf-8"><title>RecSys — итоговый анализ</title>
<style>body{max-width:1200px;margin:40px auto;padding:0 24px;font:16px/1.55 system-ui;color:#182635}h1,h2,h3{line-height:1.25}h2{margin-top:48px}table{border-collapse:collapse;font-size:13px}th,td{padding:7px 10px;border-bottom:1px solid #dbe2ea;text-align:left}th{background:#eef3f8}.scroll{overflow:auto}img{max-width:100%;margin:20px 0}details{margin:18px 0}summary{cursor:pointer;font-weight:600}a{color:#165ba3}@media print{details{display:block}body{margin:0}table{font-size:10px}}</style>'''
    document += methodology + f'<p>Число повторов бутстрэпа — {samples}. Начальное значение генератора — 1729. <a href="run_inventory.csv">Список запусков</a>.</p>'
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
