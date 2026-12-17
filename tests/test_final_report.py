import csv
import json
from pathlib import Path

import numpy as np
import pytest

from RecSys.visualization.report import build_report, load_runs, paired_contrasts, figures
from RecSys.evaluation.statistics import align_user_metrics, paired_bootstrap
from RecSys.visualization.kt2 import robustness_groups


def row(model, seed, noise, values, ids=(10, 20, 30, 40)):
    return dict(suite='robustness', population='all', model=model, seed=str(seed),
                noise_type='noisy_1', noise=str(float(noise)), dataset='ml1m',
                users=len(ids), ndcg=np.mean(values), recall=np.mean(values),
                _users=dict(user_ids=np.array(ids), ndcg=np.array(values), recall=np.array(values),
                            train_degree=np.array([4]*len(ids)), popularity_group=np.zeros(len(ids)),
                            history_group=np.zeros(len(ids))))


def fixture_run(path, seeds=(42, 43), status='complete'):
    path.mkdir(parents=True)
    (path/'users').mkdir()
    rows = []
    for seed in seeds:
        for noise in (0., .1):
            for model, value in [('unit', .1), ('gaussian', .3)]:
                r = row(model, seed, noise, [value-noise]*4)
                r['user_metrics'] = f'users/{len(rows):05d}.npz'
                np.savez(path/r['user_metrics'], **r.pop('_users'))
                rows.append(r)
    with (path/'metrics.csv').open('w') as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    manifest=dict(schema=3, status=status, completed_runs=len(rows), dataset_key='ml1m',
                  dataset='MovieLens-1M', matrix_sha256='test', raw_user_ids=[10,20,30,40],
                  raw_item_ids=[1,2,3], source_files={}, protocol={}, shape=[4,3], subset=False,
                  args=dict(seeds=list(seeds), output=str(path), data='unused', suites=['robustness']))
    (path/'manifest.json').write_text(json.dumps(manifest))
    return path


def test_pair_alignment_and_crossed_bootstrap():
    left=dict(user_ids=[3,1,2], ndcg=[.7,.2,.4])
    right=dict(user_ids=[2,3,1], ndcg=[.3,.5,.1])
    ids, delta=align_user_metrics(left,right)
    assert ids.tolist()==[1,2,3]
    assert np.allclose(delta,[.1,.1,.2])
    result=paired_bootstrap(np.full((3,8),.25),samples=100)
    assert result['delta']==result['ci_low']==result['ci_high']==.25
    with pytest.raises(ValueError,match='different user cohorts'):
        align_user_metrics(left,dict(user_ids=[1,2,4],ndcg=[0,0,0]))


def test_noise_effect_is_four_run_contrast_not_raw_advantage():
    rows=[]
    for seed in (42,43):
        for noise in (0.,.1):
            # Gaussian has a constant +.2 advantage but the same noise loss.
            for model, value in [('unit',.3),('gaussian',.5)]:
                rows.append(row(model,seed,noise,[value-noise]*4))
    contrasts, deltas=paired_contrasts(rows,samples=50)
    effect=next(r for r in contrasts if r['contrast']=='difference_in_differences')
    assert abs(effect['delta']) < 1e-12
    ordinary=next(r for r in contrasts if r['noise']=='0.1' and r['contrast']=='difference' and r['group']=='all')
    assert ordinary['delta']==pytest.approx(.2)
    assert len([r for r in deltas if r['contrast']=='difference_in_differences'])==2


def test_neural_only_protocol_pairs_models_without_borrowing_unit():
    rows = [row(model, seed, noise, [value-noise]*4)
            for seed in (42,43) for noise in (0., .1)
            for model,value in [('MultVAE', .3), ('LightFM', .1)]]
    contrasts, _ = paired_contrasts(rows, samples=20)
    assert contrasts and all(r['reference'] == 'LightFM' for r in contrasts)
    ordinary = [r for r in contrasts if r['contrast'] == 'difference']
    assert all(r['delta'] == pytest.approx(.2) for r in ordinary)
    sensitivity = [r for r in contrasts if r['contrast'] == 'difference_in_differences']
    assert sensitivity and all(abs(r['delta']) < 1e-12 for r in sensitivity)


def test_neural_only_noise_chart_contains_model_curves(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.axes import Axes
    plotted = []
    original = Axes.plot
    def capture(self, *args, **kwargs):
        plotted.append(kwargs.get('label'))
        return original(self, *args, **kwargs)
    monkeypatch.setattr(Axes, 'plot', capture)
    changes = [dict(model=model, noise_type=kind, noise=.1, seed=42, change_ndcg=-.01)
               for model in ('MultVAE', 'LightFM') for kind in ('noisy_1', 'noisy_0')]
    paths = figures(tmp_path, [], changes, [])
    assert 'noise_change.png' in paths
    assert plotted.count('MultVAE') == plotted.count('LightFM') == 2


def test_report_audits_shards_and_excludes_incomplete(tmp_path):
    fixture_run(tmp_path/'seed42',seeds=(42,))
    fixture_run(tmp_path/'seed43',seeds=(43,))
    fixture_run(tmp_path/'unfinished',seeds=(44,),status='running')
    cohorts, inventory=load_runs(tmp_path)
    assert len(cohorts)==1
    assert next(iter(cohorts.values()))['seeds']=={42,43}
    assert sum(r['included'] for r in inventory)==2
    result=build_report(tmp_path,tmp_path/'report',samples=20)
    assert result.name == 'coverage.csv' and result.is_file()
    assert not list(result.parent.rglob('*.html'))
    assert not list(result.parent.rglob('*.pdf'))
    assert 'difference_in_differences' in next(result.parent.glob('*/paired_intervals.csv')).read_text()
    # Rebuilding ignores report artifacts and preserves every source.
    original=(tmp_path/'seed42'/'metrics.csv').read_bytes()
    build_report(tmp_path,tmp_path/'report',samples=20)
    assert (tmp_path/'seed42'/'metrics.csv').read_bytes()==original


def test_duplicate_shards_and_corrupt_metrics_rejected(tmp_path):
    fixture_run(tmp_path/'a',seeds=(42,))
    fixture_run(tmp_path/'b',seeds=(42,))
    with pytest.raises(ValueError,match='Duplicate seed shards'):
        load_runs(tmp_path)
    path=tmp_path/'a'/'users'/'00000.npz'
    with np.load(path) as f: arrays=dict(f)
    arrays['ndcg']=np.ones(4)
    np.savez(path,**arrays)
    with pytest.raises(ValueError,match='Aggregate/user ndcg mismatch'):
        load_runs(tmp_path/'a')


def test_cohorts_and_protocols_are_never_pooled(tmp_path):
    fixture_run(tmp_path/'a')
    fixture_run(tmp_path/'b')
    path=tmp_path/'b'/'manifest.json'
    manifest=json.loads(path.read_text()); manifest['args']['rank']=32
    path.write_text(json.dumps(manifest))
    cohorts,_=load_runs(tmp_path)
    assert len(cohorts)==2


def test_group_figure_only_uses_its_labeled_condition():
    rows=[dict(suite='robustness',noise_type='noisy_1',noise=.1),
          dict(suite='floor',noise_type='noisy_1',noise=.1),
          dict(suite='robustness',noise_type='noisy_0',noise=.1),
          dict(suite='robustness',noise_type='noisy_1',noise=0.)]
    assert robustness_groups(rows)==rows[:1]


def test_early_schema_groups_recovered_from_verified_splits(tmp_path):
    import scipy.sparse as sp
    from RecSys.data.benchmark import matrix_hash
    path=fixture_run(tmp_path/'run',seeds=(42,))
    train=sp.csr_matrix([[1,1,1,1,0,0]]*4,dtype=float)
    test=sp.csr_matrix([[0,0,0,0,1,0]]*4,dtype=float)
    split=path/'split_42';split.mkdir()
    for name,matrix in [('train',train),('test',test)]:
        sp.save_npz(split/f'{name}.npz',matrix)
    manifest=json.loads((path/'manifest.json').read_text())
    manifest['splits']={'42':{'train':matrix_hash(train),'test':matrix_hash(test)}}
    (path/'manifest.json').write_text(json.dumps(manifest))
    for saved in (path/'users').glob('*.npz'):
        with np.load(saved) as data:
            arrays={k:data[k] for k in data.files if not k.endswith('_group')}
        np.savez(saved,**arrays)
    cohorts,inventory=load_runs(path)
    assert inventory[0]['groups_reconstructed_from_clean_splits']
    for row in next(iter(cohorts.values()))['rows']:
        assert np.array_equal(row['_users']['popularity_group'],np.zeros(4))
    sp.save_npz(split/'train.npz',sp.csr_matrix(train.shape))
    with pytest.raises(ValueError,match='split hash mismatch'):
        load_runs(path)
