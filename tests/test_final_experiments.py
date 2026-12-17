import gzip
import json

import numpy as np
import pytest
import scipy.sparse as sp

from RecSys.data.benchmark import load_benchmark
from RecSys.data.noise import _sample_unobserved
from RecSys.main import parser, run
from RecSys.models import ResearchAE
from RecSys.experiments.resources import check_ease, memory_plan


def test_uniform_complement_mapping_is_bijective():
    matrix=sp.csr_matrix([[1,0,1,0],[0,1,0,0],[1,1,0,1]])
    class EnumerateRanks:
        def choice(self, available, size, replace):
            assert not replace and size==available
            return np.arange(available)
    rows,cols=_sample_unobserved(matrix,6,EnumerateRanks())
    expected=set(map(tuple,np.argwhere(matrix.toarray()==0)))
    assert set(zip(rows,cols))==expected
    assert len(rows)==len(set(zip(rows,cols)))


@pytest.mark.parametrize('features',[None,np.array([[1.,0.],[0.,1.],[1.,1.]])])
def test_optimized_weighted_ridge_matches_explicit_system(features):
    matrix=sp.csr_matrix([[1.,1.,0.],[0.,1.,1.],[1.,0.,1.],[0.,0.,1.]])
    excluded=sp.csr_matrix(([1.],([1],[0])),shape=matrix.shape)
    model=ResearchAE(rank=2,features=features,method='unit',regularization=2).fit(matrix,excluded=excluded)
    weights=np.linspace(.05,1,matrix.nnz)
    actual=model._solve(weights,excluded)
    wc=sp.csr_matrix((weights,matrix.indices,matrix.indptr),shape=matrix.shape).toarray()
    for item in range(matrix.shape[1]):
        z=model._target_design(item)
        w=np.where(matrix[:,item].toarray().ravel()>0,wc[:,item],model.zero_weight)
        w[excluded[:,item].toarray().ravel()>0]=0
        expected=np.linalg.solve(z.T@(w[:,None]*z)+2*np.eye(z.shape[1]),z.T@(w*matrix[:,item].toarray().ravel()))
        assert np.allclose(actual[:,item],expected,atol=1e-10)


def test_three_benchmark_id_alignment(tmp_path):
    ml=tmp_path/'ml'; ml.mkdir()
    (ml/'ratings.dat').write_text('\n'.join(f'{u}::{i}::5::0' for u in [19,2] for i in [80,20,50]))
    (ml/'movies.dat').write_text('80::A::Comedy\n20::B::Drama\n50::C::Drama|Comedy')
    matrix,features,mapping=load_benchmark(ml)
    assert mapping['raw_user_ids']==[2,19]
    assert mapping['raw_item_ids']==[20,50,80]
    assert features[0,mapping['genres'].index('Drama')]==1
    write_beauty(tmp_path)
    beauty, metadata, mapping = load_benchmark(tmp_path, "amazon_beauty")
    assert metadata is None and (beauty != matrix).nnz == 0
    assert mapping["raw_item_ids"] == ["B20", "B50", "B80"]
    assert mapping["raw_user_ids"] == ["A19", "A2"]
    last=tmp_path/'last';last.mkdir()
    (last/'user_artists.dat').write_text('userID\tartistID\tweight\n'+'\n'.join(f'{u}\t{i}\t3' for u in [19,2] for i in [80,20,50]))
    l,metadata,_=load_benchmark(last,'lastfm')
    assert metadata is None and (l!=matrix).nnz==0


def test_final_runner_smoke_all_suites(tmp_path):
    source=tmp_path/'data';source.mkdir()
    ids=np.arange(36)*3+100
    (source/'ratings.dat').write_text('\n'.join(f'{u}::{i}::5::{j}' for offset,u in enumerate([7,2,19,30]) for j,i in enumerate(np.roll(ids,offset*7)[:26])))
    (source/'movies.dat').write_text('\n'.join(f'{i}::Film::'+('Comedy' if j%2 else 'Drama') for j,i in enumerate(ids)))
    args=parser().parse_args(['--data',str(source),'--output',str(tmp_path/'out'),
        '--rank','2','--seeds','42','--lambdas','1','--zero-weights','.01',
        '--noise-levels','0','.1','--floor-noise-levels','.1','--weight-floors','.02','1',
        '--stability-iterations','0','1','--baselines','EASE','SVD_AE','--baseline-ranks','2'])
    rows=run(args)
    assert set(r['suite'] for r in rows)==set(args.suites)
    manifest=json.loads((args.output/'manifest.json').read_text())
    assert manifest['status']=='complete' and manifest['completed_runs']==len(rows)
    for r in rows:
        with np.load(args.output/r['user_metrics']) as u:
            assert np.isclose(u['ndcg'].mean(),r['ndcg'])
    with pytest.raises(FileExistsError):
        run(args)


def test_ease_preflight_rejects_large_catalog_without_allocating(monkeypatch):
    monkeypatch.setattr('RecSys.experiments.resources.available_memory', lambda: 10 * 1024**3)
    plan = memory_plan((30000, 40000), 1500000)
    assert plan['ease_one_float64_gib'] == pytest.approx(11.9209, abs=.001)
    with pytest.raises(MemoryError, match='EASE preflight'):
        check_ease(plan)
    check_ease(memory_plan((6035, 3533), 575276))


def test_baseline_only_does_not_fit_research_models(tmp_path, monkeypatch):
    source = tmp_path / 'data'; source.mkdir()
    write_beauty(source)
    args = parser().parse_args(['--dataset', 'amazon_beauty', '--data', str(source),
        '--output', str(tmp_path / 'out'), '--suites', 'robustness',
        '--baseline-only', '--baselines', 'SVD_AE', '--baseline-ranks', '1',
        '--noise-levels', '0', '--seeds', '42', '43'])
    def forbidden(*args, **kwargs):
        raise AssertionError('baseline-only must not train ResearchAE')
    monkeypatch.setattr(ResearchAE, 'fit', forbidden)
    rows = run(args)
    assert len(rows) == 4 and {r['model'] for r in rows} == {'SVD_AE'}
    args.suites = ['floor']
    with pytest.raises(ValueError, match='baseline-only'):
        run(args)


def test_full_extension_audit_detects_saved_split_corruption(tmp_path, monkeypatch):
    from RecSys.scripts import audit_full_extension
    source = tmp_path / 'datasets' / 'amazon_beauty'; source.mkdir(parents=True)
    write_beauty(source)
    root = tmp_path / 'results'
    args = parser().parse_args(['--dataset', 'amazon_beauty', '--data', str(source),
        '--output', str(root / 'small'), '--suites', 'robustness',
        '--baseline-only', '--baselines', 'SVD_AE', '--baseline-ranks', '1',
        '--noise-levels', '0'])
    run(args)
    monkeypatch.setattr(audit_full_extension, 'EXPECTED', {'small': 10})
    result = audit_full_extension.audit(root, tmp_path / 'datasets')
    assert result['status'] == 'passed' and result['evaluations'] == 10
    sp.save_npz(root / 'small' / 'split_42' / 'train.npz', sp.csr_matrix((2, 3)))
    with pytest.raises(ValueError, match='checksum/shape mismatch'):
        audit_full_extension.audit(root, tmp_path / 'datasets')

def write_beauty(directory):
    with gzip.open(directory / "reviews_Beauty_5.json.gz", "wt") as stream:
        for user in ["A19", "A2"]:
            for item, rating in [("B20", 4), ("B50", 5), ("B80", 4), ("B90", 3), ("B50", 5)]:
                print(json.dumps(dict(reviewerID=user, asin=item, overall=rating, unixReviewTime=int(item[1:]))), file=stream)


def test_beauty_rating_threshold(tmp_path):
    from RecSys.data import load_interaction_file

    write_beauty(tmp_path)
    path = tmp_path / "reviews_Beauty_5.json.gz"
    assert load_interaction_file(path, format="amazon_beauty").nnz == 6
    assert load_interaction_file(path, format="amazon_beauty", min_rating=3).nnz == 8
