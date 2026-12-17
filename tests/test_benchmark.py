import json
import sys
from pathlib import Path

import pytest
from RecSys.scripts import benchmark


def test_default_command_runs_every_catalog(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["benchmark"])
    seen = []
    summaries = []
    monkeypatch.setattr(benchmark, "fetch", lambda root, names: {d: [] for d in names})
    monkeypatch.setattr(benchmark, "run_seed", lambda cmd: seen.append(benchmark.parser().parse_args(cmd)))
    monkeypatch.setattr(benchmark, "build_report", lambda *args, **kwargs: None)
    monkeypatch.setattr(benchmark, "build", lambda runs, report, dataset: summaries.append(report))
    monkeypatch.setattr(benchmark, "overview", lambda report, subset: summaries.append(report))
    benchmark.main()
    assert set(summaries) == {Path("output") / name for name in ("beauty", "ml1m", "lastfm", "")}
    assert len({a.output for a in seen}) == len(seen)
    for dataset, split in (("amazon_beauty", "temporal"), ("ml1m", "temporal"), ("lastfm", "random")):
        runs = [a for a in seen if a.dataset == dataset]
        assert {a.split for a in runs} == {split}
        assert {a.sampling for a in runs} == {"popularity"}
        expected = {"subset", "controls", "ease", "focused", "extra"}
        if dataset == "ml1m":
            expected.add("hybrid")
        assert {(a.output.parent.name, a.seeds[0]) for a in runs} == {
            (profile, seed) for profile in expected for seed in benchmark.SEEDS
        }


def test_reuse_checks_inputs_and_configuration(tmp_path):
    cmd = benchmark.arguments("lastfm", "ease", 42, tmp_path, tmp_path)
    args = benchmark.parser().parse_args(cmd)
    sources = {"user_artists.dat": "checksum"}
    assert not benchmark.completed(args, sources)
    args.output.mkdir(parents=True)
    path = args.output / "manifest.json"
    manifest = {"status": "complete", "args": vars(args), "source_files": sources}
    path.write_text(json.dumps(manifest, default=str))
    assert benchmark.completed(args, sources)
    with pytest.raises(ValueError, match="source_files"):
        benchmark.completed(args, {"user_artists.dat": "changed"})
    args.sampling = "uniform"
    with pytest.raises(ValueError, match="sampling"):
        benchmark.completed(args, sources)
    path.write_text(json.dumps({"status": "running"}))
    with pytest.raises(RuntimeError, match="Unfinished"):
        benchmark.completed(args, sources)


def test_paper_compiles_from_exported_tables_without_training(tmp_path):
    import shutil

    from RecSys.visualization.article import build_article

    output = Path(__file__).resolve().parents[1] / "output"
    for folder in benchmark.DIRECTORIES.values():
        shutil.copytree(output / folder, tmp_path / folder, ignore=shutil.ignore_patterns("*.png"))
    article = build_article(tmp_path)
    assert article.read_bytes().startswith(b"%PDF-")
    assert list(tmp_path.rglob("*.pdf")) == [article]
    assert not list(tmp_path.rglob("*.html"))
    (tmp_path / "ml1m" / "controls" / "coverage.csv").unlink()
    with pytest.raises(ValueError, match="protocol"):
        build_article(tmp_path)
