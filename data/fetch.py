"""Download the three benchmark sources without overwriting existing data."""

from __future__ import annotations

import argparse
import json
import shutil
import ssl
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import certifi

from .benchmark import sha256

SOURCES = {
    "ml1m": [
        (
            "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
            {
                "ml-1m/ratings.dat": "ratings.dat",
                "ml-1m/movies.dat": "movies.dat",
                "ml-1m/README": "README.source",
            },
        )
    ],
    "lastfm": [
        (
            "https://files.grouplens.org/datasets/hetrec2011/hetrec2011-lastfm-2k.zip",
            {"user_artists.dat": "user_artists.dat", "readme.txt": "README.source"},
        )
    ],
    "amazon_beauty": [
        (
            "https://snap.stanford.edu/data/amazon/productGraph/categoryFiles/reviews_Beauty_5.json.gz",
            {None: "reviews_Beauty_5.json.gz"},
        )
    ],
}


def fetch(root, datasets=("ml1m", "amazon_beauty", "lastfm")):
    root = Path(root)
    records = {}
    for dataset in datasets:
        directory = root / dataset
        directory.mkdir(parents=True, exist_ok=True)
        provenance = directory / "download.json"
        previous = json.loads(provenance.read_text()) if provenance.exists() else {}
        records[dataset] = []
        for url, members in SOURCES[dataset]:
            expected = [directory / name for name in members.values()]
            if not all(path.exists() for path in expected):
                # Stage on the same filesystem; only fixed allowlisted members
                # are read. Archive paths are never used as destination paths.
                with tempfile.TemporaryDirectory(dir=directory) as staging:
                    archive = Path(staging) / "download"
                    print(f"Downloading {dataset}: {url}", flush=True)
                    request = urllib.request.Request(url, headers={"User-Agent": "RecSys-research/0.1"})
                    for attempt in range(3):
                        try:
                            with (
                                urllib.request.urlopen(
                                    request,
                                    timeout=120,
                                    context=ssl.create_default_context(cafile=certifi.where()),
                                ) as response,
                                archive.open("wb") as stream,
                            ):
                                shutil.copyfileobj(response, stream)
                            break
                        except OSError:
                            if attempt == 2:
                                raise
                            time.sleep(2)
                    for member, name in members.items():
                        target = directory / name
                        if target.exists():
                            continue
                        temporary = Path(staging) / name
                        if member is None:
                            shutil.copyfile(archive, temporary)
                        else:
                            with zipfile.ZipFile(archive) as zipped:
                                with zipped.open(member) as source, temporary.open("wb") as stream:
                                    shutil.copyfileobj(source, stream)
                        # Do not silently accept a concurrent replacement.
                        with target.open("xb") as stream, temporary.open("rb") as source:
                            shutil.copyfileobj(source, stream)
            for path in expected:
                actual = sha256(path)
                old = next((r for r in previous.get(dataset, []) if r["file"] == path.name), None)
                if old and old["sha256"] != actual:
                    raise ValueError(f"data changed since download: {path}")
                records[dataset].append({"file": path.name, "sha256": actual, "source": url})
        provenance.write_text(json.dumps({dataset: records[dataset]}, indent=2), encoding="utf-8")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets"))
    parser.add_argument("--datasets", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    args = parser.parse_args()
    fetch(args.root, args.datasets)
