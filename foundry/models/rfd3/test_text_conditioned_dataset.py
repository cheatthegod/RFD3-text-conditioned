"""Unit tests for TextConditionedDatasetWrapper (Path A, v1)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class _DummyBase(torch.utils.data.Dataset):
    """Stub dataset yielding one example dict per index, keyed by example_id."""

    def __init__(self, ids):
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        return {
            "example_id": self.ids[idx],
            "feats": {"restype": torch.zeros(3, dtype=torch.long)},
        }


def _make_tempfiles(n=4):
    tmp = Path(tempfile.mkdtemp())
    ids = [f"id_{i}" for i in range(n)]
    texts = [f"function description {i}" for i in range(n)]
    df = pd.DataFrame({"example_id": ids, "function_text": texts})
    csv_path = tmp / "enzyme.csv"
    df.to_csv(csv_path, index=False)
    pool = np.arange(n * 768, dtype=np.float16).reshape(n, 768) / 1000.0
    pool_path = tmp / "pool.npy"
    np.save(pool_path, pool)
    return ids, csv_path, pool_path


def test_annotates_with_text_only():
    from rfd3.data import TextConditionedDatasetWrapper

    ids, csv_path, _ = _make_tempfiles(n=3)
    base = _DummyBase(ids)
    wrapped = TextConditionedDatasetWrapper(base, csv_path=csv_path)
    for i in range(3):
        ex = wrapped[i]
        assert ex["function_text"] == f"function description {i}"
        assert "text_pool" not in ex["feats"]


def test_annotates_with_text_and_pool():
    from rfd3.data import TextConditionedDatasetWrapper

    ids, csv_path, pool_path = _make_tempfiles(n=3)
    base = _DummyBase(ids)
    wrapped = TextConditionedDatasetWrapper(
        base, csv_path=csv_path, text_pool_npy=pool_path
    )
    for i in range(3):
        ex = wrapped[i]
        assert ex["function_text"] == f"function description {i}"
        pool = ex["feats"]["text_pool"]
        assert pool.shape == (768,)
        # row i starts at i*768 / 1000
        assert float(pool[0]) == pytest.approx(i * 768 / 1000.0, rel=1e-2)


def test_missing_id_non_strict_passthrough():
    from rfd3.data import TextConditionedDatasetWrapper

    ids, csv_path, _ = _make_tempfiles(n=2)
    base = _DummyBase(["not_in_csv"] + ids)  # first id not in CSV
    wrapped = TextConditionedDatasetWrapper(base, csv_path=csv_path)
    ex0 = wrapped[0]
    assert "function_text" not in ex0  # passthrough
    ex1 = wrapped[1]
    assert ex1["function_text"] == "function description 0"


def test_missing_id_strict_raises():
    from rfd3.data import TextConditionedDatasetWrapper

    ids, csv_path, _ = _make_tempfiles(n=2)
    base = _DummyBase(["not_in_csv"])
    wrapped = TextConditionedDatasetWrapper(base, csv_path=csv_path, strict=True)
    with pytest.raises(KeyError):
        _ = wrapped[0]


def test_csv_missing_column_raises():
    from rfd3.data import TextConditionedDatasetWrapper

    tmp = Path(tempfile.mkdtemp())
    df = pd.DataFrame({"example_id": ["a"], "WRONG_COLUMN": ["x"]})
    csv = tmp / "bad.csv"
    df.to_csv(csv, index=False)
    with pytest.raises(ValueError):
        TextConditionedDatasetWrapper(_DummyBase(["a"]), csv_path=csv)


def test_pool_length_mismatch_raises():
    from rfd3.data import TextConditionedDatasetWrapper

    ids, csv_path, _ = _make_tempfiles(n=3)
    tmp = Path(tempfile.mkdtemp())
    bad_pool = np.zeros((5, 768), dtype=np.float16)  # wrong count
    bad_pool_path = tmp / "bad_pool.npy"
    np.save(bad_pool_path, bad_pool)
    with pytest.raises(ValueError):
        TextConditionedDatasetWrapper(
            _DummyBase(ids), csv_path=csv_path, text_pool_npy=bad_pool_path
        )
