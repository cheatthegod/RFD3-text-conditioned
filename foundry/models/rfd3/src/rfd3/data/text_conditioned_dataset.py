"""Thin dataset wrapper that annotates examples with text conditioning.

Design notes (see RFD3_Text_Conditioned_FineTuning_Plan.md §7/§8):
- Wraps any upstream dataset whose examples expose an `example_id` key.
- Looks up `function_text` and (optionally) a pre-cached `text_pool` vector,
  adding them to the example dict. Downstream `AADesignTrainer.training_step`
  and `RFD3.forward` consume these keys.
- Keeps the outer training pipeline (atomworks `StructuralDatasetWrapper`,
  transforms, losses, metrics) untouched.
- Lookup is on `example_id` (string). The wrapper builds an id->row-index map
  from the CSV at init so __getitem__ is O(1) dict lookup.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


class TextConditionedDatasetWrapper(torch.utils.data.Dataset):
    """Annotate an inner dataset's examples with function_text / text_pool.

    Parameters
    ----------
    base_dataset
        The dataset to wrap. Must yield dicts with an `example_id` key.
    csv_path
        CSV containing at minimum `example_id` and the column named by
        `text_column`. Row order must match `text_pool_npy` if provided.
    text_pool_npy
        Optional npy file with shape [N, D] (e.g. 768) -- pre-cached pool
        vectors. Aligned by row order with `csv_path`.
    id_column
        CSV column holding the example_id key. Defaults to `example_id`.
    text_column
        CSV column holding the natural-language text. Defaults to `function_text`.
    strict
        If True, raise on examples whose example_id is absent from the CSV.
        If False (default), such examples are yielded unchanged.
    pool_dtype
        Torch dtype to cast the pool vector to when added to the example.
    """

    def __init__(
        self,
        base_dataset: Any,
        csv_path: str | Path,
        text_pool_npy: str | Path | None = None,
        id_column: str = "example_id",
        text_column: str = "function_text",
        strict: bool = False,
        pool_dtype: torch.dtype = torch.float32,
    ):
        self.base = base_dataset
        self.strict = bool(strict)
        self.pool_dtype = pool_dtype
        df = pd.read_csv(csv_path)
        if id_column not in df.columns:
            raise ValueError(
                f"CSV {csv_path} missing id_column={id_column!r}; "
                f"found columns={list(df.columns)}"
            )
        if text_column not in df.columns:
            raise ValueError(
                f"CSV {csv_path} missing text_column={text_column!r}"
            )
        ids = df[id_column].astype(str).tolist()
        texts = df[text_column].astype(str).tolist()
        self._id_to_text: dict[str, str] = dict(zip(ids, texts))
        if len(self._id_to_text) != len(ids):
            raise ValueError(
                f"CSV {csv_path} has duplicate {id_column} values; "
                f"{len(ids)} rows -> {len(self._id_to_text)} unique ids"
            )

        if text_pool_npy is not None:
            pool = np.load(text_pool_npy)
            if pool.shape[0] != len(ids):
                raise ValueError(
                    f"text_pool_npy {text_pool_npy} has {pool.shape[0]} rows "
                    f"but csv has {len(ids)} rows"
                )
            self._id_to_pool_idx = {rid: i for i, rid in enumerate(ids)}
            # Cast to contiguous float32 for indexing convenience; fp16 on disk
            # keeps the file small.
            self._pool = pool.astype(np.float32, copy=False)
        else:
            self._id_to_pool_idx = None
            self._pool = None

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx):
        example = self.base[idx]
        if not isinstance(example, dict):
            if self.strict:
                raise TypeError(
                    f"base dataset returned {type(example).__name__}, expected dict"
                )
            return example

        eid = example.get("example_id")
        if eid is None:
            if self.strict:
                raise KeyError("example missing 'example_id' key")
            return example
        eid = str(eid)

        text = self._id_to_text.get(eid)
        if text is None:
            if self.strict:
                raise KeyError(f"example_id {eid!r} not in CSV")
            return example

        example["function_text"] = text

        if self._pool is not None:
            pool_idx = self._id_to_pool_idx.get(eid)
            if pool_idx is not None:
                vec = torch.from_numpy(self._pool[pool_idx]).to(self.pool_dtype)
                # Place pool vector inside the feats dict so downstream code
                # (TokenInitializer guard on "text_pool" in f) picks it up.
                if "feats" in example and isinstance(example["feats"], dict):
                    example["feats"]["text_pool"] = vec
                else:
                    example["text_pool"] = vec
        return example

    # Attribute forwarding for convenience (len, iterators of base, etc.).
    def __getattr__(self, name: str):
        # Called only when attribute not found normally; avoid infinite recursion
        # by not going through __getattribute__ on missing keys.
        return getattr(self.base, name)
