# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""A sparse capture's layout defines every selected key its warmup MLA reads."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import require_gpu_stack

require_gpu_stack(reason="aiter MLA backend unavailable")

from atom.model_ops.attentions import backends
from atom.model_ops.attentions.aiter_mla import AiterMLAMetadataBuilder


@pytest.mark.parametrize("q, rows", [(1, None), (4, None), (8, 13)])
def test_a_sparse_capture_defines_every_selected_key(monkeypatch, q, rows):
    """The warmup MLA reads `sparse_kv_indptr[tokens]` keys, one a row; an
    indexer writes only a row's context, which leaves a verify's early rows
    without one (DSA indexer mono on a replicated cache). A ragged capture's
    tokens are its rows."""
    monkeypatch.setattr(
        backends.CommonAttentionBuilder,
        "publish_capture_layout",
        lambda self, bs, max_seqlen_q, rows=None: self._capture_layout_counts(
            bs, max_seqlen_q, rows
        ),
    )
    tokens = 4 * q if rows is None else rows
    names = (
        "context_lens",
        "kv_indptr",
        "slot_mapping",
        "kv_last_page_lens",
        "sparse_kv_indptr",
    )
    var = {name: SimpleNamespace(np=np.zeros(64, dtype=np.int32)) for name in names}
    builder = object.__new__(AiterMLAMetadataBuilder)
    builder.model_runner = SimpleNamespace(forward_vars=var)
    builder.is_sparse = True
    builder._publishes_dcp_local_lens = False
    builder.dcp_world_size = 1
    builder._sparse_kv_indices_gpu = torch.full((64,), -1, dtype=torch.int32)

    builder.publish_capture_layout(4, q, rows)

    span = int(var["sparse_kv_indptr"].np[tokens])
    assert span == tokens
    assert builder._sparse_kv_indices_gpu[:span].tolist() == [0] * span
    assert (builder._sparse_kv_indices_gpu[span:] == -1).all()
