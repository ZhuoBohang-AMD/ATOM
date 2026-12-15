# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import torch
from torch import nn


def test_the_real_fused_moe_name_is_the_wrapper(aiter_quant_arch):
    from atom.model_ops.moe import FusedMoE

    assert FusedMoE.__name__ == "FusedMoE"
    assert issubclass(FusedMoE, FusedMoE)


def test_prepare_leaves_a_shared_routing_bias_on_its_own_loader(aiter_quant_arch):
    """FusedMoE also registers the gate's e_score_correction_bias. Handing it
    the expert loader would require a shard id when loading gate.bias."""
    from atom.model_ops.moe import FusedMoE

    class _Stub(nn.Module):
        def weight_loader(self, *args):
            raise AssertionError("not for the routing bias")

    stub = _Stub()
    stub.w13_weight = nn.Parameter(torch.zeros(2, 2), requires_grad=False)
    stub.w2_weight_scale = nn.Parameter(torch.zeros(2), requires_grad=False)
    stub.e_score_correction_bias = nn.Parameter(torch.zeros(2), requires_grad=False)

    FusedMoE.prepare_weight_sync(stub)

    assert stub.w13_weight.weight_loader == stub.weight_loader
    assert stub.w2_weight_scale.weight_loader == stub.weight_loader
    assert not hasattr(stub.e_score_correction_bias, "weight_loader")
