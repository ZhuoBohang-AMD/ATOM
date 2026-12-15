# SPDX-License-Identifier: MIT
"""Offline DSpark calibration artifacts and their deployment compatibility."""

import hashlib
import json
import math
from itertools import pairwise
from pathlib import Path

import torch
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

from atom.model_loader.weight_utils import local_model_dir, safetensors_weight_map
from atom.utils import envs


def _model_file_digests(model: Path) -> dict[str, str]:
    """sha256 of the checkpoint's `config.json` and of its tensor layout.

    The layout is the shard index's bytes when the checkpoint has one, so
    profiles measured before still match. A snapshot without the index hashes
    the map built from its shard headers instead, under its own key.
    """
    digests = {
        "config.json": hashlib.sha256((model / "config.json").read_bytes()).hexdigest()
    }
    index = model / SAFE_WEIGHTS_INDEX_NAME
    if index.is_file():
        digests[SAFE_WEIGHTS_INDEX_NAME] = hashlib.sha256(
            index.read_bytes()
        ).hexdigest()
    else:
        layout = json.dumps(safetensors_weight_map(model), sort_keys=True)
        digests["safetensors_weight_map"] = hashlib.sha256(layout.encode()).hexdigest()
    return digests


def calibration_identity(config, device):
    spec = config.speculative_config
    draft_dtype = spec.draft_kv_dtype if spec is not None else config.kv_cache_dtype
    # `--model` may be a hub id: hash the snapshot it resolves to.
    model = Path(local_model_dir(config.model))
    identity = {
        "model_files": _model_file_digests(model),
        "model_type": config.hf_config.model_type,
        "tensor_parallel_size": config.tensor_parallel_size,
        "kv_cache_dtype": config.kv_cache_dtype,
        "index_cache_dtype": config.index_cache_dtype,
        "graph": not config.enforce_eager,
        "gpu_name": torch.cuda.get_device_name(device),
        "torch_version": torch.__version__,
        "hip_version": torch.version.hip,
    }
    # Only when it is not the target's, so profiles from before it was a choice
    # still match.
    if draft_dtype != config.kv_cache_dtype:
        identity["draft_kv_cache_dtype"] = draft_dtype
    # A draft checkpoint of its own: the confidences the STS temperatures
    # calibrate, and the drafting a step's time includes, are that draft's.
    draft = getattr(spec, "model", None) if spec is not None else None
    if draft:
        draft = Path(local_model_dir(draft))
        if draft.resolve() != model.resolve():
            identity["draft_model_files"] = _model_file_digests(draft)
    # The probability-ratio rule accepts other drafts than exact match does;
    # exact match, which profiles before it was a choice measured, is omitted.
    if envs.ATOM_SPEC_LOSSLESS_SAMPLING:
        identity["acceptance"] = "probability_ratio"
    if config.hf_config.model_type == "deepseek_v41_text":
        # Before this option existed, even FP8 windows were decoded to BF16.
        # Omit that default so already measured profiles keep matching.
        if config.dspark.draft_kv_dtype == "fp8":
            identity["draft_attention_dtype"] = "fp8"
        if config.kv_cache_dtype == "fp4":
            from atom.model_ops.attentions.deepseek_v41.a8w4_attention import (
                configured_a8w4_attention,
            )

            if configured_a8w4_attention(config, device):
                identity["target_attention_dtype"] = "a8w4"
    return identity


def validate_calibration(profile, identity, *, width, max_batch, monotone=True):
    """``sps_by_requests``, where a profile has it, is ``sps_table`` per number
    of requests in the step (row R, then tokens), and is what gets loaded.

    ``monotone``: whether the scheduler stops at the first admitted token that
    does not pay, which only finds the best length over a table that never
    rises. Its search over every length takes a table as measured.
    """
    if profile.get("version") != 1 or profile.get("identity") != identity:
        raise ValueError(
            "DSpark calibration does not match this model/hardware/runtime"
        )
    if profile.get("draft_width") != width:
        raise ValueError("DSpark calibration draft width mismatch")
    if max_batch > profile.get("max_num_seqs", 0):
        raise ValueError("DSpark calibration does not cover the configured batch size")
    temperatures, sps = profile.get("sts_temperatures", []), profile.get(
        "sps_table", []
    )
    by_requests = profile.get("sps_by_requests")
    tables = [sps] if by_requests is None else [sps, *by_requests]
    if (
        len(temperatures) != width
        or (by_requests is not None and len(by_requests) <= max_batch)
        or any(len(table) <= max_batch * (width + 1) for table in tables)
    ):
        raise ValueError("DSpark calibration table is incomplete")
    if any(
        type(x) not in (int, float) or not math.isfinite(x) or x <= 0
        for values in (temperatures, *tables)
        for x in values
    ):
        raise ValueError("DSpark calibration values must be finite and positive")
    if monotone and any(b > a for table in tables for a, b in pairwise(table)):
        raise ValueError(
            "DSpark SPS must be monotone non-increasing unless "
            "scheduler_search is global"
        )


def load_calibration(config, device):
    path = config.dspark.calibration_profile
    profile = json.loads(Path(path).read_text())
    validate_calibration(
        profile,
        calibration_identity(config, device),
        width=config.speculative_config.num_speculative_tokens,
        max_batch=config.max_num_seqs,
        monotone=config.dspark.scheduler_search != "global",
    )
    table = profile.get("sps_by_requests", profile["sps_table"])
    return (
        torch.tensor(table, dtype=torch.float32, device=device),
        torch.tensor(profile["sts_temperatures"], dtype=torch.float32, device=device),
    )
