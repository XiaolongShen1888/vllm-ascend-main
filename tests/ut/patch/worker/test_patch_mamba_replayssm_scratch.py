# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import torch
from vllm.v1.attention.backends.mamba_attn import BaseMambaAttentionMetadataBuilder
from vllm.v1.kv_cache_interface import MambaSpec


class DummyBuilder(BaseMambaAttentionMetadataBuilder):
    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        return None


def _vllm_config():
    return SimpleNamespace(
        cache_config=SimpleNamespace(use_replayssm=True, replayssm_buffer_len=16),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=None),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3,
            max_num_new_slots_for_drafting=0,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        use_flashinfer_replayssm=False,
        num_speculative_tokens=3,
    )


def test_hybrid_mamba_layout_skips_b_cache_scratch():
    spec = MambaSpec(block_size=16, shapes=((32,),), dtypes=(torch.float32,))
    config = _vllm_config()

    builder = DummyBuilder(spec, ["mamba"], config, torch.device("cpu"))

    assert config.cache_config.use_replayssm is True
    assert builder.use_replayssm is True
    assert builder.decode_bc_pre_scratch is None
    assert builder.decode_write_pos_d.shape == (4,)
    assert builder.decode_is_flush_d.shape == (4,)


def test_mamba2_layout_keeps_b_cache_scratch():
    spec = MambaSpec(
        block_size=16,
        shapes=((1,), (2,), (3,), (4,), (5,)),
        dtypes=tuple([torch.float32] * 5),
    )

    builder = DummyBuilder(spec, ["mamba"], _vllm_config(), torch.device("cpu"))

    assert builder.use_replayssm is True
    assert builder.decode_bc_pre_scratch is not None
    assert builder.decode_bc_pre_scratch.shape[:2] == (4, 5)
