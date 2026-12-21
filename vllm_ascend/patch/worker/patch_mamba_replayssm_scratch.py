# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from vllm.v1.attention.backends.mamba_attn import BaseMambaAttentionMetadataBuilder

_original_init = BaseMambaAttentionMetadataBuilder.__init__


def _patched_init(self, kv_cache_spec, layer_names, vllm_config, device):
    cache_config = vllm_config.cache_config
    hybrid_layout = (
        cache_config.use_replayssm
        and not vllm_config.use_flashinfer_replayssm
        and len(kv_cache_spec.shapes) != 5
    )
    if not hybrid_layout:
        _original_init(self, kv_cache_spec, layer_names, vllm_config, device)
        return

    original_use_replayssm = cache_config.use_replayssm
    cache_config.use_replayssm = False
    try:
        _original_init(self, kv_cache_spec, layer_names, vllm_config, device)
    finally:
        cache_config.use_replayssm = original_use_replayssm

    self.use_replayssm = True
    scheduler_config = vllm_config.scheduler_config
    scratch_batch_size = max(
        self.decode_cudagraph_max_bs,
        scheduler_config.max_num_seqs,
    )
    self.decode_write_pos_d = torch.zeros(
        (scratch_batch_size,),
        dtype=torch.int32,
        device=device,
    )
    self.decode_is_flush_d = torch.zeros(
        (scratch_batch_size,),
        dtype=torch.int8,
        device=device,
    )


BaseMambaAttentionMetadataBuilder.__init__ = _patched_init
