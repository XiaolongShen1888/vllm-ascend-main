# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Select Ascend's GLM and Kimi KDA RecoverSSM implementations."""

from functools import wraps

from pydantic.dataclasses import rebuild_dataclass
from vllm.config import VllmConfig
from vllm.logger import logger

from vllm_ascend.models.glm5next.recoverssm_config import is_glm_recoverssm_model, validate_glm_recoverssm
from vllm_ascend.models.kimi_k3.recoverssm_config import (
    use_request_indexed_kda_recoverssm,
    validate_request_indexed_kda_recoverssm,
)
from vllm_ascend.models.qwen_gdn_recoverssm import (
    is_gdn_model,
    uses_gdn_periodic_replayssm,
    validate_qwen_gdn_periodic_replayssm,
    validate_qwen_gdn_recoverssm,
)

_original_validate = VllmConfig.validate_mamba_cached_kernel


@wraps(_original_validate)
def validate_mamba_cached_kernel(config):
    if config.cache_config.use_replayssm:
        if is_gdn_model(config):
            if uses_gdn_periodic_replayssm(config):
                validate_qwen_gdn_periodic_replayssm(config)
                # Periodic-checkpoint ReplaySSM retains the standard 2-page
                # (conv, ssm) paged cache contract and keeps ring/INT8 scratch
                # local to the operator coordinator.
                spec = config.speculative_config
                num_spec = spec.num_speculative_tokens if spec is not None else 0
                if num_spec > 0:
                    # Circular-ring speculative ReplaySSM writes the full SSM
                    # state back to HBM only once per replay window, so the
                    # per-block state snapshots required by the align cache
                    # mode cannot stay consistent with it. Fall back to the
                    # plain cache mode without prefix caching.
                    if config.cache_config.mamba_cache_mode == "align":
                        config.cache_config.mamba_cache_mode = "none"
                        config.cache_config.mamba_block_size = config.model_config.max_model_len
                        config.cache_config.enable_prefix_caching = False
                        logger.warning(
                            "Mamba cache mode is set to 'none' and prefix "
                            "caching is disabled because circular-ring "
                            "speculative ReplaySSM is incompatible with the "
                            "align cache mode.")
                config.cache_config.use_kda_recoverssm = False
                return config
            validate_qwen_gdn_recoverssm(config)
            # Upstream's historical name selects the generic RecoverSSMState
            # lifecycle as well as single-slot metadata, not a particular kernel.
            config.cache_config.use_kda_recoverssm = True
            return config
        if is_glm_recoverssm_model(config):
            validate_glm_recoverssm(config)
            config.cache_config.use_kda_recoverssm = True
            return config
    if use_request_indexed_kda_recoverssm(config):
        validate_request_indexed_kda_recoverssm(config)
        config.cache_config.use_kda_recoverssm = True
        return config
    return _original_validate(config)


VllmConfig.validate_mamba_cached_kernel = validate_mamba_cached_kernel
VllmConfig.__pydantic_decorators__.model_validators["validate_mamba_cached_kernel"].func = validate_mamba_cached_kernel
rebuild_dataclass(VllmConfig, force=True)
