"""Custom fused Metal / Metal 4 kernels for Qwen4-35B-A3B on Apple Silicon (MLX)."""

from .metal4_ops import (
    fused_gdn_conv_silu_normqk,
    fused_gdn_recurrent_step,
    fused_grouped_rmsnorm,
    fused_hc_inject,
    fused_hc_mix,
    fused_moe_combine_shared,
    fused_rms_norm_gated,
    fused_swiglu_split,
    patch_qwen4_fused_kernels,
    supports_fused_metal_kernels,
)

__all__ = [
    "fused_grouped_rmsnorm",
    "fused_hc_mix",
    "fused_hc_inject",
    "fused_rms_norm_gated",
    "fused_moe_combine_shared",
    "fused_gdn_conv_silu_normqk",
    "fused_gdn_recurrent_step",
    "fused_swiglu_split",
    "patch_qwen4_fused_kernels",
    "supports_fused_metal_kernels",
]
