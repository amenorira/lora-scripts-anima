"""Runtime performance primitives: attention, compilation, quantization, and offloading."""

from .attention import AttentionParams, attention, normalize_attn_mode
from .compile import (
    align_sequence_batch,
    aligned_seq_len,
    apply_cuda_optimizations,
    compile_blocks,
    compile_transformer,
    disable_linear_from_compile,
    pad_sequence_to_multiple,
)
from .offload import (
    apply_offload_and_checkpointing,
    build_block_swap_config,
    checkpointed_forward,
    configure_gradient_checkpointing,
    create_block_offloader,
    validate_offload_config,
)
from .quantize import (
    QuantMode,
    QuantizedLoadResult,
    apply_quantization_patch,
    cast_unquantized_tensors,
    detect_quant_mode,
    is_convrot_int8,
    is_fp8_scaled,
    is_quantized_model,
    load_and_apply_quantization,
    load_quantized_state_dict,
    resolve_safetensors_files,
)

__all__ = [
    "AttentionParams",
    "attention",
    "normalize_attn_mode",
    "aligned_seq_len",
    "pad_sequence_to_multiple",
    "align_sequence_batch",
    "apply_cuda_optimizations",
    "disable_linear_from_compile",
    "compile_blocks",
    "compile_transformer",
    "validate_offload_config",
    "checkpointed_forward",
    "configure_gradient_checkpointing",
    "build_block_swap_config",
    "create_block_offloader",
    "apply_offload_and_checkpointing",
    "QuantMode",
    "QuantizedLoadResult",
    "detect_quant_mode",
    "load_quantized_state_dict",
    "apply_quantization_patch",
    "cast_unquantized_tensors",
    "load_and_apply_quantization",
    "resolve_safetensors_files",
    "is_convrot_int8",
    "is_fp8_scaled",
    "is_quantized_model",
]
