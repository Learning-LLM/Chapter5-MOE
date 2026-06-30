"""Configuration for the transformer model (V4: TP + SP + pipeline parallel)."""

import math
from dataclasses import dataclass

from . import parallel_state as mpu


def padded_vocab_size(vocab_size: int, tensor_model_parallel_size: int) -> int:
    """Round vocab up so column-parallel lm_head shards evenly across TP ranks."""
    if tensor_model_parallel_size <= 1:
        return vocab_size
    return math.ceil(vocab_size / tensor_model_parallel_size) * tensor_model_parallel_size


@dataclass
class TransformerConfig:
    vocab_size: int = 10000
    max_seq_len: int = 512
    d_model: int = 256
    num_heads: int = 8
    num_layers: int = 6
    d_ff: int = 1024
    dropout: float = 0.1
    pad_token_id: int = 0
    rope_theta: float = 10000.0
    tensor_model_parallel_size: int = 1
    pipeline_model_parallel_size: int = 1
    sequence_parallel: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
            )
        pp = self.pipeline_model_parallel_size
        if pp < 1:
            raise ValueError("pipeline_model_parallel_size must be >= 1")
        if self.num_layers % pp != 0:
            raise ValueError(
                f"num_layers ({self.num_layers}) must be divisible by "
                f"pipeline_model_parallel_size ({pp})"
            )
        if self.d_head % 2 != 0:
            raise ValueError(
                f"RoPE requires even d_head; d_model/num_heads = {self.d_head}"
            )
        tp = self.tensor_model_parallel_size
        if tp < 1:
            raise ValueError("tensor_model_parallel_size must be >= 1")
        if self.d_model % tp != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by tensor_model_parallel_size ({tp})"
            )
        if self.num_heads % tp != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by "
                f"tensor_model_parallel_size ({tp})"
            )
        if self.d_ff % tp != 0:
            raise ValueError(
                f"d_ff ({self.d_ff}) must be divisible by tensor_model_parallel_size ({tp})"
            )
        padded = padded_vocab_size(self.vocab_size, tp)
        if padded != self.vocab_size:
            self.vocab_size = padded
        elif self.vocab_size % tp != 0:
            raise ValueError(
                f"vocab_size ({self.vocab_size}) must be divisible by "
                f"tensor_model_parallel_size ({tp})"
            )

    @property
    def d_head(self) -> int:
        return self.d_model // self.num_heads

    @property
    def num_heads_per_partition(self) -> int:
        tp = mpu.get_tensor_model_parallel_world_size()
        return self.num_heads // tp

    @property
    def d_model_per_partition(self) -> int:
        tp = mpu.get_tensor_model_parallel_world_size()
        return self.d_model // tp

    @property
    def sequence_parallel_enabled(self) -> bool:
        return mpu.sequence_parallel_is_enabled()

    @property
    def num_layers_per_stage(self) -> int:
        """Transformer blocks built on the current pipeline stage."""
        pp = mpu.get_pipeline_model_parallel_world_size()
        return self.num_layers // pp
