"""Dynamic open-vocabulary prompt scoring ablation.

This module is deliberately independent of the repository's YOLOE training
integration. It is an ablation prototype for runtime prompt scoring, not a
claim that the head is trained by or compatible with the current trainers.

The dense ``forward`` path contains only tensor operations used by common ONNX
exporters. Eager-only finite-value checks are skipped while tracing/exporting;
shape checks still provide useful errors in normal Python execution.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class FixedTopKPredictions(NamedTuple):
    """Padded, NMS-free predictions with a static number of output slots."""

    boxes: Tensor
    scores: Tensor
    labels: Tensor
    region_indices: Tensor
    valid: Tensor


class LowRankPromptAdapter(nn.Module):
    """Apply a small residual low-rank update to runtime prompt embeddings."""

    def __init__(self, embedding_dim: int, rank: int, *, scale: float = 0.1) -> None:
        super().__init__()
        if not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        if not isinstance(rank, int) or rank <= 0:
            raise ValueError("rank must be a positive integer")
        if rank > embedding_dim:
            raise ValueError("rank cannot exceed embedding_dim")
        if not math.isfinite(scale) or scale < 0:
            raise ValueError("scale must be finite and non-negative")

        self.embedding_dim = embedding_dim
        self.rank = rank
        self.scale = float(scale)
        self.down = nn.Linear(embedding_dim, rank, bias=False)
        self.up = nn.Linear(rank, embedding_dim, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Initialize as a small, near-identity residual transformation."""

        nn.init.xavier_uniform_(self.down.weight)
        nn.init.normal_(self.up.weight, std=1e-3)

    def forward(self, prompt_embeddings: Tensor) -> Tensor:
        """Adapt prompts shaped ``[..., vocabulary, embedding_dim]``."""

        return prompt_embeddings + self.scale * self.up(self.down(prompt_embeddings))


class DynamicPromptHead(nn.Module):
    """Score image regions against a prompt matrix supplied at runtime.

    Args:
        embedding_dim: Shared region/prompt embedding width.
        adapter_rank: Bottleneck width of the residual prompt adapter.
        adapter_scale: Strength of the adapter residual branch. Set to zero for
            a strict cosine-similarity ablation.
        temperature: Initial cosine-logit temperature.
        max_logit_scale: Upper bound on the learned inverse temperature.
        eps: Epsilon used for L2 normalization.
        top_k: Default static output size for :meth:`predict_fixed_topk`.

    ``forward`` accepts region embeddings ``[B, R, D]`` and prompt embeddings
    ``[V, D]``, ``[1, V, D]``, or ``[B, V, D]``. The prompt batch is broadcast
    when absent or equal to one. Objectness and localization-quality inputs are
    logits with shape ``[B, R]`` or ``[B, R, 1]``. The returned score tensor is
    ``[B, R, V]`` and fuses all three probabilities multiplicatively.
    """

    def __init__(
        self,
        embedding_dim: int,
        adapter_rank: int = 16,
        *,
        adapter_scale: float = 0.1,
        temperature: float = 0.07,
        max_logit_scale: float = 100.0,
        eps: float = 1e-6,
        top_k: int = 100,
    ) -> None:
        super().__init__()
        if not isinstance(embedding_dim, int) or embedding_dim <= 0:
            raise ValueError("embedding_dim must be a positive integer")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not math.isfinite(max_logit_scale) or max_logit_scale <= 0:
            raise ValueError("max_logit_scale must be finite and positive")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")

        self.embedding_dim = embedding_dim
        self.max_logit_scale = float(max_logit_scale)
        self.eps = float(eps)
        self.top_k = top_k
        self.prompt_adapter = LowRankPromptAdapter(
            embedding_dim,
            adapter_rank,
            scale=adapter_scale,
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / temperature)))

    @staticmethod
    def _is_exporting() -> bool:
        if torch.jit.is_scripting() or torch.jit.is_tracing():
            return True
        return torch.onnx.is_in_onnx_export()

    @classmethod
    def _validate_finite(cls, name: str, value: Tensor) -> None:
        # Calling .item() during tracing would freeze data into the graph. The
        # deployed graph intentionally trusts its runtime to supply finite data.
        if cls._is_exporting() or value.device.type == "meta":
            return
        if not bool(torch.isfinite(value).all().item()):
            raise ValueError(f"{name} must contain only finite values")

    @staticmethod
    def _validate_float_tensor(name: str, value: Tensor) -> None:
        if not isinstance(value, Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if not value.is_floating_point():
            raise TypeError(f"{name} must have a floating-point dtype")

    def _validate_score_inputs(
        self,
        region_embeddings: Tensor,
        prompt_embeddings: Tensor,
        objectness_logits: Tensor,
        localization_quality_logits: Tensor,
    ) -> None:
        values = {
            "region_embeddings": region_embeddings,
            "prompt_embeddings": prompt_embeddings,
            "objectness_logits": objectness_logits,
            "localization_quality_logits": localization_quality_logits,
        }
        for name, value in values.items():
            self._validate_float_tensor(name, value)

        if region_embeddings.ndim != 3:
            raise ValueError("region_embeddings must have shape [B, R, D]")
        if prompt_embeddings.ndim not in (2, 3):
            raise ValueError("prompt_embeddings must have shape [V, D], [1, V, D], or [B, V, D]")
        if region_embeddings.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"region embedding width must be {self.embedding_dim}, "
                f"got {region_embeddings.shape[-1]}"
            )
        if prompt_embeddings.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"prompt embedding width must be {self.embedding_dim}, "
                f"got {prompt_embeddings.shape[-1]}"
            )
        if region_embeddings.shape[0] <= 0 or region_embeddings.shape[1] <= 0:
            raise ValueError("region_embeddings batch and region dimensions must be non-empty")
        if prompt_embeddings.shape[-2] <= 0:
            raise ValueError("prompt vocabulary must be non-empty")

        batch_size, region_count = region_embeddings.shape[:2]
        if prompt_embeddings.ndim == 3 and prompt_embeddings.shape[0] not in (1, batch_size):
            raise ValueError("prompt batch must be one or match the region batch")

        expected_prefix = (batch_size, region_count)
        for name, value in (
            ("objectness_logits", objectness_logits),
            ("localization_quality_logits", localization_quality_logits),
        ):
            valid_shape = value.shape == expected_prefix or value.shape == (*expected_prefix, 1)
            if not valid_shape:
                raise ValueError(f"{name} must have shape [B, R] or [B, R, 1]")

        reference_device = region_embeddings.device
        reference_dtype = region_embeddings.dtype
        for name, value in values.items():
            if value.device != reference_device:
                raise ValueError(f"{name} must be on {reference_device}, got {value.device}")
            if value.dtype != reference_dtype:
                raise TypeError(f"{name} must have dtype {reference_dtype}, got {value.dtype}")
            self._validate_finite(name, value)

    @staticmethod
    def _squeeze_scalar_logits(value: Tensor) -> Tensor:
        return value.squeeze(-1) if value.ndim == 3 else value

    def _score_validated(
        self,
        region_embeddings: Tensor,
        prompt_embeddings: Tensor,
        objectness_logits: Tensor,
        localization_quality_logits: Tensor,
    ) -> Tensor:
        normalized_regions = F.normalize(region_embeddings, dim=-1, eps=self.eps)
        adapted_prompts = self.prompt_adapter(prompt_embeddings)
        normalized_prompts = F.normalize(adapted_prompts, dim=-1, eps=self.eps)
        cosine_logits = torch.matmul(normalized_regions, normalized_prompts.transpose(-1, -2))
        scale = self.logit_scale.exp().clamp(max=self.max_logit_scale)
        semantic_scores = torch.sigmoid(cosine_logits * scale)

        objectness = torch.sigmoid(self._squeeze_scalar_logits(objectness_logits))
        localization_quality = torch.sigmoid(
            self._squeeze_scalar_logits(localization_quality_logits)
        )
        return semantic_scores * objectness.unsqueeze(-1) * localization_quality.unsqueeze(-1)

    def forward(
        self,
        region_embeddings: Tensor,
        prompt_embeddings: Tensor,
        objectness_logits: Tensor,
        localization_quality_logits: Tensor,
    ) -> Tensor:
        """Return dense fused scores through an ONNX-friendly tensor path."""

        self._validate_score_inputs(
            region_embeddings,
            prompt_embeddings,
            objectness_logits,
            localization_quality_logits,
        )
        return self._score_validated(
            region_embeddings,
            prompt_embeddings,
            objectness_logits,
            localization_quality_logits,
        )

    def score_chunked(
        self,
        region_embeddings: Tensor,
        prompt_embeddings: Tensor,
        objectness_logits: Tensor,
        localization_quality_logits: Tensor,
        *,
        chunk_size: int,
    ) -> Tensor:
        """Score vocabulary slices exactly, then concatenate in original order.

        Chunking changes peak ``[B, R, V]`` intermediate memory without changing
        the scoring function. It remains differentiable with respect to every
        input and adapter parameter.
        """

        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        self._validate_score_inputs(
            region_embeddings,
            prompt_embeddings,
            objectness_logits,
            localization_quality_logits,
        )
        vocabulary_size = prompt_embeddings.shape[-2]
        if chunk_size >= vocabulary_size:
            return self._score_validated(
                region_embeddings,
                prompt_embeddings,
                objectness_logits,
                localization_quality_logits,
            )

        chunks: list[Tensor] = []
        for start in range(0, vocabulary_size, chunk_size):
            stop = min(start + chunk_size, vocabulary_size)
            prompt_chunk = (
                prompt_embeddings[start:stop]
                if prompt_embeddings.ndim == 2
                else prompt_embeddings[:, start:stop]
            )
            chunks.append(
                self._score_validated(
                    region_embeddings,
                    prompt_chunk,
                    objectness_logits,
                    localization_quality_logits,
                )
            )
        return torch.cat(chunks, dim=-1)

    def predict_fixed_topk(
        self,
        boxes: Tensor,
        region_embeddings: Tensor,
        prompt_embeddings: Tensor,
        objectness_logits: Tensor,
        localization_quality_logits: Tensor,
        *,
        top_k: int | None = None,
    ) -> FixedTopKPredictions:
        """Select one class per region and return deterministic NMS-free slots.

        Stable descending sorting makes tied region scores prefer the lower
        region index. Tied class scores similarly prefer the lower prompt index
        via ``Tensor.max``. If fewer than ``top_k`` regions exist, invalid slots
        are padded with zero boxes/scores and ``-1`` indices.
        """

        output_size = self.top_k if top_k is None else top_k
        if not isinstance(output_size, int) or isinstance(output_size, bool) or output_size <= 0:
            raise ValueError("top_k must be a positive integer")
        self._validate_float_tensor("boxes", boxes)
        if boxes.ndim != 3 or boxes.shape[-1] != 4:
            raise ValueError("boxes must have shape [B, R, 4]")
        if boxes.shape[:2] != region_embeddings.shape[:2]:
            raise ValueError("boxes batch and region dimensions must match region_embeddings")
        if boxes.device != region_embeddings.device:
            raise ValueError("boxes and region_embeddings must be on the same device")
        if boxes.dtype != region_embeddings.dtype:
            raise TypeError("boxes and region_embeddings must have the same dtype")
        self._validate_finite("boxes", boxes)

        fused_scores = self.forward(
            region_embeddings,
            prompt_embeddings,
            objectness_logits,
            localization_quality_logits,
        )
        best_scores, best_labels = fused_scores.max(dim=-1)
        order = torch.argsort(best_scores, dim=-1, descending=True, stable=True)
        selected_count = min(output_size, region_embeddings.shape[1])
        selected_regions = order[:, :selected_count]
        selected_scores = best_scores.gather(1, selected_regions)
        selected_labels = best_labels.gather(1, selected_regions)
        selected_boxes = boxes.gather(
            1,
            selected_regions.unsqueeze(-1).expand(-1, -1, boxes.shape[-1]),
        )
        valid = torch.ones_like(selected_scores, dtype=torch.bool)

        padding = output_size - selected_count
        if padding:
            batch_size = boxes.shape[0]
            selected_boxes = torch.cat(
                [selected_boxes, boxes.new_zeros((batch_size, padding, 4))], dim=1
            )
            selected_scores = torch.cat(
                [selected_scores, best_scores.new_zeros((batch_size, padding))], dim=1
            )
            index_padding = selected_regions.new_full((batch_size, padding), -1)
            selected_labels = torch.cat([selected_labels, index_padding], dim=1)
            selected_regions = torch.cat([selected_regions, index_padding], dim=1)
            valid = torch.cat(
                [valid, torch.zeros((batch_size, padding), dtype=torch.bool, device=boxes.device)],
                dim=1,
            )

        return FixedTopKPredictions(
            boxes=selected_boxes,
            scores=selected_scores,
            labels=selected_labels,
            region_indices=selected_regions,
            valid=valid,
        )
