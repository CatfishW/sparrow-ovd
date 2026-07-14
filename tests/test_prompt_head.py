import io

import pytest
import torch

from sparrow_ovd.modeling import DynamicPromptHead


def _inputs(
    *,
    batch_size: int = 2,
    region_count: int = 5,
    vocabulary_size: int = 11,
    embedding_dim: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(7)
    regions = torch.randn(batch_size, region_count, embedding_dim, generator=generator)
    prompts = torch.randn(batch_size, vocabulary_size, embedding_dim, generator=generator)
    objectness = torch.randn(batch_size, region_count, generator=generator)
    quality = torch.randn(batch_size, region_count, 1, generator=generator)
    return regions, prompts, objectness, quality


def test_dense_and_chunked_vocabulary_scores_match() -> None:
    regions, prompts, objectness, quality = _inputs()
    head = DynamicPromptHead(8, adapter_rank=4)

    dense = head(regions, prompts, objectness, quality)
    chunked = head.score_chunked(
        regions,
        prompts,
        objectness,
        quality,
        chunk_size=3,
    )

    torch.testing.assert_close(chunked, dense, rtol=1e-6, atol=1e-7)
    assert dense.shape == (2, 5, 11)
    assert bool(((dense >= 0) & (dense <= 1)).all())


def test_dense_scoring_propagates_gradients() -> None:
    regions, prompts, objectness, quality = _inputs()
    regions.requires_grad_()
    prompts.requires_grad_()
    objectness.requires_grad_()
    quality.requires_grad_()
    head = DynamicPromptHead(8, adapter_rank=4)

    head(regions, prompts, objectness, quality).square().mean().backward()

    for value in (regions, prompts, objectness, quality):
        assert value.grad is not None
        assert bool(torch.isfinite(value.grad).all())
        assert bool((value.grad != 0).any())
    for parameter in head.parameters():
        assert parameter.grad is not None
        assert bool(torch.isfinite(parameter.grad).all())


def test_unbatched_and_singleton_prompt_matrices_broadcast() -> None:
    regions, batched_prompts, objectness, quality = _inputs()
    shared_prompts = batched_prompts[0]
    head = DynamicPromptHead(8, adapter_rank=2)

    unbatched = head(regions, shared_prompts, objectness, quality)
    singleton = head(regions, shared_prompts.unsqueeze(0), objectness, quality)
    explicit = head(
        regions,
        shared_prompts.unsqueeze(0).expand(regions.shape[0], -1, -1),
        objectness,
        quality,
    )

    torch.testing.assert_close(unbatched, singleton)
    torch.testing.assert_close(unbatched, explicit)


def test_fixed_topk_is_stable_and_padded() -> None:
    head = DynamicPromptHead(3, adapter_rank=1, adapter_scale=0.0, top_k=4)
    regions = torch.eye(3).unsqueeze(0)
    prompts = torch.eye(3)
    objectness = torch.zeros(1, 3)
    quality = torch.zeros(1, 3)
    boxes = torch.tensor([[[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 2.0, 2.0], [2.0, 2.0, 3.0, 3.0]]])

    first = head.predict_fixed_topk(boxes, regions, prompts, objectness, quality)
    second = head.predict_fixed_topk(boxes, regions, prompts, objectness, quality)

    assert torch.equal(first.region_indices, torch.tensor([[0, 1, 2, -1]]))
    assert torch.equal(first.labels, torch.tensor([[0, 1, 2, -1]]))
    assert torch.equal(first.valid, torch.tensor([[True, True, True, False]]))
    assert first.boxes.shape == (1, 4, 4)
    assert first.scores.shape == (1, 4)
    assert first.scores[0, -1] == 0
    assert torch.equal(first.boxes, second.boxes)
    assert torch.equal(first.scores, second.scores)
    assert torch.equal(first.labels, second.labels)


@pytest.mark.parametrize(
    ("mutation", "error", "message"),
    [
        (lambda values: (values[0][0], *values[1:]), ValueError, "region_embeddings"),
        (
            lambda values: (values[0], values[1][..., :-1], *values[2:]),
            ValueError,
            "prompt embedding width",
        ),
        (
            lambda values: (values[0], values[1][:1].expand(3, -1, -1), *values[2:]),
            ValueError,
            "prompt batch",
        ),
        (
            lambda values: (values[0], values[1], values[2][:, :-1], values[3]),
            ValueError,
            "objectness_logits",
        ),
        (
            lambda values: (
                values[0],
                values[1].masked_fill(
                    torch.arange(values[1].numel()).reshape_as(values[1]) == 0,
                    float("nan"),
                ),
                *values[2:],
            ),
            ValueError,
            "finite",
        ),
    ],
)
def test_invalid_score_inputs_are_rejected(mutation, error, message: str) -> None:
    head = DynamicPromptHead(8, adapter_rank=4)
    values = _inputs()
    with pytest.raises(error, match=message):
        head(*mutation(values))


def test_invalid_chunk_and_box_shapes_are_rejected() -> None:
    head = DynamicPromptHead(8, adapter_rank=4)
    regions, prompts, objectness, quality = _inputs()
    with pytest.raises(ValueError, match="chunk_size"):
        head.score_chunked(regions, prompts, objectness, quality, chunk_size=0)
    with pytest.raises(ValueError, match="boxes"):
        head.predict_fixed_topk(
            torch.zeros(2, 4, 4),
            regions,
            prompts,
            objectness,
            quality,
        )


def test_onnx_runtime_export_matches_eager() -> None:
    onnx = pytest.importorskip("onnx", reason="install the export extra")
    ort = pytest.importorskip("onnxruntime", reason="install the export extra")

    regions, prompts, objectness, quality = _inputs(
        batch_size=1,
        region_count=4,
        vocabulary_size=7,
    )
    head = DynamicPromptHead(8, adapter_rank=4).eval()
    with torch.no_grad():
        expected = head(regions, prompts, objectness, quality)

    buffer = io.BytesIO()
    torch.onnx.export(
        head,
        (regions, prompts, objectness, quality),
        buffer,
        input_names=["regions", "prompts", "objectness", "quality"],
        output_names=["scores"],
        dynamic_axes={
            "regions": {0: "batch", 1: "regions"},
            "prompts": {0: "batch", 1: "vocabulary"},
            "objectness": {0: "batch", 1: "regions"},
            "quality": {0: "batch", 1: "regions"},
            "scores": {0: "batch", 1: "regions", 2: "vocabulary"},
        },
        opset_version=18,
        dynamo=False,
    )
    model_bytes = buffer.getvalue()
    model = onnx.load_from_string(model_bytes)
    onnx.checker.check_model(model)

    session = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    for runtime_inputs, eager_scores in (
        ((regions, prompts, objectness, quality), expected),
        (
            _inputs(batch_size=2, region_count=3, vocabulary_size=5),
            None,
        ),
    ):
        runtime_regions, runtime_prompts, runtime_objectness, runtime_quality = runtime_inputs
        if eager_scores is None:
            with torch.no_grad():
                eager_scores = head(
                    runtime_regions,
                    runtime_prompts,
                    runtime_objectness,
                    runtime_quality,
                )
        (actual,) = session.run(
            ["scores"],
            {
                "regions": runtime_regions.numpy(),
                "prompts": runtime_prompts.numpy(),
                "objectness": runtime_objectness.numpy(),
                "quality": runtime_quality.numpy(),
            },
        )
        torch.testing.assert_close(
            torch.from_numpy(actual),
            eager_scores,
            rtol=1e-5,
            atol=1e-6,
        )
