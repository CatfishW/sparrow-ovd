# SPARROW-OVD

[![CI](https://github.com/CatfishW/sparrow-ovd/actions/workflows/ci.yml/badge.svg)](https://github.com/CatfishW/sparrow-ovd/actions/workflows/ci.yml)

SPARROW-OVD is a reproducible research harness for efficient open-vocabulary object
detection. This `0.2` reconstruction replaces a prose-only prototype whose generated
source artifacts were not available in this workspace. It does **not** claim continuity
with the earlier ephemeral commit, pretrained SPARROW weights, or state-of-the-art
results.

The executable baseline uses the public YOLOE-26 implementation in Ultralytics 8.4.95.
The repository adds immutable data/checkpoint provenance, fail-fast compute and leakage
checks, resumable remote launch, a strict comparison registry, and an isolated dynamic
prompt-head ablation.

Primary references: [DINO-X](https://arxiv.org/abs/2411.14347),
[Grounding DINO 1.5](https://arxiv.org/abs/2405.10300),
[YOLO26](https://arxiv.org/abs/2606.03748), and the
[Ultralytics implementation](https://github.com/ultralytics/ultralytics).

## What is implemented

- Real YOLO/YOLOE training is delegated to pinned Ultralytics 8.4.95.
- Stage 1 performs Objects365-v1 detector pretraining. Stage 2 is explicitly a
  **raw-public-data approximation** using Objects365-v1, GQA-no-COCO, and Flickr30k.
- The approximation exposes the paper's public S-scale hyperparameters, but public
  8.4.95 hard-codes MuSGD weights `0.2/1.0` instead of the paper's internal
  `0.5/0.5`, and this repository does not reproduce the unpublished 4,585-class
  annotation-refinement engine. Those differences are written into every manifest.
- COCO, LVIS, ODinW, and DINO-X protocols are represented by 46 validated registry
  records. YOLOE bbox evaluation is implemented for COCOeval and LVIS v1 Fixed AP, with
  exact official split identities, E2E/NMS separation, protocol-bound output caps,
  completed-checkpoint provenance, local MobileCLIP2 hashing, installed prompt-tensor
  attestation, and a full image-content index. ODinW/custom runs require their own bound
  non-official protocol manifest. The registry is **not** an evaluator for every task.
- `DynamicPromptHead` supports runtime prompt matrices, exact chunked scoring,
  low-rank adaptation, quality fusion, and fixed top-k output. It has a real optional
  ONNX/ONNX Runtime export-parity test, but is not yet wired into YOLOE training.
- There are no SPARROW checkpoints or measured SPARROW AP, latency, or power results.
- The repository ships the complete AGPL-3.0 text and does not vendor Ultralytics
  source. Ultralytics also offers a commercial Enterprise license.

## Quick start

```bash
uv venv --python 3.11
uv sync --extra dev --extra export

uv run sparrow catalog --compared-by Grounding-DINO
uv run sparrow preflight configs/train/00_smoke.yaml
uv run sparrow train configs/train/00_smoke.yaml --dry-run
uv run pytest -q
```

The original `configs/datasets/benchmark_matrix.yaml` entry point and
`--compared_by` spelling remain supported for compatibility with the earlier command
examples.

The base environment pins the Ultralytics CLIP tokenizer fork and Pillow versions.
Evaluation additionally requires an explicitly supplied local `mobileclip2_b.ts` and
expected SHA-256; runtime installation and weight downloads are disabled.

A one-epoch CPU smoke lives at `configs/train/00_smoke.yaml`; the bounded CUDA smoke is
`configs/train/00_remote_gpu_smoke.yaml`.

## Staged research run

The full run never auto-downloads a dataset or silently substitutes COCO-trained
weights. It requires curated dataset manifests whose artifact hashes and identities are
copied into run provenance.

```bash
uv sync --extra dev --extra train
export SPARROW_DATA_ROOT=/absolute/datasets
export SPARROW_RUN_ROOT=/absolute/runs

# Stage 1: Objects365-v1 public-package approximation.
uv run sparrow preflight configs/train/01_yolo26s_objects365.yaml --strict
uv run sparrow train configs/train/01_yolo26s_objects365.yaml --strict

# Stage 2: raw-public text-prompt approximation.
export SPARROW_OBJECTS365_WEIGHTS=/absolute/runs/yolo26s-objects365v1-public-approx/weights/best.pt
export SPARROW_MOBILECLIP2_WEIGHTS=/absolute/artifacts/mobileclip2_b.ts
uv run sparrow preflight configs/train/02_yoloe26s_text.yaml --strict
uv run sparrow train configs/train/02_yoloe26s_text.yaml --strict
```

See [data preparation](docs/DATA_PREPARATION.md),
[training contract](docs/TRAINING.md), [benchmark scope](docs/BENCHMARKS.md), and
[remote execution](docs/REMOTE.md).

## Remote launch

The launcher holds a remote transaction lock, stages only a clean Git checkout below
`/data`, verifies the source commit, config digest, and pinned environment, runs the
same config through strict preflight and training, and then starts an idempotent `tmux`
job. It accepts no raw remote shell command.

```bash
uv run sparrow remote-probe --host benwulab-remote
uv run sparrow remote-launch \
  configs/train/00_remote_gpu_smoke.yaml \
  --host benwulab-remote \
  --env-mode inherited-cu128
```

For Stage 2, pass the already-validated Stage 1 checkpoint path on the remote `/data`
filesystem:

```bash
uv run sparrow remote-launch \
  configs/train/02_yoloe26s_text.yaml \
  --host benwulab-remote \
  --weights /data/benwulab/sparrow-ovd/runs/train/yolo26s-objects365v1-public-approx/weights/best.pt
```

The full recipe is designed to fail preflight while data, hashed MobileCLIP2 weights,
a provenance-valid Stage 1 checkpoint, or safe GPU headroom are absent. The launcher
does not stop or alter unrelated GPU services.

## Research claims policy

A target is not a result. A result enters the ledger only with a Git commit, resolved
configuration, checkpoint hash, copied dataset/prompt evidence, raw predictions,
official evaluator output, environment manifest, and hardware trace. DINO-X and
Grounding DINO API figures are reference points, not reproduced local checkpoints.
