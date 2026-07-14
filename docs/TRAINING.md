# Training contract

## Reproduction status

The two shipped research stages are deliberately named
`public-package-approximation`. They use the public Ultralytics 8.4.95 code path and
the exposed S-scale hyperparameters from the YOLO26 supplement.

They are not an exact reproduction of the internal final model:

- public 8.4.95 uses MuSGD mixture weights `muon=0.2`, `sgd=1.0`; the supplement
  reports `0.5/0.5` for S-scale pretraining;
- the final paper recipe refines all three datasets with a 4,585-class teacher, while
  this repository uses traceable raw public annotations;
- the exact internal data-engine artifacts are not published.

The actual and published optimizer coefficients plus refinement status are embedded in
the resolved config, run manifest, and checkpoint sidecars. Results from these configs
must be labeled as ablations, not official YOLOE-26 reproduction numbers.

The pinned package's public GQA instance-count constant predates the reviewed GLIP
artifact. SPARROW therefore uses a custom `GroundingDataset` only for the two configured
grounding files. It accepts 3,681,344 GQA boxes and 640,704 Flickr30k boxes only when
the complete annotation SHA-256 matches the manifest-bound official artifact; a renamed,
modified, or differently filtered file fails rather than bypassing upstream verification.

Stage 1 uses a physical batch of 64 and `nbs=128` for 150 Objects365-v1 epochs;
early stopping is disabled so an incomplete producer cannot initialize Stage 2.
Stage 2 uses batch 64, `nbs=256`, 30 epochs, MuSGD, `lr0=1.25e-3`,
`lrf=0.5`, momentum 0.9, weight decay `7e-4`, and closes mosaic for the last two
epochs.

## Required data layout

`SPARROW_DATA_ROOT` must contain prepared local data; shipped descriptors contain no
download hooks.

```text
Objects365-v1/
  images/train/
  images/val/
  labels/train/
  labels/val/
  annotations/train.json
  annotations/val.json
flickr30k/
  full_images/
  annotations/final_flickr_separateGT_train.json
gqa/
  images/
  annotations/final_mixed_train_no_coco.json
lvis/
  images/train2017/
  images/val2017/
  labels/train2017/
  labels/val2017/
  annotations/lvis_v1_val.json
  val.txt
  minival.txt
manifests/
  objects365-v1.json
  flickr30k-raw-public.json
  gqa-raw-public-no-coco.json
  lvis-v1.json
```

Preflight applies lower and upper file-count bounds to the prepared Objects365-v1 tree,
which rejects the 1.74M-image Objects365-v2 layout. It parses sample YOLO labels and
requires every LVIS val/minival image-index entry to resolve to both an image and the
corresponding `images/` to `labels/` YOLO label path. It also verifies the no-COCO and
raw-refinement identities.

Each required manifest artifact is hash-checked and its role is bound to the exact
annotation or index path consumed by the trainer. This hashes source annotations and
indexes; it does not claim to content-hash every converted image or YOLO label. Dataset
acquisition and conversion are intentionally outside remote launch because they require
hundreds of gigabytes and deliberate source/license selection.

A manifest has this shape:

```json
{
  "schema_version": 1,
  "dataset_id": "Objects365",
  "version": "v1",
  "preparation": {"annotation_format": "coco-to-yolo"},
  "counts": {"train_images": 609000},
  "artifacts": [
    {
      "role": "train_annotations",
      "path": "../Objects365-v1/annotations/train.json",
      "sha256": "<64 lowercase hex characters>"
    },
    {
      "role": "val_annotations",
      "path": "../Objects365-v1/annotations/val.json",
      "sha256": "<64 lowercase hex characters>"
    }
  ]
}
```

The count is an example; record the actual prepared split count. GQA's manifest must
set `coco_images_excluded: true` and `refinement: raw-public`. Flickr30k must set
`refinement: raw-public`. LVIS must declare `version: v1` and hash roles
`val_annotations` and `minival_index`.

The experiment config separately binds each role to its runtime path. For example:

```yaml
artifact_bindings:
  train_annotations: ${SPARROW_DATA_ROOT}/gqa/annotations/final_mixed_train_no_coco.json
```

Pointing that role at a different, even validly hashed, file fails preflight.

## Text encoder assets

Install the pinned text dependency with `uv sync --extra train`. Automatic dependency
installation is disabled during execution.

Stage 2 also requires `mobileclip2_b.ts` from the Ultralytics assets release. Set
`SPARROW_MOBILECLIP2_WEIGHTS` to that exact filename. Preflight requires SHA-256:

```text
35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f
```

## Commands

```bash
export SPARROW_DATA_ROOT=/absolute/datasets
export SPARROW_RUN_ROOT=/absolute/runs

sparrow preflight configs/train/01_yolo26s_objects365.yaml --strict
sparrow train configs/train/01_yolo26s_objects365.yaml --strict

export SPARROW_OBJECTS365_WEIGHTS=/absolute/runs/yolo26s-objects365v1-public-approx/weights/best.pt
export SPARROW_MOBILECLIP2_WEIGHTS=/absolute/artifacts/mobileclip2_b.ts
sparrow preflight configs/train/02_yoloe26s_text.yaml --strict
sparrow train configs/train/02_yoloe26s_text.yaml --strict
```

Stage 2 accepts only a Stage 1 checkpoint whose sidecar verifies its file hash,
producer experiment, Objects365-v1 training identity, COCO/LVIS exclusions, resolved
config, copied data evidence, clean producer Git commit, and completion of all 150
configured epochs. Here, exclusions describe
training data; LVIS remains the Stage 2 validation set. Resume is similarly restricted
to the exact current experiment/config/data-evidence/source-commit identity and an
unstripped checkpoint with optimizer, scaler, and EMA state. A normally completed run
is not resumable; its final `last.pt` has already reached the configured epoch and is
intentionally rejected:

```bash
sparrow train configs/train/02_yoloe26s_text.yaml --strict --resume
```

CLI overrides are allowlisted hyperparameters only. Data, model, weights,
`pretrained`, resume, project, and device cannot be replaced through `--set`.

Every accepted result must retain `resolved-config.yaml`, `resolved-data.yaml`,
`data-evidence.json`, `run-manifest.json`, checkpoint sidecars, raw predictions,
the prompt bank, official evaluator output, and a hardware trace.

## One-GPU nano full-data profile

The cost-reduced remote profile keeps the complete 150-epoch detector stage and
30-epoch text-prompt stage while changing only the compound model scale and physical
batch size:

```bash
sparrow preflight configs/train/01_yolo26n_objects365_1gpu_full.yaml --strict
sparrow train configs/train/01_yolo26n_objects365_1gpu_full.yaml --strict

export SPARROW_OBJECTS365_WEIGHTS=/absolute/runs/train/\
yolo26n-objects365v1-public-approx-1gpu-full/weights/best.pt
sparrow preflight configs/train/02_yoloe26n_text_1gpu_full.yaml --strict
sparrow train configs/train/02_yoloe26n_text_1gpu_full.yaml --strict
```

Both stages use GPU 1, AMP, batch 8, and the original nominal batch size (`nbs`) for
gradient accumulation. Nano is approximately 2.57M parameters/6.1 GFLOPs for Stage 1
and 5.06M parameters/7.3 GFLOPs for Stage 2. This reduces per-image compute by roughly
three quarters versus Small, but it does not turn more than 100 million configured
image exposures into a short run.

The exact Objects365-v1 media and raw annotation distribution used by this recipe is
registration-gated. Objects365 directs users to its academic-use portal and the
OpenDataLab CLI requires an authenticated account. Configure credentials on the
training host with `openxlab login`, then download `OpenDataLab/Objects365_v1` below
`SPARROW_DATA_ROOT`. The anonymously downloadable Objects365-v2 archive has 1.74M
training images and is deliberately rejected by the v1 count gates; it is not a silent
protocol-equivalent substitute.
