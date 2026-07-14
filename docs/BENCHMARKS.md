# Benchmark registry

`configs/benchmarks/catalog.yaml` is a protocol registry, not evidence that SPARROW has
trained every listed task. Each record keeps dataset split, prompt mode, prediction
type, inference path, metrics, support status, reproducibility limits, and primary
sources together.

The catalog intentionally keeps these results separate:

- COCO AP, LVIS Fixed AP, and standard LVIS mask AP;
- LVIS minival and val;
- zero-shot, few-shot, full fine-tuning, and supervised auxiliary heads;
- text, visual, and prompt-free inference;
- YOLOE-26 E2E one-to-one/NMS-free and Non-E2E one-to-many/NMS paths;
- DINO-X Pro and Edge, including the Edge 640x640 and 800x1333 rows;
- integrated mask heads and detector-plus-SAM pipelines.

ODinW35, ODinW13, and SGinW25 records contain their exact component manifests and set
`require_complete: true`. The helper refuses to average missing or unexpected
components. ODinW35 follows GLIP's 35-entry `_all.json`; it includes
`plantdoc_416x416`, not the extra `plantdoc_100x100` file present in the directory.

## Bounding-box evaluation

`sparrow eval-bbox` is fail-closed: it requires a named built-in benchmark protocol or
a hash-bound custom/ODinW protocol manifest. Processing every image in an arbitrary
JSON never creates an official-full-split claim. The built-ins are:

- `yoloe26-coco-val2017-box-text-{e2e,nms}`;
- `yoloe26-lvis-v1-minival-box-text-{e2e,nms}-fixed-ap`;
- `sparrow-yoloe26-lvis-v1-val-box-text-{e2e,nms}-fixed-ap`.

Each name binds the evaluator, E2E or NMS path, prompt protocol, and 300 detections per
image used by the YOLOE-26 catalog rows. The runner verifies the exact annotation file,
image/annotation/category counts, and canonical SHA-256 of the sorted image and category
IDs before loading the model:

| Split | Counts: images / annotations / categories | Annotation SHA-256 | Image-ID SHA-256 |
|---|---:|---|---|
| COCO val2017 | 5,000 / 36,781 / 80 | `e8c7f790...10b6f` | `da6fc732...25190` |
| LVIS v1 minival | 4,809 / 50,672 / 1,203 | `02301f6c...b55ce` | `f17d1b18...b6685c` |
| LVIS v1 val | 19,809 / 244,707 / 1,203 | `2bf946b9...363f9` | `0ab3b933...b8dfd` |

The canonical ID digest is `SHA256(canonical_json(sorted(integer_ids)))`, where
canonical JSON uses UTF-8, sorted keys, and compact separators. Full values are stored
in the built-in protocol identity and every evaluation manifest.

COCO uses `pycocotools==2.0.11`; LVIS Fixed AP uses the official LVIS API at an exact
Git commit. The numerical identity includes NumPy plus the COCO, LVIS evaluator,
results, indexing, and compiled mask source hashes. A run writes three artifacts:

- `predictions.coco.json` or `predictions.lvis.json`: raw boxes with official,
  non-contiguous category ids;
- `metrics.coco.json` or `metrics.lvis-fixed.json`: protocol metrics and evaluator output;
- `evaluation-manifest.json`: checkpoint, config, annotation, prompt, evaluator, raw
  prediction, image-index, encoder, installed prompt tensor, and metrics hashes, plus
  exact inference settings and selected hardware. It does not query unrelated GPU
  processes.

The checkpoint must have the adjacent training-produced
`best.pt.provenance.json`. Its checkpoint hash, producer experiment, semantic resolved
config hash, clean source commit, dataset evidence, and completed epoch budget are
validated through the same provenance helper used for training-stage handoff. A public
checkpoint paired with an unrelated config is rejected.

The prompt manifest is deliberately separate from the annotations. Its category order
is the installed model class order; each entry carries the official dataset id and
canonical name. Its source object binds the annotation and prompt protocol:

```json
{
  "schema_version": 1,
  "source": {
    "annotation_sha256": "...",
    "category_count": 80,
    "category_order": "annotation-json-order",
    "generator": "sparrow prompts-from-annotations",
    "prompt_protocol": "exact-annotation-category-names"
  },
  "categories": [
    {"id": 1, "name": "person", "prompt": "person"},
    {"id": 3, "name": "car", "prompt": "car"}
  ]
}
```

The manifest must cover all categories exactly, match the current annotation SHA-256,
and use the protocol-required prompt mapping. Exact annotation names are the COCO
protocol and a clearly labeled LVIS ablation:

```bash
sparrow prompts-from-annotations \
  --annotations /data/coco/annotations/instances_val2017.json \
  --output /data/coco/prompts-val2017.json
```

The generator preserves annotation JSON category order, uses each exact `name` as its
model prompt, records and verifies the annotation SHA-256, and refuses overwrite unless
explicitly requested. Published YOLOE LVIS text evaluation instead uses synonym-expanded
names from the pinned dataset YAML:

```bash
sparrow prompts-from-dataset-yaml \
  --annotations /data/lvis/annotations/lvis_v1_minival.json \
  --dataset-yaml configs/datasets/lvis_v1_local.yaml \
  --output /data/lvis/prompts-yoloe-v1-minival.json
```

The YAML itself must match the repository-pinned SHA-256. The manifest records
`prompt_protocol: yoloe-lvis-v1-synonyms`; an exact-name LVIS manifest cannot be passed
off as the published prompt protocol and is explicitly marked
`lvis-exact-annotation-names-ablation`.

MobileCLIP2 is also explicit. Supply a local TorchScript file and its expected SHA-256.
The runner disables Ultralytics asset resolution, verifies the pinned CLIP tokenizer,
computes the prompt matrix locally, installs it through the lower-level YOLOE API, and
hashes the actual `YOLOEModel.pe` tensor before and after inference. A complete COCO NMS
run looks like:

```bash
sparrow eval-bbox /data/runs/yoloe-n/weights/best.pt \
  --config /data/runs/yoloe-n/resolved-config.yaml \
  --images /data/coco/images/val2017 \
  --annotations /data/coco/annotations/instances_val2017.json \
  --prompts /data/coco/prompts-val2017.json \
  --output /data/runs/yoloe-n/eval/coco-val2017 \
  --protocol yoloe26-coco-val2017-box-text-nms \
  --inference-path nms \
  --mobileclip2 /data/weights/mobileclip2_b.ts \
  --mobileclip2-sha256 "$MOBILECLIP2_SHA256" \
  --device 0 --imgsz 640 --batch 16 --half
```

Every image is decoded, checked against annotation width/height, content-hashed, and
bound into a canonical image-index digest before model loading. Partial model output is
rejected. The default confidence is `0.001`; COCOeval's standard IoU, recall, area, and
`[1, 10, 100]` reporting parameters remain unchanged. `--max-det`, when supplied, is
only an assertion against the protocol-bound value.

LVIS v1 detection uses federated negative-category annotations and Fixed AP; it is not
equivalent to COCOeval or standard LVIS AP. A minival E2E run is explicit:

```bash
sparrow eval-bbox /data/runs/yoloe-n/weights/best.pt \
  --config /data/runs/yoloe-n/resolved-config.yaml \
  --images /data/coco/images \
  --annotations /data/lvis/annotations/lvis_v1_minival.json \
  --prompts /data/lvis/prompts-yoloe-v1-minival.json \
  --output /data/runs/yoloe-n/eval/lvis-v1-minival-fixed \
  --protocol yoloe26-lvis-v1-minival-box-text-e2e-fixed-ap \
  --inference-path e2e \
  --mobileclip2 /data/weights/mobileclip2_b.ts \
  --mobileclip2-sha256 "$MOBILECLIP2_SHA256" \
  --device 0 --imgsz 640 --batch 16 --half
```

Select the corresponding named val protocol for the full LVIS validation JSON. Fixed AP
retains the top 10,000 detections per category over the verified split and disables the
LVIS evaluator's per-image limit (`-1`).
It reports `AP`, `APr`, `APc`, and `APf` along with the other official AP summaries, and
records categories below 10,000 detections. The E2E path is asserted NMS-free and records
the supplied IoU as ignored; the NMS path records that NMS ran, its effective IoU,
Ultralytics source hash/version, and torchvision version.

ODinW and private/custom splits use `--protocol-manifest`, not an official name. The
strict schema binds dataset label, `e2e` or `nms`, evaluator, max detections, prompt
protocol, annotation SHA-256, all three counts, and image/category-ID digests. It must
declare `protocol_kind: odinw` or `custom` and `official_full_split: false`; custom files
are categorically unable to mint an official claim.

For ODinW35, generate all 35 component protocol and source-bound prompt manifests from
the pinned GLIP checkout with `sparrow data-prepare-odinw35-eval`; see
[Dataset preparation](DATA_PREPARATION.md#prepare-odinw35-evaluation-manifests). The
generator consumes only the canonical `_all.json` membership and each config's explicit
evaluation registration. It binds the public GLIP prompt metadata, not Grounding DINO
1.5's unpublished manual category-name refinements.

```json
{
  "schema_version": 1,
  "protocol_id": "odinw-aquarium-test-nms",
  "protocol_kind": "odinw",
  "official_full_split": false,
  "dataset": {"name": "Aquarium", "version": "ODinW", "split": "test"},
  "evaluation": {
    "evaluator": "coco",
    "inference_path": "nms",
    "max_detections": 300,
    "prompt_protocol": "odinw-published-category-order"
  },
  "annotation_identity": {
    "annotation_sha256": "<64 lowercase hex>",
    "image_count": 63,
    "annotation_count": 640,
    "category_count": 7,
    "image_ids_sha256": "<64 lowercase hex>",
    "category_ids_sha256": "<64 lowercase hex>"
  }
}
```

Pass that file with `--protocol-manifest ... --inference-path nms`; the explicit CLI
path must match the file. A source-bound prompt manifest and the same MobileCLIP2 and
checkpoint-provenance inputs remain mandatory.

The pinned sources are the official [LVIS API at commit
`7d7f07d`](https://github.com/lvis-dataset/lvis-api/blob/7d7f07def11da91f8b2710ce352c62a78fd5a7ad/lvis/eval.py),
the public [Fixed AP reference at commit
`87dcb5e`](https://github.com/achalddave/large-vocab-devil/blob/87dcb5e072914bce47c8c795312950e75c14d4cf/scripts/evaluate_ap_fixed.py),
and the matching [YOLOE Fixed AP tool at commit
`40cd606`](https://github.com/THU-MIG/yoloe/blob/40cd606cabdbe2b566d6f14a6b162c89206e9a1b/tools/eval_fixed_ap.py).
Their commit and source hashes are stored in every LVIS evaluation manifest.

Known source limitations are data, not footnotes hidden in prose. In particular:

- Grounding DINO 1.5's manual ODinW category-name edits are unpublished.
- Its few-shot API table does not say ODinW13 versus ODinW35 and does not publish the
  three split seeds, so the records use `ODinW-unspecified` and are marked
  unreproducible.
- DINO-X training weights and Grounding-100M are not public; pose and language-head
  protocols are registry-only.
- YOLOE-26's mask table does not identify the E2E versus NMS detection path, so the
  registry does not invent that distinction.
- Visual-prompt runs must save a versioned reference-image and exemplar-box manifest.

## Python helpers

```python
from sparrow_ovd.catalog import aggregate_components, filter_protocols, get_protocol, load_catalog

catalog = load_catalog()
yoloe_protocols = filter_protocols(catalog, compared_by="YOLO26")
odinw35 = get_protocol(catalog, "gdino15-odinw35-box-zero-shot")

# `per_dataset_ap` must contain exactly the 35 canonical component ids.
mean_ap = aggregate_components(odinw35, per_dataset_ap)
```

`load_catalog()` uses safe YAML parsing with duplicate-key detection and strict schema
validation. `filter_protocols()` also accepts task, dataset, and capability filters.
