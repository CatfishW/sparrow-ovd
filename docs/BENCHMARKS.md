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
