# Dataset preparation

SPARROW prepares only assets that have already been downloaded from reviewed sources.
The commands below do not accept URLs, invoke dataset download hooks, or bypass source
licenses. Keep the publisher's expected byte size and SHA-256 beside each downloaded
archive; the archive's locally observed values are not an independent identity record.
Review source identities against the [COCO download page](https://cocodataset.org/#download),
the [LVIS project](https://www.lvisdataset.org/dataset), and the pinned package's
[LVIS descriptor](https://github.com/ultralytics/ultralytics/blob/v8.4.95/ultralytics/cfg/datasets/lvis.yaml)
before acquisition.

## Verify and extract archives

Exact byte size is mandatory. SHA-256 is optional when the publisher does not provide
one, but should be supplied whenever a trusted digest is available.

```bash
uv run sparrow data-verify /data/downloads/train2017.zip \
  --expected-bytes <publisher-byte-size> \
  --sha256 <publisher-sha256>

uv run sparrow data-extract \
  /data/downloads/train2017.zip \
  /data/benwulab/sparrow-ovd/datasets/coco \
  --expected-bytes <publisher-byte-size> \
  --sha256 <publisher-sha256>
```

`data-extract` supports ZIP and TAR-family archives. It validates every member before
writing and rejects absolute paths, `..` traversal, Windows drive paths, duplicate
members, symbolic or hard links, devices, FIFOs, and other special files. Extraction
uses a sibling staging directory and refuses to overwrite an existing top-level
destination. That collision rule makes reruns explicit rather than silently mixing
two dataset identities.

## Prepare LVIS v1 validation

After `train2017/` and `val2017/` have been extracted below one COCO root, place the
reviewed official LVIS v1 val JSON and minival index at local paths and run:

```bash
DATA=/data/benwulab/sparrow-ovd/datasets

uv run sparrow data-prepare-lvis \
  --coco-root "$DATA/coco" \
  --lvis-root "$DATA/lvis" \
  --val-annotations /data/downloads/lvis_v1_val.json \
  --val-index "$DATA/lvis/val.txt" \
  --minival-index "$DATA/lvis/minival.txt" \
  --manifest "$DATA/manifests/lvis-v1.json" \
  --mode symlink
```

The default checks are exact official-release cardinalities:

- COCO train2017: 118,287 JPEG images;
- COCO val2017: 5,000 JPEG images;
- LVIS v1 val: 19,809 images, 244,707 annotations, and 1,203 categories;
- Pinned Ultralytics LVIS training val index: 19,626 label-positive images;
- Pinned Ultralytics LVIS training minival index: 4,752 label-positive images,
  all present in LVIS val.

The command validates annotation image/category references, resolves every LVIS image
to its COCO split, verifies every image exists, and preserves both supplied pinned
Ultralytics label-positive indexes byte-for-byte at `lvis/val.txt` and
`lvis/minival.txt`. Every index entry must have both an image and a YOLO label. The
resulting schema-v1 manifest binds `val_annotations`, `val_index`, and `minival_index`
to their exact SHA-256 digests and paths expected by strict preflight.

This 4,752-line training index is intentionally distinct from the 4,809-image
`lvis_v1_minival.json` annotation split used by the Fixed-AP evaluator. The latter
includes the complete evaluation image set and must not be inferred from the
label-positive training index.

`--mode symlink` is fastest and uses no duplicate image storage. `hardlink` avoids
directory symlinks but requires COCO and LVIS to share a filesystem. `copy` is the most
portable and consumes a second copy of both COCO splits. Existing materializations are
accepted only when their split file sets still match the COCO source. Count overrides
exist for focused tests or explicitly different releases; production LVIS v1 runs
should retain the defaults.

This command does not create YOLO labels. Label conversion remains a separate,
versioned preparation step whose output is checked by training preflight.

## Prepare Objects365-v1

Objects365 distribution may require registration or acceptance of publisher terms.
Acquire the v1 train/val media and COCO-format annotation JSONs directly from a
reviewed source; SPARROW deliberately has no Objects365 downloader or authentication
bypass. The preparation command accepts explicit local inputs:

```bash
export DATA=/data/benwulab/sparrow-ovd/datasets

uv run sparrow data-prepare-objects365-v1 \
  --train-annotations /data/downloads/objects365_v1_train.json \
  --val-annotations /data/downloads/objects365_v1_val.json \
  --train-image-root /data/downloads/Objects365-v1-train \
  --val-image-root /data/downloads/Objects365-v1-val \
  --descriptor configs/datasets/objects365v1_local.yaml \
  --objects365-root "$DATA/Objects365-v1" \
  --manifest "$DATA/manifests/objects365-v1.json" \
  --mode symlink
```

Each source image root may either contain the JSON `file_name` path literally (for
example, `images/v1/patch8/example.jpg`) or already be the `images/` container. A
single leading `images/` component is removed in the prepared tree while every
remaining subdirectory is preserved. The result has the layout required by the
pinned descriptor:

```text
Objects365-v1/
  images/train/v1/patch.../*.jpg
  images/val/v1/patch.../*.jpg
  labels/train/v1/patch.../*.txt
  labels/val/v1/patch.../*.txt
  annotations/train.json
  annotations/val.json
  annotations/descriptor.yaml
```

Preparation fails closed unless both JSONs contain exactly category IDs 1 through
365 with names that exactly match descriptor IDs 0 through 364. It also validates
unique positive image and annotation IDs, all annotation references, safe relative
JPEG paths, one unambiguous source file per image, decodable JPEG media, and exact
JSON/media dimensions. Bounding boxes must be numeric and finite. Non-crowd boxes are
clipped to image bounds; crowd and degenerate boxes are counted and skipped. A label
file is created for every image, including images with no surviving boxes.

The train and val JSON arrays are handled one split at a time. Annotations are
converted in their existing array without constructing a second per-image copy of the
roughly 9.6-million-annotation training set, and label output uses a bounded file-handle
cache. Each source JSON is copied exactly once to its normalized annotation path.

`symlink` uses per-image relative links and the least duplicate storage. Those links
are calculated for the final published paths, so they remain valid after staging is
renamed. `hardlink` requires the source and destination to share a filesystem. `copy`
is portable but duplicates all image bytes. All modes build in a sibling staging
directory and publish the complete tree atomically. Existing dataset or manifest
paths are collisions and are never reused or overwritten.

The emitted schema-v1 manifest binds the normalized train/val JSONs and copied class
descriptor by SHA-256. Its counts include images, input annotations, emitted boxes,
empty labels, skipped crowd boxes, and skipped degenerate boxes for both splits.

## Prepare ODinW35 evaluation manifests

The ODinW archives and GLIP metadata must already exist locally. The command does not
download data. `--odinw-root` is the extracted directory corresponding to the logical
`odinw/` prefix stored in each GLIP registration; it is not discovered by directory
name heuristics.

```bash
export DATA=/data/benwulab/sparrow-ovd/datasets

uv run sparrow data-prepare-odinw35-eval \
  --glip-root "$DATA/odinw35/glip-metadata" \
  --glip-commit 9dda9558c1ef59bb6cdc8e896e2bcab775a68ff0 \
  --odinw-root "$DATA/odinw35/components" \
  --output "$DATA/odinw35/evaluation-manifests-nms" \
  --inference-path nms
```

The pinned commit's `configs/odinw_35/_all.json` SHA-256 is
`fe0641ef5540cf0e0e0ef9622afa319f3aed8aad948bce0709ef5689434c3dbb`.
Preparation requires that exact 35-entry membership and order from the benchmark
catalog, verifies that all selected metadata files are tracked and clean at the
supplied commit, and reads each config's single `DATASETS.TEST` registration. It never
falls back to globbing for `test`, `valid`, or `mini_val` directories.

For every component, the command checks the registered annotation and image roots,
unique IDs, annotation references, bounding boxes, safe image paths, decodable media,
and JSON/media dimensions. It also verifies that GLIP's ordered
`OVERRIDE_CATEGORY` IDs match the annotation order and applies the published
`CAPTION_PROMPT` strings where present. Published whitespace is retained verbatim;
this matters for the Chess whitespace-only override and Boggle's distinct `o` and
`o ` classes.

Two defects in the downloaded official-source JSONs are normalized into new output
files without modifying the source: all 58 Chess eval records declare `2048x1372`
for decoded `2048x1371` media, and 175 self-driving eval records declare `0x0` for
decoded `1920x1200` media. Each exception is admitted only when the GLIP commit, raw
annotation SHA-256, changed-image-ID digest, count, old/new dimensions, and resulting
normalized JSON SHA-256 all match pinned rules. The index retains the raw annotation
path and hash and records every affected image ID, filename, and old/new dimensions.
Any other dimension mismatch fails closed.

The output is published atomically and contains:

```text
evaluation-manifests-nms/
  odinw35-evaluation-preparation.json
  annotations/<component-with-pinned-source-defect>.json
  protocols/<canonical-component-id>.json
  prompts/<canonical-component-id>.json
```

The index binds the GLIP commit, `_all.json`, complete config set, source annotation
and image roots, raw/normalized annotation identity, normalization ledger, and every
generated file hash. Protocol and prompt manifests bind the normalized copy when one
is required and the untouched source otherwise. Each component protocol binds
COCOeval, the selected `nms` or `e2e` path, the standard COCO 100-detection inference
cap, all annotation counts and ID digests, and the corresponding prompt protocol.
Every file has `protocol_kind: odinw` and `official_full_split: false`, so it cannot be
mistaken for a built-in official claim.

These prompt manifests reproduce public GLIP metadata. Grounding DINO 1.5's additional
manual category-name edits are unpublished, so results from these inputs are auditable
public-metadata comparisons, not exact reproductions of that proprietary prompt set.
Run the command separately into a new output directory when evaluating the other
inference path; output collisions are rejected rather than overwritten.

## Generate manifests for prepared training data

`data-manifest` is the generic schema-v1 generator used after grounding datasets such
as GQA or Flickr30k have been prepared. Objects365 uses the dedicated audited API
above. Each `--artifact ROLE=PATH` file is required and hashed. `--field` values use
YAML scalar syntax, and dotted keys create nested mappings.

GQA no-COCO raw-public preparation:

```bash
uv run sparrow data-manifest "$DATA/manifests/gqa-raw-public-no-coco.json" \
  --dataset-id GQA \
  --field refinement=raw-public \
  --field coco_images_excluded=true \
  --artifact train_annotations="$DATA/gqa/annotations/final_mixed_train_no_coco.json"
```

Flickr30k raw-public preparation:

```bash
uv run sparrow data-manifest "$DATA/manifests/flickr30k-raw-public.json" \
  --dataset-id Flickr30k \
  --field refinement=raw-public \
  --artifact train_annotations="$DATA/flickr30k/annotations/final_flickr_separateGT_train.json"
```

The manifest records annotation and index identities; it does not claim to hash every
image or converted label. Strict preflight separately checks paths, counts, sample
labels, required identity fields, artifact hashes, and exact role-to-runtime bindings.
