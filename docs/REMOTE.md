# Remote execution

The default target is `benwulab-remote`, staged at
`/data/benwulab/sparrow-ovd`. The launcher avoids the host's nearly-full root
filesystem and never stops existing services.

Its gates are:

1. bounded, read-only SSH readiness probe;
2. a remote advisory lock held across the complete shared-checkout transaction;
3. rejection if another `sparrow-*` tmux job owns the shared checkout;
4. rsync of the clean Git checkout, preserving `.git` and excluding data,
   environments, runs, caches, and model artifacts;
5. exact source-commit and staged-config SHA-256 verification;
6. pinned CUDA/PyTorch, Ultralytics, and CLIP dependency verification;
7. strict data, asset, checkpoint, disk, GPU, and Git preflight;
8. execution of that same immutable config in a detached `tmux` session.

The CLI exposes structured config, environment profile, session name, and a validated
Stage 1 checkpoint path. It does not accept arbitrary shell commands or unreviewed
remote overrides.

## Probe and smoke

```bash
uv run sparrow remote-probe --host benwulab-remote

uv run sparrow remote-launch \
  configs/train/00_remote_gpu_smoke.yaml \
  --host benwulab-remote \
  --env-mode inherited-cu128
```

`inherited-cu128` creates `.venv-inherited-cu128` with the host's verified
PyTorch 2.9.1+cu128 packages. `isolated-cu128` installs the same explicit
PyTorch/CUDA wheels into `.venv-isolated-cu128`. Both live below `/data`, refresh the
editable project and pinned train extra without re-resolving Torch, reassert the exact
CUDA wheels on every setup, set `YOLO_AUTOINSTALL=false`, and verify CUDA 12.8,
Ultralytics 8.4.95, and the pinned CLIP module.

Inspect a live or completed smoke:

```bash
ssh benwulab-remote 'tmux ls || true'
ssh benwulab-remote \
  'tail -n 100 /data/benwulab/sparrow-ovd/runs/remote/sparrow-00_remote_gpu_smoke/train.log'
ssh benwulab-remote \
  'cat /data/benwulab/sparrow-ovd/runs/remote/sparrow-00_remote_gpu_smoke/exit-code'
```

After a stopped or failed run has written a schema-v2 `last.pt` sidecar, resume only
through the validated path:

```bash
uv run sparrow remote-launch \
  configs/train/00_remote_gpu_smoke.yaml \
  --host benwulab-remote \
  --resume
```

`--resume` selects the newest checkpoint whose experiment, resolved config, resolved
data, copied data-evidence digests, and clean producer Git commit all match the current
checkout. An explicit resume checkpoint must be an absolute `.pt` path below remote
`/data`. Inference-stripped or already-complete checkpoints are rejected before tmux
creation.

## Full stages

Data must already exist under
`/data/benwulab/sparrow-ovd/datasets`, including its hashed manifests. The pinned
MobileCLIP2 file must be staged at
`/data/benwulab/sparrow-ovd/artifacts/mobileclip2_b.ts`; rsync preserves that excluded
artifact directory.

Stage 1:

```bash
uv run sparrow remote-launch \
  configs/train/01_yolo26s_objects365.yaml \
  --host benwulab-remote \
  --env-mode isolated-cu128
```

Stage 2 binds the checkpoint path identically in preflight, training, and
`launch.json`:

```bash
uv run sparrow remote-launch \
  configs/train/02_yoloe26s_text.yaml \
  --host benwulab-remote \
  --env-mode isolated-cu128 \
  --weights /data/benwulab/sparrow-ovd/runs/train/yolo26s-objects365v1-public-approx/weights/best.pt
```

The full stages fail before tmux creation until all data/asset/provenance gates pass and
both GPUs each have at least the configured 32 GiB free. This is intentional. No
dataset or model is downloaded by a training process.

For the complete one-GPU nano schedule, use the separately reviewed nano configs:

```bash
uv run sparrow remote-launch \
  configs/train/01_yolo26n_objects365_1gpu_full.yaml \
  --host benwulab-remote \
  --env-mode inherited-cu128

uv run sparrow remote-launch \
  configs/train/02_yoloe26n_text_1gpu_full.yaml \
  --host benwulab-remote \
  --env-mode inherited-cu128 \
  --weights /data/benwulab/sparrow-ovd/runs/train/\
yolo26n-objects365v1-public-approx-1gpu-full/weights/best.pt
```

These configs require 20 GiB free on GPU 1 and use batch 8 to retain memory headroom
when the host's existing inference services are present. They do not stop, restart, or
reconfigure those services. A bounded CUDA smoke must pass after every source or
environment change before a full-data session is created.
