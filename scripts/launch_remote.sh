#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
host="${1:-benwulab-remote}"
config="${2:-configs/train/00_remote_gpu_smoke.yaml}"
remote_root="${3:-/data/benwulab/sparrow-ovd}"
env_mode="${SPARROW_REMOTE_ENV_MODE:-inherited-cu128}"

exec "$root/.venv/bin/python" -c '
import json
import sys
from sparrow_ovd.remote import launch, render_launch

plan = render_launch(
    host=sys.argv[1],
    local_root=sys.argv[2],
    remote_root=sys.argv[3],
    config=sys.argv[4],
    env_mode=sys.argv[5],
)
print(json.dumps(launch(plan), indent=2, sort_keys=True))
' "$host" "$root" "$remote_root" "$config" "$env_mode"
