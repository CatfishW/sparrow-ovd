#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
host="${1:-benwulab-remote}"
exec "$root/.venv/bin/sparrow" remote-probe --host "$host"
