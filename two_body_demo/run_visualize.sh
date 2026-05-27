#!/usr/bin/env bash
# このスクリプトのあるディレクトリに移動してから可視化を実行する
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${PYTHON:-python}"
exec "$PYTHON" visualize_two_body.py "$@"
