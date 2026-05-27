#!/usr/bin/env bash
# Simulation ルートから two_body_demo を実行する
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/two_body_demo/run_visualize.sh" "$@"
