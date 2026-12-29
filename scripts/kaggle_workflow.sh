#!/usr/bin/env bash
set -euo pipefail

KERNEL_ID="harshtruth/mm-multi-granularity-al-eda"
OUT_DIR="./outputs"

case "${1:-help}" in
  push)
    kaggle kernels push -p .
    ;;
  status)
    kaggle kernels status "${KERNEL_ID}"
    ;;
  pull)
    mkdir -p "${OUT_DIR}"
    kaggle kernels output "${KERNEL_ID}" -p "${OUT_DIR}"
    ;;
  *)
    echo "Usage: $0 {push|status|pull}"
    exit 1
    ;;
esac
