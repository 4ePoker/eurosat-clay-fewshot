#!/usr/bin/env bash
# Fetch the Clay v1.5 backbone: source code + pretrained checkpoint.
# Clay is distributed as a source repository plus a weights checkpoint, not as a
# PyPI package, so it is installed separately from requirements.txt.
set -euo pipefail
cd "$(dirname "$0")"

# 1) Model source -> installed into the active environment as the `claymodel` package
if [ ! -d clay-model ]; then
  git clone --depth 1 https://github.com/Clay-foundation/model clay-model
fi
pip install -e clay-model

# 2) Pretrained checkpoint (~5 GB)
if [ ! -f clay-v1.5.ckpt ]; then
  wget -O clay-v1.5.ckpt \
    https://huggingface.co/made-with-clay/Clay/resolve/main/v1.5/clay-v1.5.ckpt
fi

echo
echo "Done. Expected files: clay-model/  clay-v1.5.ckpt  clay-model/configs/metadata.yaml"
