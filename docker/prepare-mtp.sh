#!/usr/bin/env bash
# Prepare Qwen3.8-Flash-Next's MTP draft layer for Strata, inside the image.
#
#   docker run --rm -v "$PWD/data:/data" --entrypoint strata-prepare-mtp strata-rocm-mi210:v0.2.33-rocm10.2.0
#
# Strata does not read the llama.cpp draft-head GGUF. Its tools download only the model's
# 31 mtp.* tensors (about 6 GB) from the original checkpoint on Hugging Face at a pinned
# revision, check each against a SHA-256, quantize the draft experts and write the runtime
# files the engine loads with --mtp. Steps from Strata's docs/ORCA.md, "Preparation".
#
#   MTP_EXPERTS   draft expert quantization: q2_0 (Strata's default) or q4_0   (default q2_0)
#   STRATA_DATA   data folder; the result goes to <data>/mtp/rt                 (default /data)
#   HF_TOKEN      Hugging Face token, only if the download requires one
#
# Takes a few minutes plus the download. Safe to run again: finished steps are skipped.
set -euo pipefail

DATA="${STRATA_DATA:-/data}"
EXPERTS="${MTP_EXPERTS:-q2_0}"
TOOLS=/opt/strata/terminal/tools
SRC="$DATA/mtp/src"
GGUF="$DATA/mtp/mtp-$EXPERTS.gguf"
RT="$DATA/mtp/rt"

mkdir -p "$SRC"
echo "[mtp] 1/4 fetching the mtp.* tensors into $SRC"
python "$TOOLS/mtp_fetch.py" fetch --family qwen3.8-flash-next --out "$SRC"
python "$TOOLS/mtp_fetch.py" verify --family qwen3.8-flash-next --out "$SRC"

if [ ! -s "$GGUF" ]; then
  echo "[mtp] 2/4 packing the draft layer ($EXPERTS experts) into $GGUF"
  python "$TOOLS/mtp_pack.py" --src "$SRC" --experts "$EXPERTS" --out "$GGUF.part"
  mv -f "$GGUF.part" "$GGUF"
else
  echo "[mtp] 2/4 $GGUF exists, skipped"
fi

echo "[mtp] 3/4 writing the runtime files into $RT"
rm -rf "$RT.part"
python "$TOOLS/mtp_rt.py" --gguf "$GGUF" --out "$RT.part"

echo "[mtp] 4/4 adding the draft vocabulary"
cp /opt/strata/terminal/data/draft_vocab.bin "$RT.part/draft_vocab.bin"
rm -rf "$RT" && mv "$RT.part" "$RT"
ls -la "$RT"
echo "[mtp] done. Restart the server: the entrypoint passes --mtp $RT when it finds these files."
