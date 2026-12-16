#!/bin/sh
# Download the model files into /models. Run through compose:
#
#   docker compose --profile download run --rm models
#
#   DOWNLOAD      qwen, inkling or all                               (default qwen)
#   QWEN_QUANT    Unsloth quant folder                               (default UD-IQ3_XXS)
#   INKLING_FILE  Strata pack for Inkling-2-Mini                     (default Inkling-2-Mini-SQv2-20.strata)
#   HF_TOKEN      Hugging Face token, only if a repository needs one
set -eu

DOWNLOAD="${DOWNLOAD:-qwen}"
QWEN_QUANT="${QWEN_QUANT:-UD-IQ3_XXS}"
INKLING_FILE="${INKLING_FILE:-Inkling-2-Mini-SQv2-20.strata}"
# The commit Strata v0.2.33 pins for its Inkling packs (terminal/strata_control/inkling_family.py).
INKLING_REPO=strata-engine/Inkling-2-Mini-Strata
INKLING_REVISION=5623ceb47d7a01db827460ce1c23e7818a75661b

export HF_HUB_DISABLE_XET=1
pip install --no-cache-dir -q huggingface_hub

qwen() {
  # Two calls on purpose: hf ignores --include when a file name is also given.
  hf download unsloth/Qwen3.8-Flash-Next-GGUF --include "${QWEN_QUANT}/*" --local-dir /models
  # The vision encoder (0.9 GB), for image input.
  hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF mmproj-Qwen3.8-Flash-Next-BF16.gguf --local-dir /models/mmproj
}

inkling() {
  hf download "$INKLING_REPO" "$INKLING_FILE" Inkling-2-Mini-Vision-v2.strata \
    --revision "$INKLING_REVISION" --local-dir /models/inkling
}

case "$DOWNLOAD" in
  qwen) qwen ;;
  inkling) inkling ;;
  all) qwen; inkling ;;
  *) echo "DOWNLOAD must be qwen, inkling or all (got '$DOWNLOAD')" >&2; exit 1 ;;
esac
echo "download done:"
du -sh /models/* 2>/dev/null || true
