#!/usr/bin/env bash
# Start one Strata server on one GPU. Everything is set through environment variables;
# compose.yaml fills them in from .env.
#
# Common
#   MODEL            qwen3.8-flash-next (default) or inkling-2-mini
#   CTX_SIZE         context size in tokens               (default: 262144 for Qwen, 32768 for Inkling)
#   MODEL_ALIAS      model name clients see               (default: per model)
#   STRATA_DATA      folder for packs, draft layer, logs  (default /data)
#   API_KEY_FILE     file holding the API key             (default /run/secrets/api_key)
#   STRATA_NAME      name of this instance's log file     (default: the container's host name)
#   STRATA_REASONING_EFFORT         thinking level for requests that name none: none, low, medium, high
#   STRATA_REASONING_BUDGET_TOKENS  most thinking tokens before the server makes the model answer
#   STRATA_EXTRA_ARGS               extra engine options, space-separated
#
# Qwen3.8-Flash-Next
#   MODEL_SHARD1     first shard, e.g. /models/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf
#   STRATA_KV        KV cache storage: int8, fp16, q4_0 or k8v4        (default int8)
#   STRATA_SPEC      verify window: tokens checked ahead at once       (default 4)
#   STRATA_MTP       auto: use the MTP draft layer in <data>/mtp/rt when it is there; off: never (default auto)
#   STRATA_CONVERSATION_CACHE_MIB  RAM for parked conversations, MiB; 0 = off (default 8192)
#   STRATA_VISION    image input: gpu, cpu or off                      (default gpu)
#   MMPROJ_FILE      vision encoder (default /models/mmproj/mmproj-Qwen3.8-Flash-Next-BF16.gguf)
#
# Inkling-2-Mini (EXPERIMENTAL: CPU backend, see README)
#   INKLING_MODEL    the .strata pack or GGUF file (default /models/inkling/Inkling-2-Mini-SQv2-20.strata)
set -euo pipefail

MODEL="${MODEL:-qwen3.8-flash-next}"
DATA="${STRATA_DATA:-/data}"
API_KEY_FILE="${API_KEY_FILE:-/run/secrets/api_key}"
NAME="${STRATA_NAME:-$(hostname)}"
STRATA_EXTRA_ARGS="${STRATA_EXTRA_ARGS:-}"
STRATA_REASONING_EFFORT="${STRATA_REASONING_EFFORT:-}"
STRATA_REASONING_BUDGET_TOKENS="${STRATA_REASONING_BUDGET_TOKENS:-}"

log() { echo "[entrypoint] $*"; }
die() { echo "[entrypoint] ERROR: $*" >&2; exit 1; }

[ -s "$API_KEY_FILE" ] || die "API key file missing or empty: $API_KEY_FILE"
log "$(cat /opt/strata/BUILD-INFO 2>/dev/null || echo 'build info missing')"
mkdir -p "$DATA/packs" "$DATA/logs"

# The engine writes one or two lines per request to this file. Keep one old copy.
LOG="$DATA/logs/$NAME.log"
if [ -f "$LOG" ] && [ "$(stat -c %s "$LOG")" -gt 104857600 ]; then mv -f "$LOG" "$LOG.1"; fi

case "$MODEL" in
  qwen3.8-flash-next|qwen)
    MODEL_SHARD1="${MODEL_SHARD1:?MODEL_SHARD1 is not set}"
    [ -f "$MODEL_SHARD1" ] || die "model file not found: $MODEL_SHARD1"
    CTX_SIZE="${CTX_SIZE:-262144}"
    MODEL_ALIAS="${MODEL_ALIAS:-qwen3.8-Flash}"
    STRATA_KV="${STRATA_KV:-int8}"
    STRATA_SPEC="${STRATA_SPEC:-4}"
    STRATA_MTP="${STRATA_MTP:-auto}"
    STRATA_CONVERSATION_CACHE_MIB="${STRATA_CONVERSATION_CACHE_MIB:-8192}"
    STRATA_VISION="${STRATA_VISION:-gpu}"
    MMPROJ_FILE="${MMPROJ_FILE:-/models/mmproj/mmproj-Qwen3.8-Flash-Next-BF16.gguf}"

    # The pack: Strata reads the weights straight from the GGUF files but needs a small pack
    # beside them (index, tokenizer, about 1.4 GB of small tensors), built once in about a
    # minute. native_experts.txt is written last, so its presence means the pack is complete.
    # The lock stops two servers that start together from building it at the same time.
    PACK="$DATA/packs/$(basename "$(dirname "$MODEL_SHARD1")")"
    (
      flock 9
      if [ ! -f "$PACK/native_experts.txt" ]; then
        log "building the pack for $(basename "$MODEL_SHARD1") in $PACK"
        python /opt/strata/terminal/tools/iq_pack.py --gguf "$MODEL_SHARD1" --out "$PACK" --compat-bf16
      fi
    ) 9> "$DATA/packs/.lock"

    # The MTP draft layer: with it Strata proposes several tokens per step. Prepare it once with
    # strata-prepare-mtp (README, "MTP draft layer"). Without it Strata drafts from repeated text only.
    MTP_DIR="$DATA/mtp/rt"
    MTP_ARGS=""
    if [ "$STRATA_MTP" = off ]; then
      log "MTP draft layer: off (STRATA_MTP=off)"
    elif [ -f "$MTP_DIR/experts.bin" ] && [ -f "$MTP_DIR/dense.bin" ] && [ -f "$MTP_DIR/draft_vocab.bin" ]; then
      MTP_ARGS="--mtp $MTP_DIR"
      log "MTP draft layer: on ($MTP_DIR)"
    else
      log "MTP draft layer: not prepared in $MTP_DIR, running without it (run strata-prepare-mtp)"
    fi

    if [ "$STRATA_VISION" != off ] && [ ! -f "$MMPROJ_FILE" ]; then
      log "no vision encoder at $MMPROJ_FILE: image input is off"
      STRATA_VISION=off
    fi
    log "image input: $STRATA_VISION"
    export MODEL_SHARD1 CTX_SIZE STRATA_KV STRATA_SPEC STRATA_CONVERSATION_CACHE_MIB PACK STRATA_VISION MMPROJ_FILE MTP_ARGS
    ;;

  inkling-2-mini|inkling)
    INKLING_MODEL="${INKLING_MODEL:-/models/inkling/Inkling-2-Mini-SQv2-20.strata}"
    [ -f "$INKLING_MODEL" ] || die "model file not found: $INKLING_MODEL"
    [ -x /opt/strata/bin/strata-inkling ] || die "this image was built without strata-inkling (INKLING=off)"
    CTX_SIZE="${CTX_SIZE:-32768}"
    MODEL_ALIAS="${MODEL_ALIAS:-inkling-2-mini}"
    log "Inkling-2-Mini is EXPERIMENTAL on the MI210: CPU backend, see README"
    export INKLING_MODEL CTX_SIZE
    ;;

  *) die "unknown MODEL '$MODEL' (qwen3.8-flash-next or inkling-2-mini)" ;;
esac

# The server configuration. Written to a private file because it holds the API key.
umask 077
CONFIG=/tmp/strata.json
export MODEL MODEL_ALIAS LOG API_KEY_FILE STRATA_EXTRA_ARGS STRATA_REASONING_EFFORT STRATA_REASONING_BUDGET_TOKENS
python - "$CONFIG" <<'PY'
import json
import os
import sys

env = os.environ
model = env["MODEL"]
if model.startswith("qwen"):
    exe = "/opt/strata/bin/strata"
    args = [
        "--pack", env["PACK"],
        "--native", env["MODEL_SHARD1"],
        # Map the expert weights from the GGUF files instead of copying them into pinned RAM.
        # On a 64 GB card all of them end up in GPU memory, so the host keeps almost nothing.
        "--mmap-experts",
        "--expert-profile", "/opt/strata/terminal/data/expert-profile.bin",
        "--expert-cache", "auto",
        "--prefill", "auto",
        "--kv", env["STRATA_KV"],
        # Read the 28.8 GB embedding table through the page cache; the embed-cache service
        # keeps it in RAM, shared by every server on the machine.
        "--ple-io", "mmap",
        "--vram-reserve-mib", "1024",
        "--max-context", env["CTX_SIZE"],
        "--spec", env["STRATA_SPEC"], "--spec-min-p", "0.5",
        # Park the conversation in RAM when another request needs the slot, instead of dropping it.
        "--conversation-cache-mib", env["STRATA_CONVERSATION_CACHE_MIB"],
    ]
    args += env.get("MTP_ARGS", "").split()
    tokenizer = env["PACK"] + "/tokenizer"
else:
    # EXPERIMENTAL: the options of strata-inkling's CPU backend. To be confirmed on hardware.
    exe = "/opt/strata/bin/strata-inkling"
    args = ["--model", env["INKLING_MODEL"], "--max-context", env["CTX_SIZE"], "--cpu"]
    tokenizer = None
args += env.get("STRATA_EXTRA_ARGS", "").split()

with open(env["API_KEY_FILE"]) as fh:
    key = fh.read().strip()
cfg = {
    "exe": exe,
    "args": args,
    "cwd": "/opt/strata",
    "model_name": env["MODEL_ALIAS"],
    "log": env["LOG"],
    "host": "0.0.0.0",
    "port": 8080,
    "api_key": key,
}
if tokenizer:
    cfg["tokenizer"] = tokenizer
# Thinking. Both apply only to requests that do not set their own level or budget.
if env.get("STRATA_REASONING_EFFORT"):
    cfg["reasoning_effort"] = env["STRATA_REASONING_EFFORT"]
if env.get("STRATA_REASONING_BUDGET_TOKENS"):
    cfg["reasoning_budget_tokens"] = int(env["STRATA_REASONING_BUDGET_TOKENS"])
vision = env.get("STRATA_VISION", "off")
if model.startswith("qwen") and vision in ("gpu", "cpu"):
    section = {"mmproj": env["MMPROJ_FILE"], "model": env["MODEL_SHARD1"], "max_tokens": 1024}
    if vision == "gpu":
        section.update(exe="/opt/strata/bin/strata-vision-hip", gpu=True, cpu_exe="/opt/strata/bin/strata-vision")
    else:
        section.update(exe="/opt/strata/bin/strata-vision", gpu=False)
    cfg["vision"] = section
with open(sys.argv[1], "w") as fh:
    json.dump(cfg, fh, indent=2)
print("[entrypoint] engine:", exe, " ".join(args), flush=True)
PY

rm -f /tmp/strata-ready
cd /opt/strata/terminal
exec python -m serve.server --engine strata --config "$CONFIG" --host 0.0.0.0 --port 8080 --ready-file /tmp/strata-ready
