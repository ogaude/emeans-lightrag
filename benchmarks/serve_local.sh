#!/usr/bin/env bash
# Start the two local llama.cpp servers the benchmarks use (RX 9060 XT, 16 GB).
#   chat:  Qwen3.5-9B Q8_0, 4 slots x 12k context, thinking off   -> :8181
#   embed: bge-m3 f16 (1024-d)                                     -> :8182
# LLAMA_SERVER, CHAT_GGUF and EMBED_GGUF override the paths.
set -euo pipefail
LLAMA_SERVER=${LLAMA_SERVER:-"$(dirname "$0")/../.refs/llama.cpp/build/bin/llama-server"}
CHAT_GGUF=${CHAT_GGUF:-/mnt/datas/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q8_0.gguf}
EMBED_GGUF=${EMBED_GGUF:-$HOME/models/orunda/bge-m3-f16.gguf}
LOG_DIR=${LOG_DIR:-"$(dirname "$0")/out"}
mkdir -p "$LOG_DIR"

"$LLAMA_SERVER" -m "$CHAT_GGUF" --alias qwen3.5-9b --host 127.0.0.1 --port 8181 \
  -ngl 99 -c 49152 -np 4 -fa on --jinja --reasoning-budget 0 >"$LOG_DIR/llama_chat.log" 2>&1 &
"$LLAMA_SERVER" -m "$EMBED_GGUF" --alias bge-m3 --host 127.0.0.1 --port 8182 \
  -ngl 99 -c 8192 -b 8192 -ub 8192 --embedding --pooling cls >"$LOG_DIR/llama_embed.log" 2>&1 &
echo "started; logs in $LOG_DIR"
