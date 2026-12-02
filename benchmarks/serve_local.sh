#!/usr/bin/env bash
# Run one of the two local llama.cpp servers the benchmarks use (RX 9060 XT, 16 GB), in the foreground.
#   benchmarks/serve_local.sh chat    Qwen3.5-9B Q8_0, 4 slots x 24k context, thinking off -> :8181
#   benchmarks/serve_local.sh embed   bge-m3 f16, 1024-d, CLS pooling                     -> :8182
#   benchmarks/serve_local.sh embed2  embeddinggemma-2 Q8_0, 768-d (dedup model comparison) -> :8183
# Start each in its own terminal (or under a process manager).
#
# Binaries, as used for the published numbers (2026-12-02):
#   chat  -> the Unsloth-compiled ROCm build (~/.unsloth/llama.cpp, llama-server 1.1.0-dev commit 35002c6ef, bundles its own
#            libamdhip64): 31.5 tok/s single stream, 106 tok/s over 4 slots on Qwen3.5-9B Q8_0.
#            A fresh HIP build against the system ROCm 10.2 (llama.cpp eaa71ea) segfaults inside
#            hipMemcpyAsync on the warm-up decode of Qwen3/Qwen3.5; a Vulkan build works but gave
#            26 / ~60 tok/s.
#   embed -> any build; bge-m3 (BERT) also runs on the fresh HIP build.
# CHAT_SERVER, EMBED_SERVER, CHAT_GGUF and EMBED_GGUF override the paths.
set -euo pipefail
CHAT_SERVER=${CHAT_SERVER:-$HOME/.unsloth/llama.cpp/build/bin/llama-server}
EMBED_SERVER=${EMBED_SERVER:-$CHAT_SERVER}
CHAT_GGUF=${CHAT_GGUF:-/mnt/datas/models/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q8_0.gguf}
EMBED_GGUF=${EMBED_GGUF:-$HOME/models/orunda/bge-m3-f16.gguf}
EMBED2_GGUF=${EMBED2_GGUF:-/mnt/datas/models/hub/models--unsloth--embeddinggemma-2-GGUF/snapshots/031f0d4b35536f69ab3509d4893c923264fcf253/embeddinggemma-2-Q8_0.gguf}

case "${1:-}" in
  chat)
    exec "$CHAT_SERVER" -m "$CHAT_GGUF" --alias qwen3.5-9b --host 127.0.0.1 --port 8181 \
      -ngl 99 -c 98304 -np 4 -fa on --jinja --reasoning-budget 0 ;;
  embed)
    exec "$EMBED_SERVER" -m "$EMBED_GGUF" --alias bge-m3 --host 127.0.0.1 --port 8182 \
      -ngl 99 -c 8192 -b 8192 -ub 8192 --embedding --pooling cls ;;
  embed2)
    exec "$CHAT_SERVER" -m "$EMBED2_GGUF" --alias embeddinggemma-2 --host 127.0.0.1 --port 8183 \
      -ngl 99 -c 8192 -b 8192 -ub 8192 --embedding ;;
  *)
    echo "usage: $0 chat|embed|embed2" >&2; exit 2 ;;
esac
