#!/bin/bash
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export HIP_VISIBLE_DEVICES=1
nohup ${REPO_ROOT}/src/llama.cpp-inkling2-amd/build-hip-gfx1100/bin/llama-server   -m ${INKLING2_MODEL_DIR:-$HOME/models}/Inkling-2-Mini/Inkling-2-Mini-UD-IQ4_XS.gguf   -ngl 99 -fa 1 -c 32768 -np 1 -b 2048 -ub 512   --jinja   --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0   --host 0.0.0.0 --port 8080 > $HOME/server_ink2.log 2>&1 &
echo $! > $HOME/server_ink2.pid
