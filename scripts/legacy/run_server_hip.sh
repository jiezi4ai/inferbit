#!/bin/bash
export HIP_VISIBLE_DEVICES=1
nohup $HOME/Packages/llama.cpp/build-hip/bin/llama-server   -m ${INKLING2_MODEL_DIR:-$HOME/Models}/Inkling-2-Mini/Inkling-2-Mini-UD-IQ4_XS.gguf   -ngl 99 -fa 1 -c 32768 -np 1 -b 2048 -ub 512   -ctk q8_0 -ctv q8_0 --jinja --backend-sampling   --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0   --host 0.0.0.0 --port 8080 > $HOME/server_hip.log 2>&1 &
echo $! > $HOME/server_hip.pid
