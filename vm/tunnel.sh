#!/usr/bin/env bash
# Keep a VM -> GPU-server tunnel for vLLM: VM 127.0.0.1:${LOCAL_PORT} -> GPU 127.0.0.1:${REMOTE_PORT}.
# Runs a reconnect loop inside tmux session "mtu-tunnel". No autossh needed.
#   vm/tunnel.sh start|stop|status
# MTU_GPU_HOST: the GPU server's ssh host (an ~/.ssh/config alias; default autodl, the original run's).
# Eval replicas (vm/eval/README.md): replica g (GPU g, server port 8000+g) gets its own loop,
#   REPLICA=g vm/tunnel.sh start     -> tmux mtu-tunnel<g>, VM 127.0.0.1:180<g>0 -> $MTU_GPU_HOST:800<g>
set -euo pipefail
GPU_HOST="${MTU_GPU_HOST:-autodl}"
if [ -n "${REPLICA:-}" ] && [ "${REPLICA}" != 0 ]; then
  [[ $REPLICA =~ ^[12]$ ]] || { echo "REPLICA must be 0, 1 or 2" >&2; exit 2; }
  LOCAL_PORT=$((18000 + 10 * REPLICA)); REMOTE_PORT=$((8000 + REPLICA)); SESSION=mtu-tunnel$REPLICA
else
  LOCAL_PORT="${LOCAL_PORT:-18000}"
  REMOTE_PORT="${REMOTE_PORT:-8000}"
  SESSION=mtu-tunnel
fi

case "${1:-status}" in
  start)
    if tmux has-session -t "=$SESSION" 2>/dev/null; then echo "already running"; exit 0; fi
    tmux new-session -d -s "$SESSION" "while true; do \
      ssh -N -o BatchMode=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
          -L 127.0.0.1:${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT} ${GPU_HOST}; \
      echo \"\$(date -u +%FT%TZ) tunnel exited (\$?), reconnecting in 5s\" >&2; sleep 5; done"
    echo "started: 127.0.0.1:${LOCAL_PORT} -> ${GPU_HOST}:${REMOTE_PORT}"
    ;;
  stop)
    tmux kill-session -t "=$SESSION" 2>/dev/null && echo "stopped" || echo "not running"
    ;;
  status)
    tmux has-session -t "=$SESSION" 2>/dev/null && echo "tmux: running" || echo "tmux: not running"
    if curl -s -o /dev/null -w '%{http_code}' --max-time 5 "http://127.0.0.1:${LOCAL_PORT}/v1/models" | grep -q 200; then
      echo "vLLM via tunnel: OK"
    else
      echo "vLLM via tunnel: not reachable (vLLM down or tunnel down)"
    fi
    ;;
  *) echo "usage: $0 start|stop|status"; exit 2 ;;
esac
