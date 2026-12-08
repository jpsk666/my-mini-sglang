#!/usr/bin/env bash
# =============================================================================
# run_memory_controlled.sh
#
# 以受控显存预算启动 Mini-SGLang，并在退出时回收整棵进程树。
#
# 背景（本仓库实测）：
#   - `--attention-backend auto` 会选 prefill=fa，而当前 .venv 里
#     sgl_kernel.flash_attn -> flash_attn_origin.cute 与 cutlass 版本不兼容
#     （nvvm.RoundingModeKind 缺失），首次推理即崩。故默认使用 `fi`。
#   - GPU 显存的两级控制：
#       1) `--memory-ratio`：给 KV cache 的预算 = ratio * 启动时空闲显存 - 权重；
#       2) `--num-pages`：直接指定 KV 页数（优先级更高，最精确）。
#     再叠加 `--max-running-requests`、`--cuda-graph-max-bs`、
#     `--max-prefill-length` 控制运行时峰值。
#
# 用法：
#   scripts/run_memory_controlled.sh                 # 自动选卡，冒烟一次后退出
#   scripts/run_memory_controlled.sh --serve         # 冒烟后保持服务，Ctrl-C 退出
#   scripts/run_memory_controlled.sh --gpu 4 --memory-ratio 0.03
#   scripts/run_memory_controlled.sh --num-pages 8192 --max-running-requests 1
#   scripts/run_memory_controlled.sh --dry-run       # 只打印将执行的命令
#
# 退出时会 kill 整个进程组，并打印该卡显存回收情况。
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PY="$ROOT/.venv/bin/python"

MODEL="Qwen/Qwen3-0.6B"
GPU="auto"
HOST="127.0.0.1"
PORT="19191"
MEMORY_RATIO="0.05"
NUM_PAGES=""
MAX_RUNNING="1"
GRAPH_BS="1"
MAX_PREFILL="1024"
ATTN="fi"
DTYPE="auto"
NUM_TOKENIZER="0"
PAGE_SIZE=""
MODE="smoke"            # smoke | serve
DO_SMOKE=1
OFFLINE=0
MIN_FREE_GB="8"
READY_TIMEOUT="240"
SMOKE_TIMEOUT="600"
LOG_FILE=""
DRY_RUN=0
EXTRA=()

die()  { echo "[ERROR] $*" >&2; exit 1; }
log()  { echo "[run] $*"; }
gpu_mem() {  # $1=gpu index -> "used free util"
  nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu \
    --format=csv,noheader,nounits -i "$1" | tr ',' ' ' | tr -s ' '
}

usage() { sed -n '2,40p' "$0"; exit 0; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)                  MODEL="$2"; shift 2 ;;
    --gpu)                    GPU="$2"; shift 2 ;;
    --host)                   HOST="$2"; shift 2 ;;
    --port)                   PORT="$2"; shift 2 ;;
    --memory-ratio)           MEMORY_RATIO="$2"; shift 2 ;;
    --num-pages)              NUM_PAGES="$2"; shift 2 ;;
    --max-running-requests)   MAX_RUNNING="$2"; shift 2 ;;
    --cuda-graph-max-bs)      GRAPH_BS="$2"; shift 2 ;;
    --max-prefill-length)     MAX_PREFILL="$2"; shift 2 ;;
    --attention-backend)      ATTN="$2"; shift 2 ;;
    --dtype)                  DTYPE="$2"; shift 2 ;;
    --num-tokenizer)          NUM_TOKENIZER="$2"; shift 2 ;;
    --page-size)              PAGE_SIZE="$2"; shift 2 ;;
    --log-file)               LOG_FILE="$2"; shift 2 ;;
    --min-free-gb)            MIN_FREE_GB="$2"; shift 2 ;;
    --ready-timeout)          READY_TIMEOUT="$2"; shift 2 ;;
    --smoke-timeout)          SMOKE_TIMEOUT="$2"; shift 2 ;;
    --serve)                  MODE="serve"; shift ;;
    --smoke-only)             MODE="smoke"; shift ;;
    --no-smoke)               DO_SMOKE=0; shift ;;
    --offline)                OFFLINE=1; shift ;;
    --dry-run)                DRY_RUN=1; shift ;;
    -h|--help)                usage ;;
    --)                       shift; EXTRA=("$@"); break ;;
    *)                        die "未知参数: $1（用 --help 查看用法，额外参数请放在 -- 之后）" ;;
  esac
done

[[ -x "$PY" ]] || die "找不到 $PY；请确认仓库根目录的 .venv 存在"
command -v nvidia-smi >/dev/null || die "找不到 nvidia-smi"

# --offline + HF 仓库 ID 时，transformers 仍会对 repo id 调 model_info()。
# 这里把 repo id 解析成本地 snapshot 路径，彻底避免网络访问。
if (( OFFLINE )) && [[ ! -d "$MODEL" ]]; then
  log "offline: resolving local snapshot for $MODEL ..."
  MODEL="$("$PY" - "$MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], local_files_only=True))
PY
)" || die "offline 模式下本地缓存不完整: $MODEL；改用本地路径，或去掉 --offline"
fi

# P0 守卫：HEAD c733345 的 launch.py 有一行裸 `p`，会启动即 NameError。
if grep -qE '^[[:space:]]+p[[:space:]]*(#.*)?$' "$ROOT/python/minisgl/server/launch.py"; then
  die "python/minisgl/server/launch.py 存在裸表达式 'p'（P0 启动崩溃）。请先修复为 import multiprocessing as mp。"
fi

pick_gpu() {
  local rows best="" best_free=-1 idx free util
  mapfile -t rows < <(nvidia-smi --query-gpu=index,memory.free,utilization.gpu \
      --format=csv,noheader,nounits)
  # 第一遍：优先 util==0 的卡里空闲最大者
  for row in "${rows[@]}"; do
    IFS=',' read -r idx free util <<< "$row"
    idx="${idx// /}"; free="${free// /}"; util="${util// /}"
    if [[ "$util" == "0" && "$free" -gt "$best_free" ]]; then
      best="$idx"; best_free="$free"
    fi
  done
  # 第二遍：没有 util==0 的卡时，退化为空闲最大者
  if [[ -z "$best" ]]; then
    for row in "${rows[@]}"; do
      IFS=',' read -r idx free util <<< "$row"
      idx="${idx// /}"; free="${free// /}"
      if [[ "$free" -gt "$best_free" ]]; then best="$idx"; best_free="$free"; fi
    done
  fi
  [[ -n "$best" ]] || die "nvidia-smi 未返回任何 GPU"
  echo "$best"
}

[[ "$GPU" == "auto" ]] && GPU="$(pick_gpu)"
read -r USED FREE UTIL <<< "$(gpu_mem "$GPU")"
[[ -n "${FREE:-}" ]] || die "GPU $GPU 查询失败"
if (( FREE < MIN_FREE_GB * 1024 )); then
  die "GPU $GPU 仅剩 ${FREE} MiB 空闲，低于 --min-free-gb $MIN_FREE_GB（$((${MIN_FREE_GB}*1024)) MiB）"
fi
if command -v ss >/dev/null && ss -ltn 2>/dev/null | grep -qE ":${PORT}[[:space:]]"; then
  die "端口 $PORT 已被占用；换一个 --port"
fi
[[ -n "$LOG_FILE" ]] || LOG_FILE="/tmp/minisgl_${PORT}_$(date +%Y%m%d_%H%M%S).log"

CMD=("$PY" -m minisgl
  --model "$MODEL"
  --host "$HOST" --port "$PORT"
  --attention-backend "$ATTN"
  --dtype "$DTYPE"
  --max-running-requests "$MAX_RUNNING"
  --cuda-graph-max-bs "$GRAPH_BS"
  --max-prefill-length "$MAX_PREFILL")
[[ -n "$NUM_PAGES" ]]  && CMD+=(--num-pages "$NUM_PAGES")
[[ -n "$PAGE_SIZE" ]]  && CMD+=(--page-size "$PAGE_SIZE")
(( NUM_TOKENIZER > 0 )) && CMD+=(--num-tokenizer "$NUM_TOKENIZER")
# 未显式给 num-pages 时才用 ratio；给了 pages 就不需要 ratio 预算
[[ -z "$NUM_PAGES" ]] && CMD+=(--memory-ratio "$MEMORY_RATIO")
CMD+=("${EXTRA[@]}")

log "repo      : $ROOT"
log "python    : $PY"
log "model     : $MODEL"
log "gpu       : $GPU (used=${USED}MiB free=${FREE}MiB util=${UTIL}%)"
log "port      : $HOST:$PORT"
if [[ -n "$NUM_PAGES" ]]; then
  log "kv budget : num_pages=$NUM_PAGES${PAGE_SIZE:+ page_size=$PAGE_SIZE}（绝对页数）"
else
  log "kv budget : memory_ratio=$MEMORY_RATIO（≈ $(awk -v f="$FREE" -v r="$MEMORY_RATIO" 'BEGIN{printf "%.2f", f/1024*r}') GiB 上限，扣除权重后为实际 KV）"
fi
log "runtime   : max_running=$MAX_RUNNING cuda_graph_max_bs=$GRAPH_BS max_prefill=$MAX_PREFILL"
log "attn      : $ATTN"
log "log       : $LOG_FILE"
log "command   : ${CMD[*]}"

if (( DRY_RUN )); then
  log "dry-run，不启动"
  exit 0
fi

PID=""
cleanup() {
  set +e
  if [[ -n "${PID:-}" ]] && kill -0 "$PID" 2>/dev/null; then
    log "terminating process group $PID ..."
    kill -TERM -- "-$PID" 2>/dev/null
    for _ in $(seq 1 40); do
      kill -0 "$PID" 2>/dev/null || break
      sleep 0.25
    done
    kill -KILL -- "-$PID" 2>/dev/null
  fi
  if [[ -n "${GPU:-}" ]]; then
    log "gpu $GPU after release: $(gpu_mem "$GPU")  (used free util)"
  fi
}
trap 'cleanup; exit 130' INT TERM
trap cleanup EXIT

# 用 os.setsid 建新会话：脚本持有 PID，同时 PGID == PID，便于整组回收。
: > "$LOG_FILE"
CUDA_VISIBLE_DEVICES="$GPU" \
PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}" \
PYTHONUNBUFFERED=1 \
HF_HUB_OFFLINE="$OFFLINE" \
  "$PY" -c 'import os,sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' "${CMD[@]}" \
  >"$LOG_FILE" 2>&1 </dev/null &
PID=$!

log "started pid=$PID，等待就绪 ..."
ready=0
for ((i=0; i<READY_TIMEOUT; i++)); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "----- last 40 log lines -----" >&2
    tail -n 40 "$LOG_FILE" >&2 || true
    die "服务进程在就绪前退出"
  fi
  # 前端进程可能还活着、但 scheduler 子进程已崩；日志出现典型异常就快速失败。
  if grep -qE '^Traceback \(most recent call last\):|OfflineModeIsEnabled|^AttributeError:|^RuntimeError:' \
      "$LOG_FILE" 2>/dev/null; then
    echo "----- last 40 log lines -----" >&2
    tail -n 40 "$LOG_FILE" >&2 || true
    die "日志出现异常，服务无法就绪"
  fi
  if curl -sf "http://$HOST:$PORT/v1" >/dev/null 2>&1; then ready=1; break; fi
  sleep 1
done
(( ready )) || { tail -n 40 "$LOG_FILE" >&2 || true; die "等待 ${READY_TIMEOUT}s 仍未就绪"; }

log "ready: http://$HOST:$PORT/v1"
KV_LINE="$(grep -E 'Allocating [0-9]+ tokens for KV cache' "$LOG_FILE" | tail -n1 || true)"
[[ -n "$KV_LINE" ]] && log "actual KV: $KV_LINE"

if (( DO_SMOKE )); then
  log "sending smoke request ..."
  SMOKE_BODY='{"model":"'"$MODEL"'","messages":[{"role":"user","content":"用一句话介绍你自己"}],"max_tokens":32,"stream":false,"temperature":0}'
  SMOKE_RESP="$(curl -sS --max-time "$SMOKE_TIMEOUT" \
      "http://$HOST:$PORT/v1/chat/completions" \
      -H 'Content-Type: application/json' -d "$SMOKE_BODY")" \
    || die "smoke 请求失败（超时 ${SMOKE_TIMEOUT}s）"
  echo "$SMOKE_RESP"
  grep -q '"choices"' <<< "$SMOKE_RESP" || die "smoke 响应不含 choices"
  log "smoke OK"
fi

if [[ "$MODE" == "serve" ]]; then
  log "服务保持运行，Ctrl-C 退出并回收"
  wait "$PID"
else
  log "smoke-only 模式，准备回收"
fi
