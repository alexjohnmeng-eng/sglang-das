#!/usr/bin/env bash
# Consolidated gfx936 DP8/EP8 Decode launch script (Wave D8-1 validated).
# Replaces the 7-layer launch_d_d8 -> d7 -> d6 -> d5 -> d4 -> d3 -> launch_d_opt_decode chain.
#
# Usage (inside fj1112 container on .55):
#   bash decode_dp8_ep8.sh --dry-run                       # print command only
#   bash decode_dp8_ep8.sh                                 # perf mode (SGLANG_SIMULATE_ACC_LEN=4.5)
#   SGLANG_SIMULATE_ACC_LEN=off bash decode_dp8_ep8.sh     # accuracy / eval.sh mode
set -euo pipefail

ulimit -c 0

SCRIPT_PATH=$(readlink -f "${BASH_SOURCE[0]}")
REPO_ROOT=$(cd -- "$(dirname -- "$SCRIPT_PATH")/../../.." && pwd)
PROJECT_DIR=${PROJECT_DIR:-/share_dev/fjmeng2/sglang-test-1125}

DECODE_IP=${DECODE_IP:-10.113.46.55}
DECODE_PORT=${DECODE_PORT:-30005}
BOOTSTRAP_PORT=${BOOTSTRAP_PORT:-8998}
MODEL_PATH=${MODEL_PATH:-/share_dev/models/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8-wo_a-markov_head-lm_head}
LOG_DIR=${LOG_DIR:-$PROJECT_DIR/logs}
LOG_TAG=${LOG_TAG:-decode_d8}

# ── Source & GEMM Tuning Libraries (shared with Prefill) ──────────────────────
if [ -n "${DECODE_SRC:-}" ]; then
    export PYTHONPATH="$DECODE_SRC"
else
    export PYTHONPATH="$PROJECT_DIR/optlibs/megamoe_src:$REPO_ROOT/python"
fi

export GEMM_TUNING_DIR=${GEMM_TUNING_DIR:-/share_dev/fjmeng2/sglang-test-1112/gemm_asm_gfx936_80cu_20261111}
export ROCBLAS_TENSILE_LIBPATH=${ROCBLAS_TENSILE_LIBPATH_OPT:-$GEMM_TUNING_DIR/rocblas/library}
export HIPBLASLT_TENSILE_LIBPATH=${HIPBLASLT_TENSILE_LIBPATH_OPT:-$GEMM_TUNING_DIR/hipblaslt/library}
export HIPBLASLT_TUNING_OVERRIDE_FILE=${HIPBLASLT_TUNING_OVERRIDE_FILE_OPT:-$GEMM_TUNING_DIR/hipblaslt/tuning.txt}

# ── Mooncake PD Disaggregation & RDMA / Collective Comm ───────────────────────
export MOONCAKE_MASTER=${MOONCAKE_MASTER:-10.113.46.54:50051}
export MOONCAKE_TE_META_DATA_SERVER=${MOONCAKE_TE_META_DATA_SERVER:-http://10.113.46.54:8080/metadata}
export MOONCAKE_LOCAL_HOSTNAME=${MOONCAKE_LOCAL_HOSTNAME:-10.113.46.55}
export MOONCAKE_PROTOCOL=${MOONCAKE_PROTOCOL:-rdma}
export MC_ENABLE_DEST_DEVICE_AFFINITY=${MC_ENABLE_DEST_DEVICE_AFFINITY:-1}
export MC_ALLOWED_IBV_DEVICES=${MC_ALLOWED_IBV_DEVICES:-shca_0,shca_1,shca_2,shca_3}
export UCX_NET_DEVICES=${UCX_NET_DEVICES:-shca_0,shca_1,shca_2,shca_3}

export NCCL_NET_PLUGIN=${NCCL_NET_PLUGIN:-shca}
export NCCL_IB_HCA=${NCCL_IB_HCA:-shca_0}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-ib0}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-ib0}
export ROCSHMEM_MAX_NUM_CONTEXTS=${ROCSHMEM_MAX_NUM_CONTEXTS:-48}
export HSA_USERPTR_FOR_PAGED_MEM=${HSA_USERPTR_FOR_PAGED_MEM:-0}

export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=${SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT:-1200}
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=${SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER:-1}
export SGLANG_HEALTH_CHECK_TIMEOUT=${SGLANG_HEALTH_CHECK_TIMEOUT:-10000}

# ── Base DSV4.1 & LightOp / AITER Runtime ─────────────────────────────────────
export SGLANG_USE_AITER=${SGLANG_USE_AITER:-0}
export SGLANG_USE_AITER_AG=${SGLANG_USE_AITER_AG:-0}
export SGLANG_ROCM_USE_AITER_MOE=${SGLANG_ROCM_USE_AITER_MOE:-0}
export SGLANG_USE_LIGHTOP=${SGLANG_USE_LIGHTOP:-1}
export SGLANG_USE_LIGHTOP_GROUP_FP8_QUANT=${SGLANG_USE_LIGHTOP_GROUP_FP8_QUANT:-1}
export SGLANG_USE_DPSKV4_LIGHTOP_QUANT_K_CACHE=${SGLANG_USE_DPSKV4_LIGHTOP_QUANT_K_CACHE:-1}
export SGLANG_USE_DPSKV4_LIGHTOP_RMSNORM=${SGLANG_USE_DPSKV4_LIGHTOP_RMSNORM:-1}

export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=${SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE:-1}
export SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT=${SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT:-per_rank}
export SGLANG_HCU_ENABLE_DSV41_W4A8_ENGRAM_LOAD_OPTIMIZATION=${SGLANG_HCU_ENABLE_DSV41_W4A8_ENGRAM_LOAD_OPTIMIZATION:-1}
export SGLANG_HCU_OPT_ENGRAM_GATE=${SGLANG_HCU_OPT_ENGRAM_GATE:-1}
export SGLANG_DSV41_INT8_SERVICE_OPT=${SGLANG_DSV41_INT8_SERVICE_OPT:-1}
export SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA=${SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA:-1}
export SGLANG_OPT_FLASHMLA_SPARSE_PREFILL=${SGLANG_OPT_FLASHMLA_SPARSE_PREFILL:-1}

# ── Decode MoE: Graph-Safe Masked W4A8 HIPC MegaMoE (Target + Draft) ──────────
export SGLANG_USE_W4A8_MASKED_HIPC=${SGLANG_USE_W4A8_MASKED_HIPC:-1}
export SGLANG_HCU_MEGA_MOE_RUNTIME=${SGLANG_HCU_MEGA_MOE_RUNTIME:-megamoe}
export MEGAMOE_W4A8_MASKED_DECODE=${MEGAMOE_W4A8_MASKED_DECODE:-1}
export MEGAMOE_W4A8_MASKED_MCAP=${MEGAMOE_W4A8_MASKED_MCAP:-512}
export MEGAMOE_W4A8_MASKED_ZERO_MEMSET=${MEGAMOE_W4A8_MASKED_ZERO_MEMSET:-0}
export DEEPGEMM_W4A8_MASKED_HIPC_CONFIG=${DEEPGEMM_W4A8_MASKED_HIPC_CONFIG:-$PROJECT_DIR/w4a8_masked_hipc_1162.json}
export SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=${SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK:-64}
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-64}
export SGLANG_HCU_W4A8_FUSED_IO=${SGLANG_HCU_W4A8_FUSED_IO:-1}
export SGLANG_HCU_W4A8_EPLB_RANK_PARTIALS=${SGLANG_HCU_W4A8_EPLB_RANK_PARTIALS:-1}
export SGLANG_HCU_W4A8_SHARED_SCATTER_OVERLAP=${SGLANG_HCU_W4A8_SHARED_SCATTER_OVERLAP:-0}
export SGLANG_HCU_W4A8_SHARED_SCATTER_OVERLAP_DECODE=${SGLANG_HCU_W4A8_SHARED_SCATTER_OVERLAP_DECODE:-0}
export SGLANG_OPT_SWIGLU_CLAMP_FUSION=${SGLANG_OPT_SWIGLU_CLAMP_FUSION:-true}
export SGLANG_HCU_ENABLE_DSV41_BF16_MEGA_GATE=${SGLANG_HCU_ENABLE_DSV41_BF16_MEGA_GATE:-0}
export SGLANG_HCU_FUSED_TEXT_SQRTSOFTPLUS_GATE=${SGLANG_HCU_FUSED_TEXT_SQRTSOFTPLUS_GATE:-1}
export SGLANG_HCU_FUSED_VL_SQRTSOFTPLUS_GATE=${SGLANG_HCU_FUSED_VL_SQRTSOFTPLUS_GATE:-1}

# ── Decode Attention, Indexer, Dense W8A8 GEMM & mHC (Wave D4–D8-1) ──────────
export SGLANG_HCU_DECODE_SPARSE_MLA_FP8=${SGLANG_HCU_DECODE_SPARSE_MLA_FP8:-1}
export SGLANG_HCU_DECODE_SPARSE_MLA_SPLIT_K=${SGLANG_HCU_DECODE_SPARSE_MLA_SPLIT_K:-0}
export SGLANG_HCU_DECODE_MLA_FUSED_WOA=${SGLANG_HCU_DECODE_MLA_FUSED_WOA:-1}
export SGLANG_HCU_DECODE_WOA_PREQUANT_WOB=${SGLANG_HCU_DECODE_WOA_PREQUANT_WOB:-1}
export SGLANG_HCU_FP4_MQA_INT8=${SGLANG_HCU_FP4_MQA_INT8:-1}
export SGLANG_HCU_TOPK_V2_PAGED=${SGLANG_HCU_TOPK_V2_PAGED:-1}
export SGLANG_HCU_DECODE_GEMM_TUNING=${SGLANG_HCU_DECODE_GEMM_TUNING:-1}
export W8A8_SUPPORT_METHODS=${W8A8_SUPPORT_METHODS:-3}
export SGLANG_DSPARK_TARGET_LM_HEAD_VP_SIZE=${SGLANG_DSPARK_TARGET_LM_HEAD_VP_SIZE:-1}
export SGLANG_HCU_MEGA_MHC_GFX936=${SGLANG_HCU_MEGA_MHC_GFX936:-1}
export SGLANG_HCU_MEGA_MHC_STATS_GFX936=${SGLANG_HCU_MEGA_MHC_STATS_GFX936:-1}
export SGLANG_HCU_MEGA_MHC_MOE_POST=${SGLANG_HCU_MEGA_MHC_MOE_POST:-1}
export SGLANG_HCU_FUSED_MHC_BOUNDARY=${SGLANG_HCU_FUSED_MHC_BOUNDARY:-0}
export SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS=${SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS:-8}

# ── DSpark Simulated Acceptance Rate (perf benchmark vs eval.sh accuracy) ─────
# Default 4.5 (~0.7 acceptance on block_size=5) for fake-prefill throughput benchmarks.
# Set SGLANG_SIMULATE_ACC_LEN=off for accuracy evaluation (/share_dev/fjmeng2/eval.sh).
SIM_ACC_LEN=${SGLANG_SIMULATE_ACC_LEN:-4.5}
if [ -n "$SIM_ACC_LEN" ] && [ "$SIM_ACC_LEN" != "off" ]; then
    export SGLANG_SIMULATE_ACC_LEN="$SIM_ACC_LEN"
    export SGLANG_SIMULATE_ACC_METHOD=${SGLANG_SIMULATE_ACC_METHOD:-match-expected}
else
    unset SGLANG_SIMULATE_ACC_LEN SGLANG_SIMULATE_ACC_METHOD || true
fi

# ── CLI Arguments ─────────────────────────────────────────────────────────────
if [[ ${1:-} == --dry-run ]]; then export DRY_RUN=1; shift; fi

readonly PORT=${1:-$DECODE_PORT}
MODEL_PATH=${2:-$MODEL_PATH}
readonly CPU_OFFLOAD_GB=${CPU_OFFLOAD_GB:-0}
readonly DIST_TIMEOUT=${DIST_TIMEOUT:-1800}
readonly MEM_FRACTION=${MEM_FRACTION:-0.86}
readonly MAX_RUNNING_REQUESTS=${MAX_RUNNING_REQUESTS:-64}
readonly CUDA_GRAPH_MAX_BS=${CUDA_GRAPH_MAX_BS:-8}
readonly EP_NUM_REDUNDANT_EXPERTS=${EP_NUM_REDUNDANT_EXPERTS:-0}
readonly MOE_RUNNER_BACKEND=${MOE_RUNNER_BACKEND:-deep_gemm}
readonly MOE_A2A_BACKEND=${MOE_A2A_BACKEND:-megamoe}
readonly DEEPEP_MODE=${DEEPEP_MODE:-low_latency}
readonly SPEC_MOE_A2A_BACKEND=${SPEC_MOE_A2A_BACKEND:-megamoe}
readonly SPEC_MOE_RUNNER_BACKEND=${SPEC_MOE_RUNNER_BACKEND:-deep_gemm}
readonly ENABLE_SBO=${ENABLE_SBO:-0}
readonly DECODE_EPLB_MAP=${DECODE_EPLB_MAP:-$PROJECT_DIR/profiles/eplb_decode64k_red0.json}
readonly EXTRA_DECODE_ARGS=${EXTRA_DECODE_ARGS:-}

ARGS=(
    --model-path "$MODEL_PATH"
    --tp-size 8
    --dp 8
    --ep 8
    --reasoning-parser auto
    --tool-call-parser auto
    --enable-dp-attention
    --enable-dp-lm-head
    --host "$DECODE_IP"
    --port "$PORT"
    --trust-remote-code
    --mem-fraction-static "$MEM_FRACTION"
    --ep-num-redundant-experts "$EP_NUM_REDUNDANT_EXPERTS"
    --cpu-offload-gb "$CPU_OFFLOAD_GB"
    --dist-timeout "$DIST_TIMEOUT"
    --moe-runner-backend "$MOE_RUNNER_BACKEND"
    --moe-a2a-backend "$MOE_A2A_BACKEND"
    --deepep-mode "$DEEPEP_MODE"
    --disable-custom-all-reduce
    --max-running-requests "$MAX_RUNNING_REQUESTS"
    --cuda-graph-max-bs-decode "$CUDA_GRAPH_MAX_BS"
    --speculative-algorithm DSPARK
    --speculative-dspark-block-size 5
    --speculative-moe-a2a-backend "$SPEC_MOE_A2A_BACKEND"
    --speculative-moe-runner-backend "$SPEC_MOE_RUNNER_BACKEND"
    --disaggregation-ib-device shca_0,shca_1,shca_2,shca_3
    --disaggregation-mode decode
    --disaggregation-transfer-backend mooncake
    --disaggregation-bootstrap-port "$BOOTSTRAP_PORT"
)

[ "$ENABLE_SBO" = 1 ] && ARGS+=(--enable-single-batch-overlap)
if [ -n "$DECODE_EPLB_MAP" ] && [ "$DECODE_EPLB_MAP" != "off" ] && [ -r "$DECODE_EPLB_MAP" ]; then
    ARGS+=(--init-expert-location "$DECODE_EPLB_MAP")
fi
if [ -n "$EXTRA_DECODE_ARGS" ]; then
    read -r -a EXTRA <<< "$EXTRA_DECODE_ARGS"
    ARGS+=("${EXTRA[@]}")
fi

printf '[decode %s] ' "$LOG_TAG"
printf '%q ' sglang serve "${ARGS[@]}"
printf '\n'
if [[ ${DRY_RUN:-0} == 1 ]]; then exit 0; fi

[[ -r $MODEL_PATH/config.json && -d $ROCBLAS_TENSILE_LIBPATH ]] || {
    echo '[ERROR] Model or GEMM library is missing; run inside the configured container.' >&2
    exit 1
}
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${LOG_TAG}_$(hostname -s)_$(date +%Y%m%d_%H%M%S).log"
ln -sf "$LOG_FILE" "$LOG_DIR/${LOG_TAG}_latest.log"
exec sglang serve "${ARGS[@]}" 2>&1 | tee "$LOG_FILE"
