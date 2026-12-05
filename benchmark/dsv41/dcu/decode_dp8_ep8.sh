#!/usr/bin/env bash
# Validated gfx936 DP8/EP8 Decode profile paired with prefill_cp8_chunk31.sh.
# Shares the exact same optlibs/megamoe_src extension overlay and sglang-das checkout.
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
export PROJECT_DIR=${PROJECT_DIR:-/share_dev/fjmeng2/sglang-test-1125}
cd -- "$PROJECT_DIR"
export DECODE_SRC="$PROJECT_DIR/optlibs/megamoe_src:$repo_root/python"
exec bash "$PROJECT_DIR/launch_d_1127_decode.sh" "$@"
