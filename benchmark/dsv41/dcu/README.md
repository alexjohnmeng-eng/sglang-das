# DeepSeek-V4.1 gfx936 PD Deployment Profiles

Paired Prefill (`prefill_cp8_chunk31.sh`) and Decode (`decode_dp8_ep8.sh`) launch profiles for the local gfx936 PD deployment. Both scripts share the exact same `sglang-das` checkout and `optlibs/megamoe_src` custom HIP kernel overlay (`w4a8_ext` + `sparse_mla_s32_ext` + `fp4_mqa_int8_ext`).

## Rebuilding Custom Kernels (`optlibs/megamoe_src`)

```bash
cd /share_dev/fjmeng2/sglang-test-1125/optlibs/megamoe_src
./build_kernels.sh          # build w4a8_ext + sparse_mla_s32_ext + fp4_mqa_int8_ext and verify symbols
./build_kernels.sh --clean  # clean rebuild
./build_kernels.sh check    # verify in-place .so artifacts without rebuilding
```

## Dry-Run & Launch (Inside `fj1112` Container)

```bash
# Dry-run checks
PROJECT_DIR=/share_dev/fjmeng2/sglang-test-1125 bash benchmark/dsv41/dcu/prefill_cp8_chunk31.sh --dry-run
PROJECT_DIR=/share_dev/fjmeng2/sglang-test-1125 bash benchmark/dsv41/dcu/decode_dp8_ep8.sh --dry-run

# Decode throughput benchmark mode (default SGLANG_SIMULATE_ACC_LEN=4.5)
bash benchmark/dsv41/dcu/decode_dp8_ep8.sh

# Decode accuracy / eval.sh mode (disables simulated acceptance length)
SGLANG_SIMULATE_ACC_LEN=off bash benchmark/dsv41/dcu/decode_dp8_ep8.sh
```

Start Prefill on `.54` (`prefill_cp8_chunk31.sh`), Decode on `.55` (`decode_dp8_ep8.sh`), wait for both `/health` endpoints to report HTTP 200, and then restart the Router (`router.sh`).

## Validated Baseline (Wave D8-1)

- **Prefill (`prefill_cp8_chunk31.sh`)**: `CHUNK=31744`, `MAX_PREFILL_TOKENS=31744`, `MEM_FRACTION=0.85`, Full KV `2,341,632`, SWA ratio `0.070`, `EP_NUM_REDUNDANT_EXPERTS=16`, `--disable-radix-cache`; strict 64K `exact32` (`N=32/C=32`): `97,894.62 tok/s`.
- **Decode (`decode_dp8_ep8.sh`)**: DP8/EP8, `MEM_FRACTION=0.86`, `EP_NUM_REDUNDANT_EXPERTS=0`, Decode `red0` static EPLB (`eplb_decode64k_red0.json`), Graph-safe Masked W4A8 HIPC MegaMoE (Target + Draft), LDS-LUT FP8 Sparse MLA + fused `wo_a` INT8, INT8×INT8 FP4 MQA logits; `64k / bs=64 / --fake-prefill / acc=4.49`: **6,441.2 tok/s** steady (`6,721.00` peak, `9.85 ms` mean TPOT).
- **Accuracy (`eval.sh`, `SGLANG_SIMULATE_ACC_LEN=off`)**: HumanEval **97.6%** (`164/164`). See `DCU_PREFILL_OPT_LEDGER.md` in `PROJECT_DIR`.
