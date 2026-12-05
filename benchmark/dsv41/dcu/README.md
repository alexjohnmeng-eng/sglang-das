# DeepSeek-V4.1 gfx936 PD Deployment Profiles

Paired Prefill (`prefill_cp8_chunk31.sh`) and Decode (`decode_dp8_ep8.sh`) launch profiles for the local gfx936 PD deployment. Both wrappers share the exact same `sglang-das` checkout and `optlibs/megamoe_src` custom HIP kernel overlay (`w4a8_ext` + `sparse_mla_s32_ext`).

## Rebuilding Custom Kernels (`optlibs/megamoe_src`)

```bash
cd /share_dev/fjmeng2/sglang-test-1125/optlibs/megamoe_src
./build_kernels.sh          # build w4a8_ext + sparse_mla_s32_ext and verify symbols
./build_kernels.sh --clean  # clean rebuild
./build_kernels.sh check    # verify in-place .so artifacts without rebuilding
```

## Dry-Run & Launch (Inside `fj1112` Container)

```bash
# Dry-run checks
PROJECT_DIR=/share_dev/fjmeng2/sglang-test-1125 bash benchmark/dsv41/dcu/prefill_cp8_chunk31.sh --dry-run
PROJECT_DIR=/share_dev/fjmeng2/sglang-test-1125 bash benchmark/dsv41/dcu/decode_dp8_ep8.sh --dry-run
```

Start Prefill on `.54` (`prefill_cp8_chunk31.sh`), Decode on `.55` (`decode_dp8_ep8.sh`), wait for both `/health` endpoints to report HTTP 200, and then restart the Router (`router.sh`).

## Validated Baseline (`stack33`, `153427cfea`)

- Prefill settings: `CHUNK=31744`, `MAX_PREFILL_TOKENS=31744`, `MEM_FRACTION=0.85`, Full KV `2,341,632`, SWA ratio `0.070` (`163,840`), `EP_NUM_REDUNDANT_EXPERTS=16`, `--disable-radix-cache`, CP8 Cache LayerSplit + bounded SWA replay.
- Strict 65,536-token `exact32` (`N=32/C=32/OUTLEN=1`): `100,258`–`100,298 tok/s`.
- Historical `hist200` (`N=200/C=32/OUTLEN=1`): `101,354.94 tok/s`.
- HumanEval (`eval.sh`): `160/164` (`97.56%`). See `DCU_PREFILL_OPT_LEDGER.md` in `PROJECT_DIR`.
