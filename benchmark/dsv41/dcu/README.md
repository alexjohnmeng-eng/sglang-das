# DeepSeek-V4.1 gfx936 PD prefill profile

This profile is for the existing gfx936 PD deployment with CP8/EP8,
Mooncake, the tuned GEMM package, and the local MegaMoE dependency overlay.
It uses that deployment's `launch_p_opt_perf.sh` and red16 expert placement
under `PROJECT_DIR`, and imports Python from this checkout. Run in the
existing service container:

```sh
PROJECT_DIR=/share_dev/fjmeng2/sglang-test-1125   bash benchmark/dsv41/dcu/prefill_cp8_chunk31.sh --dry-run
```

For a live run remove `--dry-run`, retain the existing Decode worker, and
restart the Router after both workers report healthy. This profile fixes
chunk/max-prefill at 31,744 (strictly below 32,768), the MegaMoE per-rank token
limit at 3,968, static memory fraction at 0.85, Full KV at 2,341,632 and SWA KV
at 128,768. Radix cache is disabled and CP Cache LayerSplit is enabled by the
underlying launcher. The context-length limit is unchanged at 1,048,576.

Compared with 28,672 using the same RoPE sharing implementation and 200
historical requests (concurrency 32, one output token), this profile reached
85,377.34 vs 83,478.89 input tokens/s. On strictly 65,536-token diverse text,
two 32-request runs reached 83,132.04 and 84,049.20 vs 82,448.10 tokens/s for
the matched control. Full HumanEval via the deployment's `eval.sh` passed
159/164. See `DCU_PREFILL_OPT_LEDGER.md` in `PROJECT_DIR` for the eight-rank
trace comparison and full reproduction records.
