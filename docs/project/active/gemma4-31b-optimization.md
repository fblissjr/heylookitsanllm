# Gemma 4 31B Optimization, Native Quantization & Audit

- **Status:** Active
- **Started:** 2026-12-20
- **Baseline:** `v2.0.533` (`86afb164`), `main` (parallel session landed `adopt_dense_prefill_linears` at `v2.0.536` / `21bdad7c`), Apple Silicon GPU gen 14 (`applegpu_g14d`, 192 GB unified RAM, non-NAX), MLX overlay `0.34.0.dev20261220+16ffd94a` (includes `#4860`, `#4890`, `#5006`, `#5041`, `#5100`, `#5155`, `#5177`, `#5178`, `#5182`).

## Goal & Done Criteria

Make Gemma 4 31B faster and cleaner on non-NAX Apple Silicon (GPU gen 14) **without sacrificing quality relative to the current 8-bit checkpoint**, eliminate the last reason to reach for `mlx-vlm` during Gemma 4 QAT conversion, and close the remaining correctness/edge-case gaps in the native pure-MLX Gemma 4 implementation.

"Done" means:
- Confirmed drafter SWA correctness bug closed with regression tests passing (see Wave 1 below).
- Any conversion tooling decision (`scripts/convert_mlx.py` + `docs/mlx_conversion_guide.md`) executed or consciously deferred to [../BACKLOG.md](../BACKLOG.md).
- Any adopted runtime kernel or depth-control optimization passes `scripts/vlm_parity_probe.py`, `scripts/chain_probe.py`, `tests/eval/run.py`, and an uncontended `scripts/perf_ab.py` A/B run on this machine, with conditions recorded in `internal/`.

## Owned Scope & Coordination

- **Owned files (when implementing):**
  - `src/heylook_llm/models/gemma4/` (`language.py`, `assistant.py`, `vision.py`, `model.py`, `config.py`, `dspark.py`)
  - `src/heylook_llm/models/_primitives/speculative_ops.py` (only `slice_sliding_shared_kv` and any Gemma 4 speculative argmax hook)
  - `scripts/convert_mlx.py` (consolidated native converter replacing/unifying `pack_mistral5.py` and `pack_muse_glimmer_int4.py`, if approved in Wave 2)
  - `docs/mlx_conversion_guide.md` (if approved in Wave 2)
  - `tests/unit/test_native_gemma4.py`
- **Do not collide with:** unrelated model families, `src/heylook_llm/providers/common/fast_sampling.py`, frontend files, or parallel session work on `src/heylook_llm/models/_primitives/kernels/linear_kernels.py` (`adopt_dense_prefill_linears`).
- **Note on local weights & cache:** keep heavy checkpoints under `<models-dir>/google/`; avoid editing `internal/` files written by parallel sessions.

## Open Decisions

1. **Wave 2 (`scripts/convert_mlx.py` + `scripts/logit_parity_probe.py` + `docs/mlx_conversion_guide.md`):** **Decided & landed (`v2.0.539`).** Built registry-driven `scripts/convert_mlx.py` delegating `mistral5`/`int4` to `pack_mistral5.py`/`pack_muse_glimmer_int4.py`, plus `scripts/logit_parity_probe.py` for teacher-forced logit KL parity.
2. **QAT 31B base & assistant packed & verified (`v2.0.539`):** Packed `gemma-4-31B-it-qat-4bit-g32` (`411/411` on-grid Q4_0 modules + isolated BF16 `model-vision.safetensors`) and nested `gemma-4-31B-it-qat-4bit-g32/mtp` (`23/23` on-grid Q4_0 modules; nested `mtp/` avoids prefix collision with sibling `gemma-4-31B-it-mtp`). All verification records live in `internal/log/log_2026-12-20.md` and `data/perf/`.
3. **Tier-2 non-QAT quantization order:** Confirm starting with `oQe`-style calibration (imatrix + least-squares scale refit + Flip-Refinement + output-sensitivity bit allocation, no training loop) ahead of `mlx-lm` DWQ.

## Forensic Findings (2026-12-20 Audit)

### Runtime path confirmation

Gemma 4 31B runs **100% on heylook's native pure-MLX implementation**, not `mlx-vlm`:
- Zero `import mlx_vlm` / `from mlx_vlm` statements exist in `src/heylook_llm/` (only stale docstrings/comments and leftover `__pycache__/*.pyc` bytecode files).
- [registry.py](../../../src/heylook_llm/models/registry.py) dispatches `gemma4` / `gemma4_text` to `gemma4` (`Gemma4ModelWrapper`, `Gemma4LanguageModel`, `gemma4.processor:load_gemma4_processor`) and `gemma4_assistant` to `gemma4.assistant` (`Gemma4AssistantDraftModel`).
- Core 31B math matches `coderef/mlx-vlm` and `coderef/mlx-lm`: attention `scale=1.0`, `k_eq_v` sharing raw `k_proj` before `k_norm`+RoPE vs `v_norm`, `RMSNormNoScale`, `ProportionalRoPE` (`mx.inf` nope angles), `geglu`, `layer_scalar`, `embed_scale`, `final_logit_softcapping=30.0`, vision 2D RoPE + FP32 pooling/standardization, drafter `[tok_embed * embed_scale, h_prev]` concat order, `BufferedRotatingKVCache` transaction rollback, `fused_topk_logprobs`, `nucleus_support`, and sparse/dense Leviathan & block verify.

### Bugs found (Wave 1)

1. **Retracted false positive — `_apply_bidirectional_vision_overlay` one-sided clamp matches HF:** Our initial audit flagged `(q_idx - k_idx) < self.window_size` as missing an upper-triangle bound. Checking `huggingface/transformers` (`src/transformers/models/gemma4/modeling_gemma4.py` and `src/transformers/masking_utils.py::sliding_window_overlay`) confirms HF literally returns `kv_idx > q_idx - sliding_window` — one-sided `(q_idx - k_idx) < self.window_size`, which `tests/unit/test_stage2_gemma4_accuracy_and_importer.py` already pins. Reverted `language.py` back to `(q_idx - k_idx) < self.window_size`.
2. **Drafter SWA off-by-one past `ctx > 1024` (fixed in working tree, inherited from upstream `mlx-vlm`):** At `position = window + 1`, `shared_kv_from_cache` returns the last `window` keys (absolute positions `[1..window]`) and `mtp_draft_position` passes `query_offset = window`. `make_drafter_masks` mapped `local_query_offset = min(query_offset, kv_len) = window` against `0`-based keys, shifting every distance by `+1` and masking out the oldest valid key (true distance `window - 1`). `slice_sliding_shared_kv` previously trimmed that already-masked slot to `window - 1`. Fix: align sliding keys to `key_offset = max(kv_valid_len - kv_len, 0)` (matching `full_attention`), check both extreme corners `(query_offset + query_len - 1) - key_offset < window` (`q_max - k_min`) and `(key_offset + kv_len - 1) - query_offset < window` (`k_max - q_min`) plus `kv_valid_len is None or key_offset + kv_len <= kv_valid_len` in `bidirectional_swa_mask`'s maskless fast-return, and change `slice_sliding_shared_kv` to keep up to `window` keys (updated `tests/unit/test_native_protocols.py` accordingly).
3. **Minor non-31B discrepancy (deferred / Wave 1 cleanup):** `_make_masks` in `language.py` does not suppress the bidirectional vision overlay when audio tokens (`mm_token_type_ids == 3`) are present (unlike `chunked_prefill_policy`). Not triggered by 31B (`audio_config: null`); relevant only to E2B/E4B. (`coderef/mlx-vlm` documents this in a comment without enforcing it in `_make_masks` either.)

### Upstream `mlx-vlm` bugs heylook already fixed

- `full_attention` stays strictly causal on vision prompts (`coderef/mlx-vlm` overlaid bidirectional vision attention onto `full_attention` too).
- `_apply_bidirectional_vision_overlay` clamps to `sliding_window` (`coderef/mlx-vlm` omitted window clamping completely).
- `VisionPooler` returns `valid_mask = ~padding_positions` on the equality branch (`coderef/mlx-vlm` returned un-inverted `padding_positions`).
- Vision pooling, `sqrt(hidden_size)`, and `std_bias` / `std_scale` run in FP32 before casting back to compute dtype.
- Temperature-first sampling and vocab-axis scatter presence penalty (`src/heylook_llm/providers/common/samplers.py`).

### Checkpoint provenance & `mlx-vlm` conversion audit

- **`gemma-4-31B-it-8bit` was NOT converted from QAT:**
  - `.eval_results/mmmu_pro.yaml` and `.cache/huggingface/trees/842da3794eaa0b77d5f08bae87a17459d91ff475.json` trace to standard BF16 `google/gemma-4-31B-it` (two BF16 shards), converted cleanly to 7 MLX shards (`format: "mlx"`).
  - Tensor-grid sampling confirms continuous 8-bit quantization (nearly full 32-value sub-block diversity across `L0 down_proj`, `gate_proj`, `q_proj`, and `embed_tokens`, with general affine zero-points `-bias/scale` well above `8`).
  - Structure is healthy: all `411` quantized modules match `50 x 7` (sliding) + `10 x 6` (full, zero `v_proj`) + `1` (`embed_tokens`); `vision_tower`, `embed_vision`, norms, `layer_scalar`, `std_bias`, and `std_scale` stayed unquantized `BF16`; `tokenizer.json`, `chat_template.jinja`, and `generation_config.json` match the HF tree byte sizes. (`processor_config.json` was rewritten by `save_pretrained`, and `.cache/huggingface/download/` retains stale `.incomplete` temp files that can be safely removed.)
- **`gemma-4-31B-it-mtp` is clean:** 1 shard, `23` quantized modules (`4 x 5` + `pre_projection` + `post_projection` + `embed_tokens`), norms and `layer_scalar` in `BF16`, continuous 8-bit weights. Note `generation_config.json` sets `num_assistant_tokens: 6` (`block_size=7`), while `Gemma4AssistantDraftModel` caps `default_runtime_block_size` at `5`.
- **Where `mlx-vlm` actually bit QAT conversions:**
  - `coderef/mlx-vlm/mlx_vlm/convert.py` defaults to `quant_method="rtn"` and **skips** `quantize_qat` (`coderef/mlx-vlm/mlx_vlm/quant/qat.py`) unless `--quant-method qat` is explicitly passed.
  - Current `coderef/mlx-vlm/mlx_vlm/convert.py` *does* preserve source `tokenizer.json` while merging `added_tokens` (fixing the older Qwen pre-tokenizer regex bug), though `save_pretrained` still rewrites `processor_config.json`. Native verbatim sidecar copying avoids that entire class of drift.
  - `coderef/mlx-vlm/mlx_vlm/quant/awq.py` folds MLP scales into `post_attention_layernorm`, which is wrong for Gemma 4 (`pre_feedforward_layernorm`).
  - Exact Q4_0 packing stores `q = code + 8` and `biases = -8 * scales` (`-bias/scale == 8.0` on every 32-element group).
  - Inspecting `gemma-4-26B-A4B-it-qat-4bit-g32` (converted Dec 10 with plain `-q --q-bits 4 --q-group-size 32`, without `--quant-method qat`) shows RTN shifted zero-points off `8.0` (observed values up to `12.0` on `embed_tokens` and `10.0` on `L0 down_proj`) whenever a 32-element block did not hit both `-8` and `7`, stretching bins across the narrower observed range. Unlike other healthy checkpoints already on disk, this QAT copy *does* benefit from lossless `q4_0_grid` repacking.
  - [../../mlx_conversion_guide.md](../../mlx_conversion_guide.md) currently omits `--quant-method qat`.
  - Neither `coderef/mlx-lm` nor `src/heylook_llm` currently has `q4_0_grid` / `quantize_qat` (and `mlx_lm.convert` drops vision towers).

## Architectural Comparison & Ideas from `coderef/` and MLX `0.34.0`

- **Bandwidth is the dominant 31B decode limiter on GPU gen 14, with a `K=5376` 4-bit `qmv_fast` alignment snag:** Dense 31B at 8-bit streams far more weight bytes per verify forward than active MoE weights on 26B-A4B (see local records `internal/benchmarks/ab_gemma4_31b_{block_sweep,native_vs_upstream,postfix}.json` and `internal/log/log_2026-12-20.md`). However, moving to Q4_0 g32 is **not** a doubled-decode speedup: `g32` carries extra scale/bias overhead per 32 elements relative to `g64`, `hidden_size = 5376` (`5376 % 512 == 256`) misses MLX's 4-bit `qmv_fast` 512-alignment at `T=1` unless `K` is padded to `5632`, and multi-row `T=5` `qmv_mma` delivers a smaller-than-naive-bytes gain (see `internal/log/log_2026-12-20.md`). Also note `google/gemma-4-31B-it-qat-w4a16-ct` (compressed-tensors int4 symmetric g32) maps directly onto MLX affine 4-bit g32 (`bias = -8 * scale`) with zero grid search.
- **Drafter precision & bandwidth (resolved by QAT probe):** `draft_block` reads the assistant weights once per draft step (`block_size - 1` times per round). Leaving the assistant in BF16 adds unnecessary per-round DRAM reads relative to 8-bit or 4-bit. Because all 23/23 2D tensors in `google/gemma-4-31B-it-qat-q4_0-unquantized-assistant` already sit 100% on Google's Q4_0 g32 grid and every input width (`1024, 8192, 10752, 16384`) divides `512` evenly (hitting 4-bit `qmv_fast`), lossless `q4_0_grid` packing gives the smallest and fastest drafter with zero quantization loss vs its BF16 weights. Still A/B against 8-bit if needed during Wave 2C eval.
- **Full-attention `D=512` verify SDPA (`L=4..7`):**
  - In MLX `0.34.0` (`scaled_dot_product_attention.cpp`), `use_split` excludes `D=512` completely (supporting only `64, 72, 80, 96, 128, 192, 256`, with `max_vector_rows = 8` on GPU `gen < 15` and `32` on `gen >= 15`). It is the `!has_split_kernel && query_sequence_length * gqa_factor > 32` check that caps the vector kernel at `L * gqa_factor <= 32`, so on 31B (`32q / 4kv`, `gqa_factor=8`), `L=1..4` stay on the fused vector kernel (though `L=2..4` run far slower than `L=1`; see `internal/log/log_2026-12-20.md`) and `L >= 5` falls off to unfused. That makes a per-row `L=1` vector loop worth testing for `L=4` as well as `L >= 5`.
  - Do **not** prematurely rule out `coderef/omlx/omlx/patches/gemma4_verify_kernel.py`: it dispatches `32 // gqa = 4` rows/launch on 31B (`gqa=8`), scanning KV once per 4 rows instead of 4 full KV scans in an `L=1` loop. Compare both at short context (`1k–4k`, where KV fits in L2/SLC) and long context (`16k–32k`, where KV bandwidth crossover may favor single-scan multi-row).
  - Heed `coderef/omlx/omlx/patches/gemma4_verify_attention.py`: keep sliding-window `D=256` verify on FP32-accumulating vector SDPA; unfused BF16 score rounding across 50 sliding layers degrades draft acceptance on near-tie rows.
- **Transient BF16 dense projections for GPU gen 13/14 prefill (`coderef/omlx` commit `6d4b7d53`, `omlx/patches/gemma3_prefill_linear.py`):** On GPU gen 13/14 (regresses on gen 15+), dequantizing each affine projection once per long prefill chunk (`rows >= DENSE_PREFILL_MIN_ROWS = 512`, `x.dtype == scales.dtype`, `mx.depends(weight, x)`, `HEYLOOK_DENSE_PREFILL=0` off-switch) avoids repeated tile-level unpacking and stays bit-identical on 31B shapes. Landed in `v2.0.536` (`21bdad7c`) inside `src/heylook_llm/models/_primitives/kernels/linear_kernels.py` (logged in `internal/log/log_2026-12-20.md`). New quantized checkpoints must keep `scales`/`biases` in `bfloat16` to stay eligible, and any module checks in `scripts/convert_mlx.py` / `--verify` must use `isinstance(m, nn.QuantizedLinear)` (never `type(m) is nn.QuantizedLinear`, because `install_model_weights` re-classes plain `nn.QuantizedLinear` to `DensePrefillQuantizedLinear`).
- **MTP depth ceiling & dynamic depth:** Once 4-bit QAT makes target verify much cheaper relative to sequential drafter passes, the current static `default_runtime_block_size` cap of `5` in `assistant.py` may leave speed on the table (`gemma-4-31B-it-mtp` declares `num_assistant_tokens: 6`, `block_size=7`). Compare `coderef/omlx` commit `774b56b1` (higher ceiling) and dynamic acceptance-driven depth control (`coderef/omlx/tests/test_mtp_depth_controller.py`).
- **Greedy verify softcap skip:** `Gemma4LanguageModel` has no `speculative_argmax_from_hidden` (unlike `qwen3_5`, `qwen4`, `mistral5`, and softcapped `muse_glimmer`), so greedy verify computes monotonic `logit_softcap` (`tanh(x / 30) * 30`) before `argmax`. Greedy-only — will not move Gemma 4's default `temp=1.0` path.
- **Non-QAT calibration quantization (`oQe` ahead of DWQ):** `coderef/omlx/docs/oQ_Quantization.md` (`oQe`: imatrix + least-squares scale refit + MACaQ Flip-Refinement + output-sensitivity bit allocation) outputs plain MLX affine safetensors with **no training loop**, runs much faster than DWQ, and substantially beat uniform RTN 4-bit on Gemma 4 26B even before LS refit. Reserve `coderef/mlx-lm/mlx_lm/quant/dwq.py` (and architecture-aware AWQ/GPTQ) for models where `oQe` still trails. Skip `oQh` trellis codes unless 2–3.5 bpw is needed (requires custom decode/prefill/MoE Metal kernels, unnecessary at 192 GB RAM).
- **Format choice on non-NAX Apple Silicon (`affine` vs `mxfp4`/`nvfp4`/`mxfp8`):** MLX `0.34.0` docs expose `affine`, `mxfp4`, `mxfp8`, and `nvfp4` (with `global_scale`) on `quantized_matmul` / `gather_qmm`, and `verify_linear.py` recognizes `mxfp4`/`nvfp4` in `supports_quantization`. However, heylook's fast paths (`moe_kernels.py` fused 2-launch MoE, `linear_kernels.py` `pad4` / `FusedQuantizedLinears` / `adopt_dense_prefill_linears`, and `verify_linear.py`'s affine fast path) are **affine-only**, and `fuse_quantized_linears` bails on `global_scale`. Stay on `affine` on non-NAX GPU gen 14 except for native MXFP4 checkpoints (e.g. Mistral 5) and offloaded Qwen 4 PLE tables (`nvfp4`).
- **Fusion-aware mixed MoE recipes:** `fuse_quantized_linears` requires siblings (`q/k/v`, `gate/up`, etc.) to share `(bits, group_size, mode)`. In `moe_kernels.py`, `gate_proj` and `up_proj` must match each other while `down_proj` can use higher bits (e.g. 4-bit `gate+up` + 6-bit `down_proj`) while staying on the fused Metal MoE kernel (`_BITS = (4, 5, 6, 8)`, `_GROUP_SIZES = (32, 64, 128)`).
- **Long-context KV compression (`coderef/omlx/docs/affine4.md`, `affine8.md`):** On 31B, only 10 of 60 layers are `full_attention` (`D=512`, 4 KV heads); sliding layers stay native. Compressing full-attention KV matters primarily at very long context (bandwidth), and `omlx` reported mixed decode behavior without a fused packed kernel. Treat as low priority.
- **DSpark block-parallel drafter:** `src/heylook_llm/models/gemma4/dspark.py` already exists; if a 31B DSpark checkpoint becomes available, it removes sequential autoregressive draft steps.
- **Merged MTP packaging (`coderef/omlx` `combine_gemma4_assistant_mtp`):** Convenience option only (single directory, zero runtime speedup over sibling `-mtp`).
- **MLX `0.34.0` advances:** `#4860` / `#4890` / `#5100` bring 2-, 3-, 5-, and 6-bit affine `qmv_mma` (from 4 rows on GPU gen 14) and remove the `qdot_safe` fallback for group-aligned `K`, making 5-bit and 6-bit mixed precision fast alongside 4/8-bit. `#5006` / `#5041` keep FP32 intermediates in `mx.hadamard_transform`. `#5182` fixed signed int32 overflow in SDPA window bounds; `#5177` includes template parameter names in custom kernel cache keys (relevant if writing any custom `D=512` Metal kernel); `#5178` (`MLX_ENABLE_INT8_QMM=0`) is NAX-only and irrelevant on GPU gen 14.
- **ExLlamaV3 cross-check:** `coderef/exllamav3/exllamav3/architecture/gemma4_assistant.py` confirms the exact single-position shared-KV contract; it outputs `pre_projection` in float32 (minor precision experiment only if drafter acceptance anomalies appear).

## Ruled-Out Ideas (Do Not Re-Test Without New Cause)

- **`pad4` on `T=1`:** Real-model profiling showed padding `T=1 -> 4` regresses both target and drafter `lm_head` and `gate_up`. Keep `pad4` strictly scoped to `T in (2, 3)` (check `linear_kernels.py` guards).
- **Dropping `layer_scalar`:** Values deviate materially from `1.0` on real 31B layers.
- **`MLX_ENABLE_INT8_QMM=1` on GPU gen 14:** NAX-only optimization (no effect on `applegpu_g14d`).
- **Deduplicating `k_eq_v` KV cache:** Only `k_proj` weights are shared; `k` and `v` diverge after `k_norm + rope` vs `v_norm`.

## Recommended Measurement Protocol

- Confirm GPU is idle (check no concurrent test sessions are running on the host) before timing; `scripts/perf_ab.py` flags contaminated runs with no verdict.
- Quality gates first: `scripts/vlm_parity_probe.py`, `scripts/chain_probe.py`, and `tests/eval/run.py` against the existing `gemma-4-31B-it-8bit` baseline.
- Test one runtime lever per `scripts/perf_ab.py` run so interactions between `D=512` verify SDPA, M2 transient BF16 prefill, `block_size`, and drafter quant stay isolated.
- When evaluating QAT Q4_0 packing, assert `-bias / scale == 8.0` (within BF16 rounding tolerance, skipping `scale == 0` groups) across sampled groups of expected QAT decoder projections (`self_attn.*_proj`, `mlp.*_proj`, `experts.*`) — non-QAT modules (`vision_tower`, `embed_vision`, `router.proj`, norms, and possibly `embed_tokens` depending on checkpoint) are not required to sit on `[-8, 7]`.

## Waves

### Wave 1 — Correctness Fixes & Hygiene
- [x] Confirm `src/heylook_llm/models/gemma4/language.py` (`_apply_bidirectional_vision_overlay`) stays on HF's one-sided `(q_idx - k_idx) < self.window_size` (`sliding_window_overlay`) — reverted false-positive `mx.abs` change (`v2.0.537`).
- [x] Land absolute `key_offset` alignment in `src/heylook_llm/models/gemma4/assistant.py` (`make_drafter_masks` / `bidirectional_swa_mask`, both `q_max - k_min` and `k_max - q_min` corners fixed) and `window` cap in `src/heylook_llm/models/_primitives/speculative_ops.py` (`slice_sliding_shared_kv`) (`v2.0.537`).
- [x] Add/sync regression tests in `tests/unit/test_native_gemma4.py` (`test_gemma4_bidirectional_vision_overlay_matches_hf_sliding_window`, `test_gemma4_drafter_swa_mask_and_slice_keep_full_window`) and `tests/unit/test_native_protocols.py` (`prepare_shared_kv` keeps `window = 4`) (`v2.0.537`).
- [ ] Decide whether to also gate `has_audio` in `_make_masks` (`language.py`) for E2B/E4B mixed image+audio prompts and clear stale `mlx_vlm`-era `__pycache__/*.pyc` files (and optional stale `.cache/huggingface/download/*.incomplete` cleanup under `gemma-4-31B-it-8bit`).
- **Gate:** `tests/unit/test_native_gemma4.py`, `tests/unit/test_stage2_gemma4_accuracy_and_importer.py`, `tests/unit/test_native_protocols.py`, `tests/unit/test_prefix_scoped_media_cache.py`, `tests/unit/test_prefix_cache_and_b1_runner.py`, `tests/unit/test_docs_hygiene.py`.

### Wave 2 — Native Quantization & QAT Conversion (Landed in `v2.0.539`)
- [x] **2A (Decision 1):** Built registry-driven `scripts/convert_mlx.py` (delegating `mistral5`/`int4` to `pack_mistral5.py`/`pack_muse_glimmer_int4.py`) + `scripts/logit_parity_probe.py` + `tests/unit/test_convert_mlx.py` + updated [../../mlx_conversion_guide.md](../../mlx_conversion_guide.md) and `scripts/README.md` (`v2.0.539`):
  - Tier 1 lossless vendor repacking: `q4_0_grid` (`k in 8..1` + FP32 LSQ refit, `biases = -8 * scales` in `bfloat16`, zero-group safe, accidental RTN guard on `quant_type == "q4_0"`, scoped fail-closed guard on expected QAT decoder projections), compressed-tensors symmetric `int4 g32` (`--mode ct_int4` / auto-detected), plus `mistral5` and `int4` delegation.
  - Fusion-safe mixed recipes (`uniform`, `moe_8_4`, `moe_8_5`, `moe_8_6`, `moe_8_4_down6`, `4b_g64_body_8b_head`) with `validate_fusion_groups`, isolated `model-vision.safetensors` / `model-audio.safetensors` / `model-mtp.safetensors` shards, `--external-ple` hook, verbatim sidecar copy (no `save_pretrained`, no `.cache/` debris), and `--verify` (`-bias/scale == 8.0`, dequant parity, strict registry reload).
- [x] **2B (Decision 2):** Packed `google/gemma-4-31B-it-qat-q4_0-unquantized` losslessly to `<models-dir>/google/gemma-4-31B-it-qat-4bit-g32` (`411/411` on-grid Q4_0 projections, isolated BF16 `model-vision.safetensors`, zero `-bias/scale` error, within 1 BF16 ULP of source, Gate (a) teacher-forced parity + Gate (b) vs 8-bit recorded in `internal/log/log_2026-12-20.md`).
  - [ ] *(Follow-up when raw source is re-downloaded):* Re-pack `gemma-4-26B-A4B-it-qat-4bit-g32` losslessly from `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` (raw source not currently on disk) and A/B eval against the RTN-shifted copy.
- [x] **2C (Decision 2):** Packed `google/gemma-4-31B-it-qat-q4_0-unquantized-assistant` losslessly with `q4_0_grid` to `<models-dir>/google/gemma-4-31B-it-qat-4bit-g32/mtp` (`23/23` on-grid Q4_0 tensors, nested `mtp/` auto-pairs cleanly alongside `gemma-4-31B-it-8bit` -> `gemma-4-31B-it-mtp`).
- **Gate (passed `v2.0.539`):** `tests/unit/test_convert_mlx.py` (8/8), `scripts/vlm_parity_probe.py` (`ok: true`), `scripts/chain_probe.py --vision` (5/5 exact), `scripts/logit_parity_probe.py` Gate (a) + Gate (b), `scripts/mlx_profile.py`, and isolated side-by-side `tests/eval/run.py` (`gemma-4-31B-it-qat-4bit-g32` 12/12 vs `gemma-4-31B-it-8bit` 11/11; details in `internal/log/log_2026-12-20.md`).

### Wave 3 — Isolated GPU Gen 14 Runtime A/B Experiments
- [x] Chunked `D=512` `full_attention` verify SDPA (`v2.0.542`): benchmarked stock MLX `0.34.0` vs per-row `L=1` loop vs `coderef/omlx/omlx/patches/gemma4_verify_kernel.py` (`max_rows=2` on gen 14) vs custom `R=2` / `R=4` kernels vs pure-MLX `gqa * chunk <= 24` (`chunk=3` on 31B/26B-A4B). Pure-MLX `chunk=3` in `src/heylook_llm/models/_primitives/attention.py` (`HEYLOOK_D512_VERIFY_CHUNK=0` off-switch) beat stock and custom kernels across `ctx=1k..32k` (`L=4` `1024`-thread cliff removed) and eliminated unfused BF16 error at `L=5..7`; sliding `D=256` stays on native `window_size=1024` (faster than looping). Note: `perf_ab.py` (`stock r0` flagged by brief foreign process) + `chain_probe.py --vision` (5/5 exact) in `internal/log/log_2026-12-20.md`.
- [x] Re-swept unclamped `block_size=4..7` on 4-bit QAT 31B + nested `mtp/` (`v2.0.542`): confirmed keeping `default_runtime_block_size=4` with `effective_mtp_block_size` is optimal on default prose sampling (fixed `bs=5/6/7` regressed short decode because verify + draft cost rose faster than `tok/rnd`). Also note `draft_block_size` overrides alone are gated by `effective_mtp_block_size` when `prefer_requested_block_size` is unset.
- [x] Validate `adopt_dense_prefill_linears` (`src/heylook_llm/models/_primitives/kernels/linear_kernels.py`, `DENSE_PREFILL_MIN_ROWS=512`, GPU gen 13/14) exactness on 4-bit QAT 31B: `HEYLOOK_DENSE_PREFILL=1` vs `0` is bit-identical across a 1,536-token prefill (`internal/log/log_2026-12-20.md`, `data/perf/logit_parity_31b_qat_vs_bf16_chat.json`).
- [ ] Add `speculative_argmax_from_hidden` on `Gemma4LanguageModel` (matching `qwen3_5`, `qwen4`, `mistral5`, and `muse_glimmer`) to skip `logit_softcap` on greedy verify (greedy-only; does not move default `temp=1.0`).
- [ ] *(Lower priority — undrafted `T=1` only):* Investigate `K=5376` missing MLX 4-bit `qmv_fast` 512-alignment on `qkv` and `embed_tokens.as_linear` at `T=1` (in addition to `gate_up`, noted in `internal/log/log_2026-12-20.md`); evaluate an MLX `qmv_fast` `K % 256 == 0` fix vs load-time padding on 4-bit `T=1` (padding irrelevant under MTP drafting where target runs `qmv_mma`).
- **Gate:** one isolated uncontended `scripts/perf_ab.py` per change + `scripts/chain_probe.py` exactness + `tests/unit/test_native_gemma4.py`; revert anything that does not beat baseline cleanly.

### Wave 4 — Optional / Future Horizons
- [ ] Evaluate Tier-2 non-QAT calibration quantization (`oQe`-style imatrix + LS refit + Flip-Refinement + output-sensitivity allocation first; `mlx-lm` `dwq` only if `oQe` still trails) for non-QAT checkpoints needing near-lossless 4-bit/5-bit.
- [ ] Evaluate `Affine4`/`Affine8` compression for the 10 `full_attention` layers only if 32k–128k bandwidth dominates real workloads.
- [ ] Keep `src/heylook_llm/models/gemma4/dspark.py` ready if a 31B DSpark drafter ships.

## Exit Rule

When Waves 1–3 finish (or remaining items are deferred), move any parked items to [../BACKLOG.md](../BACKLOG.md), remove the row from [../CURRENT.md](../CURRENT.md), update `docs/wiki/performance_optimizations.md` for any landed runtime behavior, and run `git rm docs/project/active/gemma4-31b-optimization.md` in the closing commit.

## Notes from the dense-prefill session (2026-12-20)

Appended by the session that landed `21bdad7c`; the measurements behind each point are in `internal/log/log_2026-12-20.md`.

- **Split the Wave 2 quality gate in two.** (a) Packing exactness: the packed 4-bit checkpoint against its own BF16 source (`<download-dir>/google_gemma-4-31B-it-qat-q4_0-unquantized`, already on disk) on the same tokens. They should agree to bf16 rounding; anything more is a packing bug. (b) The owner's criterion, quality against the current 8-bit: the QAT weights are a differently trained model, so a KL against `gemma-4-31B-it-8bit` measures QAT drift plus quantization and will not be zero. Agree a threshold with the owner before the run, and read it next to `tests/eval/run.py`.
- **No instrument for (b) exists yet.** `scripts/` has no teacher-forced logit comparison (`probe_qwen4_moe_anatomy.py` is the nearest). One is a Wave 2 prerequisite: the same token stream through both models, per-position KL and top-1 agreement, including a stretch past the sliding window. Speculative acceptance of the QAT pair against the 8-bit pair under identical sampling is a free extra signal from `scripts/perf_ab.py`.
- **`scripts/vlm_parity_probe.py` is not a quality gate here.** With mlx-vlm gone it reports `NATIVE_OK` with no upstream comparison, and its prompts stay below `DENSE_PREFILL_MIN_ROWS`, so it reaches neither the dense prefill route nor a wide prefill chunk. It still checks vision-after-text consistency.
- **Under MTP drafting, verify width decides decode speed.** The target runs at verify width, where 4-bit takes `qmv_mma` and `K=5376` padding does not matter. The Wave 3 `K=5376` item pays only when drafting is off (`drafting_blocker`, prompts past `draft_max_context`); the drafter's widths already divide by 512. Rank it below the D=512 verify SDPA item.
- **Dense prefill on 4-bit:** the unit test bounds the two routes to one bf16 ulp, and whole-model bit identity is recorded only for the 8-bit checkpoint. On the packed 4-bit checkpoint, compare final logits after a long prefill with `HEYLOOK_DENSE_PREFILL=0` against the default before relying on it.
- **Drafter output head:** each draft step projects onto the full vocabulary. At 4-bit that cost shrinks with the weight bytes, so a truncated drafter vocabulary (the assistant config declares `num_centroids`, with `use_ordered_embeddings` false) drops to a Wave 4 idea.
