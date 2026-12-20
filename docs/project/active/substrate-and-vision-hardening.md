# Substrate, `coderef/` Audit & Native VLM Vision Hardening

- **Status:** Active (Design & Plan)
- **Started:** 2026-12-20
- **Baseline:** `v2.0.549` (`afcd16ad`), `main`
- **Stage:** Stage A (Backend Core, 6 `coderef/` gap-audit fixes, and native VLM vision sizing parity)

## Goal & Done Criteria

Close the 6 correctness/parity gaps surfaced by the 5-repo `coderef/` audit (`internal/research/2026-12-20_quantization_landscape_and_gemma4_wave3.md` Part 3) and close the unowned native VLM vision sizing, zero-resample, and `image_max_tokens` parity gap across all 5 native VLM processors (`gemma4`, `qwen3_5`, `qwen4`, `muse_glimmer`, `mistral5`) and `POST /v1/models/{id}/image-plan`.

"Done" means:
- All 6 `coderef/` audit items land with unit coverage (including E2B/E4B mixed `image+audio` masking, `_ExactGemma4Verifier` `per_layer_inputs`, `qmv_mma_min_rows(bits, mode)` with flattened `M = B * T`, pre-`sanitize()` `mtp.*` extraction in `scripts/convert_mlx.py`, `compressed-tensors` `3/5/6`-bit verification or fail-closed guard, and divergent NVFP4 sibling scale check).
- `MuseGlimmerImageProcessor` and `Mistral5ImageProcessor` short-circuit exact-size aligned inputs with zero resampling, matching `qwen3_5`/`qwen4` and `gemma4`.
- `engine.vision.supported_soft_tokens` (e.g. `[70, 140, 280, 560, 1120]` on Gemma 4) stops `POST /v1/models/{id}/image-plan` from clamping budgets at the default `280`, and `image_max_tokens` propagates truthfully into all 5 native VLM processors without silent no-ops.
- `PrefixCacheStore` `mediaSalt` distinguishes aspect-swapped grids with equal token counts, while preserving batch-invariant 1-by-1 ViT encoding in `VisionFeatureCache`.

## Owned Scope & Coordination

- **Owned files (when implementing):**
  - `src/heylook_llm/models/gemma4/language.py` (`_uses_bidirectional_vision`, `_ExactGemma4Verifier` `per_layer_inputs`)
  - `src/heylook_llm/models/_primitives/capabilities.py`, `src/heylook_llm/models/_primitives/kernels/linear_kernels.py`, `src/heylook_llm/models/_primitives/verify_linear.py` (`qmv_mma_min_rows(bits, mode)` + flattened `M = B * T` pad-to-MMA)
  - `scripts/convert_mlx.py`, `scripts/_quant_ops.py`, [../../mlx_conversion_guide.md](../../mlx_conversion_guide.md) (pre-`sanitize()` `mtp.*` extraction, `compressed-tensors` `3/5/6`-bit fail-closed guard, divergent sibling NVFP4 `weight_global_scale` check, opt-in Hadamard benchmark note)
  - `src/heylook_llm/models/{gemma4,qwen3_5,qwen4,muse_glimmer,mistral5}/processor.py`, `src/heylook_llm/providers/{contract,mlx_describe}.py`, `src/heylook_llm/providers/common/{vision_resize,vlm_inputs,mlx_strategies,vision_feature_cache}.py`, `src/heylook_llm/{config,image_plan}.py`
  - `tests/unit/{test_native_gemma4,test_convert_mlx,test_stage3_native_substrate,test_image_plan}.py`
- **Coordination:**
  - Shares `linear_kernels.py` `M = B * T` generalization with [./shared-prefix-batch-decode.md](./shared-prefix-batch-decode.md) Wave 0 — land it here once so Wave 0 does not re-edit `linear_kernels.py`.
  - Does not touch `samplers.py`, `fast_sampling.py`, or `frontend/applets/**`.

## Codebase Ground Truth (2026-12-20 Verified Vision & `coderef/` Audit)

### 1. Native VLM Zero-Resample Status
- `Qwen3VLImageProcessor` (`src/heylook_llm/models/qwen3_5/processor.py` `_resize_video_frames`, reused by `qwen4`) and `Gemma4ImageProcessor` (`src/heylook_llm/models/gemma4/processor.py` `aspect_ratio_preserving_resize`) already short-circuit when `(target_h, target_w) == (H, W)`.
- `MuseGlimmerImageProcessor._process_one` (`src/heylook_llm/models/muse_glimmer/processor.py`) and `Mistral5ImageProcessor.preprocess` (`src/heylook_llm/models/mistral5/processor.py`) currently resample unconditionally even on already `patch_align_px`-aligned inputs.
- `bind_zero_resample_fast_path` (`src/heylook_llm/providers/common/vision_resize.py`) only wraps legacy HF `Qwen2VLImageProcessor*` classes, not the 5 native processors.

### 2. Gemma 4 `280` vs `1120` Soft-Token Lock & `/image-plan` Clamp
- `src/heylook_llm/models/gemma4/processor.py` declares `_SUPPORTED_SOFT_TOKENS = (70, 140, 280, 560, 1120)`, while `processor_config.json` sets the default `max_soft_tokens: 280`.
- `solve_aligned_size_for_budget` (`src/heylook_llm/providers/common/vision_resize.py`) currently clamps `eff_tokens = min(eff_tokens, max_soft_tokens)` to `280`, preventing `POST /v1/models/{id}/image-plan` from recommending `560`- or `1120`-token dense-OCR/UI dimensions.
- `MLXModelConfig` (`src/heylook_llm/config.py`) lacks `image_max_tokens` (unlike `GGUFModelConfig`).

### 3. Batch-Invariant & Resolution-Keyed Vision Caching (Preserve!)
- `src/heylook_llm/providers/common/vision_feature_cache.py` already includes target resolution or token count in every cache key (`qwen_img:{hash}:{T}x{H}x{W}`, `qwen_vid:{hash}:{T}x{H}x{W}`, `gemma4_img:{hash}:{tokens}`, `grid_img:{hash}:{T}x{H}x{W}`) and deliberately encodes missed items 1-by-1 so BF16 ViT features stay bit-identical between single-image `/v1/cache/warm` and multi-image turns.
- Preserve 1-by-1 ViT encoding; verify `PrefixCacheStore` `mediaSalt` in `mlx_strategies.py` also distinguishes same-token-count aspect-swapped grids `(H, W)`.

## Waves

### Wave 1 — `coderef/` Model, Kernel & Converter Hardening (6 Items)
- [ ] Unify `Gemma4TextModel._make_masks` and `Gemma4LanguageModel.chunked_prefill_policy` (`src/heylook_llm/models/gemma4/language.py`) behind one HF-verified `_uses_bidirectional_vision(mm_token_type_ids)` helper so mixed `image+audio` (`mm_token_type_ids == 3`) never diverges between masking and chunking.
- [ ] Forward `per_layer_inputs` through `_ExactGemma4Verifier` (`src/heylook_llm/models/gemma4/language.py`) and add a 2-layer `hidden_size_per_layer_input > 0` parity test in `tests/unit/test_native_gemma4.py`.
- [ ] Add `qmv_mma_min_rows(bits, mode)` in `src/heylook_llm/models/_primitives/capabilities.py` (`3` on non-Ultra GPU gen `13/14`, `4` on Ultra `'d'` / gen `>= 15` / NAX 4-bit, `6` on NAX non-4-bit) and generalize `quantized_head_logits`, `FusedQuantizedLinears.project_raw` (`src/heylook_llm/models/_primitives/kernels/linear_kernels.py`), and `src/heylook_llm/models/_primitives/verify_linear.py` to pad flattened `M = B * T` whenever `2 <= M < qmv_mma_min_rows(bits, mode)` (also evaluate whether standalone `o_proj`/`down_proj` benefit at `M in (2, 3)`).
- [ ] Stash raw `mtp.*` tensors in `scripts/convert_mlx.py` *before* `model.sanitize(weights)` runs (so Qwen 3.5/4's `sanitize` filter keeps protecting `should_shift_norm_weights` while `convert_mlx.py` still writes `model-mtp.safetensors`), plus a unit test in `tests/unit/test_convert_mlx.py`.
- [ ] Verify `compressed_tensors.pack_to_int32` bit-packing layout for `3/5/6`-bit WNA16 or fail closed on `num_bits in (3, 5, 6)` in `scripts/_quant_ops.py` (`2/4/8`-bit are exact `32 // num_bits`).
- [ ] Warn/fail in `convert_compressed_tensors` (`scripts/_quant_ops.py`) when `_SIBLING_FUSION_GROUPS` siblings carry divergent NVFP4 `weight_global_scale` values, and document the opt-in `--hadamard-rotate` R1-only benchmark caution in [../../mlx_conversion_guide.md](../../mlx_conversion_guide.md).
- **Gate:** `tests/unit/test_native_gemma4.py`, `tests/unit/test_convert_mlx.py`, `tests/unit/test_stage3_native_substrate.py`, and `tests/unit/test_mlx_decoupling_boundary.py`.

### Wave 2 — Native VLM Vision Sizing, Zero-Resample & `image_max_tokens` Parity
- [ ] Add exact-size `(resized_w, resized_h) == (width, height)` zero-resample short-circuits to `MuseGlimmerImageProcessor._process_one` (`src/heylook_llm/models/muse_glimmer/processor.py`) and `Mistral5ImageProcessor.preprocess` (`src/heylook_llm/models/mistral5/processor.py`), with unit tests across all 5 native VLM processors.
- [ ] Add optional `supported_soft_tokens: Optional[list[int]] = None` (e.g. `[70, 140, 280, 560, 1120]` on Gemma 4) to `build_vision_contract` (`src/heylook_llm/providers/contract.py`, `src/heylook_llm/providers/mlx_describe.py`, [../../api_contract.md](../../api_contract.md)) and update `solve_aligned_size_for_budget` / `src/heylook_llm/image_plan.py` to bound budgets against the true ceiling (`1120` on Gemma 4, snapping to discrete tiers) instead of clamping at the default `280`.
- [ ] Add `image_max_tokens: Optional[int]` (`EFFECT_PER_REQUEST`) to `MLXModelConfig` (`src/heylook_llm/config.py`, matching `GGUFModelConfig`) — plus decide whether to also accept per-request `image_max_tokens` on `POST /v1/messages`, `POST /v1/cache/warm`, and Presets for consumer apps (`h3 image studio`) — forwarding truthfully into all 5 native VLM processors via `vlm_prepare_inputs` (Gemma 4 largest supported tier `<= image_max_tokens`; Qwen 3.5/3.8/4 `max_pixels = image_max_tokens * patch_align_px**2`; Muse `max_image_tokens`; Mistral 5 area cap), never as a silent no-op.
- [ ] Verify `PrefixCacheStore` `mediaSalt` (`src/heylook_llm/providers/common/mlx_strategies.py`) includes per-span grid dimensions `(T, H, W)` alongside content hash so aspect-swapped grids with equal token counts never collide.
- **Gate:** `tests/unit/test_image_plan.py`, `tests/unit/test_vision_feature_cache.py`, `tests/unit/test_prefix_scoped_media_cache.py`, and live `scripts/vlm_parity_probe.py` + `scripts/chain_probe.py --vision`.

## Exit Rule

When Waves 1–2 finish (or deferred items move to [../BACKLOG.md](../BACKLOG.md)), remove the row from [../CURRENT.md](../CURRENT.md), update `docs/wiki/` and [../../api_contract.md](../../api_contract.md) for any landed contract fields, and run `git rm docs/project/active/substrate-and-vision-hardening.md` in the closing commit.
