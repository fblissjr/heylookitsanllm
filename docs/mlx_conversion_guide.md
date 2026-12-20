# Converting Models to Native MLX (`scripts/convert_mlx.py`)

Last updated: 2026-12-20

Heylook serves its owned MLX model families (`gemma4`, `qwen3_5`, `qwen4`, `mistral5`, `muse_glimmer`, `embedding_gemma2`) and drafters (`gemma4_assistant`, `gemma4_dspark`, `qwen3_5_mtp`, `qwen4_exp_mtp`, `mistral5_mtp`, `dflash2`) directly through `src/heylook_llm/models/registry.py` with zero `mlx-vlm` dependency. Use [`scripts/convert_mlx.py`](../scripts/convert_mlx.py) (backed by pure-MLX math in [`scripts/_quant_ops.py`](../scripts/_quant_ops.py)) as the single native converter, lossless vendor repacker, calibrated `oQe` quantizer, and fusion-safe quantizer.

## Modes (`--mode`)

| Mode | Use when | What it does |
| --- | --- | --- |
| `auto` (default) | Standard conversion | Auto-routes Mistral 5 `params.json` (`mistral5`), Muse-Glimmer QAD INT4 (`int4`), `compressed-tensors` checkpoints (`ct`), QAT `q4_0` unquantized (`qat`), or affine `quantize`. |
| `qat` | Google `*-qat-q4_0-unquantized` & QAT assistants | Recovers the exact learned `Q4_0` `[-8, 7]` `g32` grid (`k in 8..1` step search + FP32 least-squares scale refit -> MLX affine 4-bit `g32`, `biases = -8 * scales` in `bfloat16`). Fails closed on off-grid decoder projections (`self_attn.*_proj`, `mlp.*_proj`, `experts.*`, `switch_glu.*`, `pre_projection`, `post_projection`) while keeping multimodal encoders, norms, and scalars in `bfloat16`. |
| `ct` (alias `ct_int4`) | `compressed-tensors` checkpoints (WNA16 2/4/8-bit sym/asym, MXFP4, MXFP8, NVFP4) | Losslessly repacks `weight_packed` / `weight_scale` (plus packed `weight_zero_point` for asymmetric WNA16 and `weight_global_scale` / `weight_scale_2` for NVFP4) directly onto native MLX layouts with zero grid search. Fails closed on unverified `3/5/6`-bit `pack-quantized` int32 striding, ambiguous unpacked `weight_zero_point == 0` when `symmetric: true` is not declared, raw OCP MX scale byte `255` (NaN sentinel), and divergent NVFP4 global scales across sibling fusion groups. Drops unused `.input_scale` / `.input_global_scale`, and fails closed on non-unit NVFP4 global scales for plain `nn.Linear` unless `--nvfp4-dequant-fallback` is passed (`QuantizedSwitchLinear` MoE layers preserve `global_scale` losslessly). |
| `quantize` | Full-precision BF16 / FP8 checkpoints (fast data-free) | Fusion-safe MLX quantization (`--bits`, `--group-size`, `--quant-mode affine\|mxfp4\|mxfp8\|nvfp4`, `--recipe`). Supports data-free microscale upgrades (`--mxfp4-scale ceil_x\|mlx` using Universal Optimal Scaling `c=7.25`, `--nvfp4-scale 4over6\|mlx` using per-16-group Four-Over-Six selection) and optional architecture-verified offline Hadamard rotation (`--hadamard-rotate`). Refuses accidental RTN on configs carrying `quant_type = "q4_0"` unless `--allow-rtn-on-qat` is passed. |
| `oqe` | Non-QAT BF16 checkpoints needing near-lossless 4/5/6-bit affine | Native pure-MLX calibrated quantization: runs deterministic offline calibration batches (`--calib-file` or built-in diverse corpus) to collect per-module `E[x^2]` imatrix (including per-expert `SwitchLinear` routing with safe `1.0` fallback on zero-token experts; cacheable via `--imatrix-path`), runs BF16-aware weighted alternating LSQ scale/bias refit (Metal simdgroup kernel on GPU), and optionally applies MACaQ Flip-Refinement (`--oqe-refine`, shrunk Gram `H + 3 * diag(H)` coordinate-descent code flips). Emits plain MLX `affine` weights with `bfloat16` `scales`/`biases` and zero runtime overhead. |
| `mistral5` | Raw Mistral 5 `params.json` snapshots | Delegates to `scripts/pack_mistral5.py` (block-contiguous MXFP4/FP8 shards + isolated vision/MTP shards). |
| `int4` | Meta Muse-Glimmer QAD INT4 snapshots | Delegates to `scripts/pack_muse_glimmer_int4.py --mode int4` (lossless `fractional_q4` + mixed vision repack). |

## Quantization Recipes & Rules

1. **QAT `q4_0` & `compressed-tensors` checkpoints (`--mode qat` or `--mode ct`):**
   - Always use `--mode qat` (for `*-qat-q4_0-unquantized`) or `--mode ct` (for `*-qat-w4a16-ct` or any `compressed-tensors` WNA16 / MXFP4 / MXFP8 / NVFP4 checkpoint).
   - Do **not** run plain RTN (`--mode quantize` or `mlx-vlm -q`) on QAT checkpoints: RTN derives a fresh min/max grid whenever a 32-element group does not hit both `-8` and `7`, shifting `-bias / scale` away from `8.0` and adding double-rounding error.
   - Do **not** quantize a QAT checkpoint to 6-bit or 8-bit: the weights already sit on a 4-bit lattice; start from the non-QAT BF16 checkpoint for higher-bit builds.
2. **Non-QAT calibrated 4/5/6-bit affine (`--mode oqe`):**
   - Use `--mode oqe` (with `--oqe-refine` when memory permits Gram matrices) ahead of plain RTN for non-QAT BF16 checkpoints at 4/5/6-bit. Save the imatrix once with `--imatrix-path <file>.safetensors` to reuse across multiple bit/recipe trials.
   - Pass `--no-calib` for fast data-free uniform BF16-aware LSQ scale refit without running calibration forward passes.
3. **Architecture-verified offline Hadamard rotations (`--hadamard-rotate`):**
   - Applies mathematically invariant weight rotations offline at zero runtime cost before quantization (fails closed on unverified architectures):
     - **`gemma4` / `gemma4_text`:** R2-only per-head rotation on sliding-attention layers with separate `v_proj`/`o_proj` (commutes across weightless `v_norm` `RMSNormNoScale`; skips `k_eq_v` full layers and skips R1 because Gemma 4 carries weighted post-norms).
     - **`qwen3_5` / `qwen3_5_moe`:** R1-only residual-stream rotation + pre-norm folding (fuses `input_layernorm`, `post_attention_layernorm`, and final `norm` into downstream projections, sets folded norms to `1.0`, rotates `embed_tokens`, `lm_head`, and `vision_tower` merger outputs, and unties `tie_word_embeddings` when tied; skips R2 because Qwen 3.5 gates attention outputs elementwise).
     - Opt-in caution: R1-only offline rotation changes activation outlier structure unevenly across models and is incompatible with bundled MTP shards that share target embeddings/head (`convert_mlx.py` fails closed when both are present). Benchmark quality against the unrotated baseline before promoting a rotated build.
4. **Non-QAT MoE checkpoints (`--mode quantize` or `--mode oqe` with `--recipe ...`):**
   - `moe_8_4` / `moe_8_5` / `moe_8_6`: keeps attention, GDN/QSA, shared experts, routers, embeddings, and LM head at **8-bit `g64`** while quantizing routed MoE experts (`switch_mlp` / `switch_glu`) to 4/5/6-bit.
   - `moe_8_4_down6`: routed `gate_proj + up_proj` at 4-bit, routed `down_proj` at 6-bit, trunk at 8-bit `g64` (keeps both sibling fusion and the fused 2-launch Metal MoE kernels active).
   - `convert_mlx.py` validates sibling fusion groups (`q/k/v`, `in_proj_{qkv,z,b,a}`, `gate_proj/up_proj`) so mixed recipes never silently break `fuse_quantized_linears`.
5. **Standalone drafters (`gemma4_assistant`, `qwen*_mtp`, `dflash2`):**
   - If the assistant is a QAT checkpoint (`*-qat-q4_0-unquantized-assistant`) whose weights sit on the `Q4_0` grid, pack it losslessly with `--mode qat`.
   - For continuous BF16 assistants, compare `--bits 8 --group-size 64` against `--recipe 4b_g64_body_8b_head` (4-bit `g64` decoder body + 8-bit `g64` tied `embed_tokens` head).
   - Ordered-embedding assistants (`use_ordered_embeddings = true`) and DFlash2 `candidate_selector` codebooks are protected in `bfloat16` automatically.
6. **Format & dtype invariants on Apple Silicon:**
   - Keep `affine` (`bfloat16` `scales` and `biases`) for Gemma 4, Qwen 3.5/3.8, Qwen 4, and Muse-Glimmer. Heylook's fused Metal MoE kernels, sibling projection fusion, `pad4` wide head, and M1/M2-class `DensePrefillQuantizedLinear` are affine + matching `bfloat16` scale paths (`float16` scales silently promote `bfloat16` activations to `float32` and bypass dense prefill).
   - Reserve `mxfp4` (`--mxfp4-scale ceil_x` default) for checkpoints shipped natively in MXFP4 (Mistral 5) or NAX-oriented experiments, and `nvfp4` (`--nvfp4-scale 4over6` default) for offloaded Qwen 4 PLE tables (`--external-ple`).

## What `convert_mlx.py` Protects Automatically

- **Multimodal encoders stay `bfloat16` in isolated shards:** `vision_tower`, `embed_vision`, `audio_tower`, `embed_audio`, and `multi_modal_projector` are never quantized and are written into dedicated `model-vision.safetensors` / `model-audio.safetensors` shards so `skip_vision` / `skip_audio` loads avoid touching media weights.
- **Verbatim sidecar files:** Copies `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`, `processor_config.json`, and `tekken.json` verbatim — never runs `processor.save_pretrained()` and never copies `.cache/` or `.incomplete` debris.
- **Built-in `--verify` gate:** Verifies `-bias / scale == 8.0` (skipping `scale == 0` groups) and dequant parity on expected QAT decoder projections, validates sibling fusion groups, and reloads the written checkpoint strictly through `heylook_llm.models.registry`.

## Worked Examples

Gemma 4 31B or 26B-A4B QAT + matching QAT assistant (paired automatically via nested `mtp/` subfolder, avoiding ambiguity with sibling quant variants such as `8bit` + `-mtp`):

```bash
uv run python scripts/convert_mlx.py \
  <download-dir>/google_gemma-4-31B-it-qat-q4_0-unquantized \
  <models-folder>/google/gemma-4-31B-it-qat-4bit-g32 \
  --mode qat --verify --overwrite

uv run python scripts/convert_mlx.py \
  <download-dir>/google_gemma-4-31B-it-qat-q4_0-unquantized-assistant \
  <models-folder>/google/gemma-4-31B-it-qat-4bit-g32/mtp \
  --mode qat --verify --overwrite
```

Non-QAT calibrated 4-bit affine (`oQe` + MACaQ Flip-Refinement + offline R1 Hadamard rotation on Qwen 3.5/3.8):

```bash
uv run python scripts/convert_mlx.py \
  <download-dir>/Qwen_Qwen3.8-27B \
  <models-folder>/Qwen/Qwen3.8-27B-MLX-oqe4-g64 \
  --mode oqe --oqe-refine --hadamard-rotate \
  --bits 4 --group-size 64 \
  --imatrix-path /tmp/qwen38_27b.imatrix.safetensors --verify
```

Fusion-safe mixed MoE (8-bit trunk, 4-bit routed experts):

```bash
uv run python scripts/convert_mlx.py \
  <download-dir>/Qwen4-35B-A3B \
  <models-folder>/Qwen/Qwen4-35B-A3B-MLX-8bit-e4bit \
  --mode quantize --recipe moe_8_4 --group-size 64 --verify
```

> **Note if using an external `mlx-vlm` environment:** `mlx-vlm convert` defaults to `--quant-method rtn`, which silently re-rounds QAT checkpoints. Always pass `--quant-method qat --q-bits 4 --q-group-size 32` when converting `*-qat-q4_0-unquantized` with `mlx-vlm`, and verify `processor_config.json` and `tokenizer.json` after `save_pretrained`.

## After Converting

- Place the output under a watched `[scan].folders` directory; companion drafters in `<model-dir>/mtp/` (preferred when multiple quant variants share a stem) or sibling `<model-dir>-mtp` auto-pair with zero config.
- Verify with `scripts/logit_parity_probe.py`, `scripts/vlm_parity_probe.py`, `scripts/chain_probe.py`, and side-by-side `uv run python tests/eval/run.py --server http://localhost:8000 --models <new>,<baseline>`.
