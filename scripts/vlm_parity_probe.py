"""Does heylook's MLX vision path generate what mlx-vlm's own loop generates?

Opt-in instrument, never part of a suite: it loads a real model. One model per
process, no server. Run it BEFORE and AFTER any change to the vision prefill,
the pre-filled cache, or VLM position state -- unit tests on fakes cannot see
that class of bug, and the eval bank is blind to it.

    uv run python scripts/vlm_parity_probe.py --model Qwen3.5-0.8B-MLX-8bit
    uv run python scripts/vlm_parity_probe.py --model <id> --tokens 64 --out result.json

HOW IT COMPARES. heylook's path is driven through MLXProvider exactly as a
request would drive it, while a recorder around the provider module's
`vlm_prepare_inputs` captures the tensors it built. Those SAME tensors are then
replayed through `mlx_vlm.generate.ar.generate_step`. Identical inputs on both
sides means a difference can only come from how the prompt was prefilled and
the first tokens were produced -- never from the chat template, the vision
token budget, or the stop set.

Greedy on both sides. That is correct HERE and nowhere else: this is a token
EQUALITY check, and temp 0 is the only regime where two implementations can be
expected to agree token for token. It says nothing about throughput.

WHAT CAN FOOL IT, and what the report carries so you can tell:
- A short comparison is decided by the template (every reply starts the same
  way). --tokens defaults high enough to get past that, and the NEGATIVE
  CONTROL (a second, different image) must change the output or the run is
  vacuous and says so.
- Chunked-vs-unchunked prefill, MoE kernels and 2-D vs 3-D rope are different
  float paths. A divergence where upstream's top-1/top-2 logprob margin is one
  bf16 quantum (NEAR_TIE_MARGIN) is a tie broken by rounding, reported as
  NEAR-TIE rather than as a failure. Once the two sides prefill the same way
  there is no such excuse left, so expect exact MATCH and read a NEAR-TIE as a
  sign the paths have drifted apart again.
- heylook stops at its resolved stop set and generate_step does not stop at
  all. The shared prefix is compared, and when heylook ended early, upstream's
  NEXT token must be a stop token (heylook's engine stops without yielding
  it) -- ending early anywhere else means a token was lost, reported as SHORT.
- Position state on the language model survives between requests. The probe
  runs vision after TEXT and vision after VISION in the same process; both must
  agree with upstream.
- The vision feature cache. The last case repeats an image with the prefix
  cache emptied, so the whole prompt is prefilled from CACHED features; it must
  equal the cold run, and must record a feature-cache hit or it tested nothing.

Everything runs on ONE worker thread inside the provider's generation stream:
MLX streams are thread-local and a forward on the main thread is not the
condition the server runs under.
"""
import argparse
import base64
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _inproc import NEAR_TIE_MARGIN, resolve_config  # noqa: E402  (one bf16 quantum; see there)


def _image(variant: int, *, size: tuple[int, int] = (448, 448)) -> str:
    """A small synthetic picture as a data URI. Two variants that differ enough
    that any model reading the pixels must describe them differently."""
    from PIL import Image, ImageDraw

    w, h = size
    if variant == 0:
        im = Image.new("RGB", (w, h), (30, 120, 200))
        d = ImageDraw.Draw(im)
        d.ellipse((w // 4, h // 4, (3 * w) // 4, (3 * h) // 4), fill=(240, 60, 40))
        d.rectangle((w // 20, int(h * 0.85), w - w // 20, int(h * 0.96)), fill=(40, 180, 70))
    else:
        im = Image.new("RGB", (w, h), (250, 220, 40))
        d = ImageDraw.Draw(im)
        d.polygon([(w // 2, h // 8), (int(w * 0.9), int(h * 0.85)), (int(w * 0.1), int(h * 0.85))], fill=(20, 20, 20))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _resolve_config(model_id: str) -> dict:
    """The provider config the ROUTER would hand MLXProvider (validated: a
    raw dict skips the validator that derives `modalities`, and a vision
    model is then served as text). MLX-only."""
    provider, cfg = resolve_config(model_id)
    if provider != "mlx":
        sys.exit(f"{model_id} is provider={provider}; this probe is MLX-only")
    return cfg


def _request(model_id: str, content, max_tokens: int):
    from heylook_llm.config import ChatRequest

    return ChatRequest.model_validate({
        "model": model_id,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        # Every knob that could make the two sides sample differently, off.
        "temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
        "presence_penalty": 0.0, "repetition_penalty": 1.0,
        "enable_thinking": False, "seed": 0,
    })


def _vision_content(variant: int):
    return [{"type": "image_url", "image_url": {"url": _image(variant)}},
            {"type": "text", "text": "Describe this picture in detail: every shape, its colour, its position, and the background. Write at least six sentences."}]


def _multi_aspect_vision_content():
    return [
        {"type": "image_url", "image_url": {"url": _image(0, size=(384, 256))}},
        {"type": "image_url", "image_url": {"url": _image(1, size=(320, 512))}},
        {"type": "text", "text": "Compare these two pictures: name the dominant colour and shape in the first image and in the second image."},
    ]


def _top1_and_margin(logits) -> tuple[int, float]:
    import mlx.core as mx

    row = logits[0, -1].reshape(-1)
    top2 = mx.sort(row)[-2:]
    return int(mx.argmax(row).item()), float((top2[1] - top2[0]).tolist())


def install_margin_recorder(
    lm,
    calls: list[tuple[int, float]],
    active_flag: list[bool],
    *,
    record_fn=None,
) -> None:
    """Append ``(top-1 token id, top-1/top-2 margin)`` for each ``lm(...)`` call
    that returns logits while ``active_flag[0]`` is True.

    Python ignores instance-level ``__call__`` attributes on normal calls, so
    this attaches a dynamic per-instance subclass of ``type(lm)`` instead.
    The calls are NOT one per emitted token: prefill chunks come first, a
    stop-ended reply has one more call than tokens, and a path that decodes
    without ``lm.__call__`` (the batch-generator fallback) records prefill
    only. ``align_margins`` is what maps them onto tokens.
    """
    compute = _top1_and_margin if record_fn is None else record_fn
    base_cls = type(lm)

    class _RecordingLM(base_cls):
        def __call__(self, *a, **kw):
            out = base_cls.__call__(self, *a, **kw)
            if active_flag[0] and not kw.get("skip_logits", False):
                logits = out.logits if hasattr(out, "logits") else out
                if logits is not None and getattr(logits, "ndim", 0) >= 2:
                    calls.append(compute(logits))
            return out

    _RecordingLM.__name__ = base_cls.__name__
    _RecordingLM.__qualname__ = base_cls.__qualname__
    _RecordingLM.__module__ = base_cls.__module__
    lm.__class__ = _RecordingLM


def align_margins(calls: list[tuple[int, float]], toks: list[int]) -> list[float | None]:
    """The margin behind each emitted token, None where no recorded call
    produced it.

    Greedy decoding emits each call's top-1 token, so the calls that produced
    the reply are the run whose top-1 ids spell out ``toks`` from its first
    token. Counting back from the end instead is wrong whenever the reply
    ends on a stop token (the stop's own call is recorded, the stop is not
    emitted) and whenever decode bypasses ``lm.__call__``: both attach a
    margin to the wrong token, and the margin feeds the NEAR-TIE verdict.
    Ties go to the later run, since prefill calls precede generation.
    """
    ids = [c[0] for c in calls]
    best_off, best_run = None, 0
    for off in range(len(ids)):
        run = 0
        while run < len(toks) and off + run < len(ids) and ids[off + run] == toks[run]:
            run += 1
        if run and run >= best_run:
            best_off, best_run = off, run
    out: list[float | None] = [None] * len(toks)
    if best_off is not None:
        for i in range(best_run):
            out[i] = calls[best_off + i][1]
    return out


def _run(args) -> dict:
    from heylook_llm.mlx_overlay import activate_all_overlays

    activate_all_overlays(log=False)
    import mlx.core as mx
    generate_step = None
    if args.against_mlx_vlm:
        from mlx_vlm.generate.ar import generate_step as _gs

        generate_step = _gs

    from heylook_llm.providers import mlx_provider as mp
    from heylook_llm.providers.common.mlx_stream import generation_stream

    cfg = _resolve_config(args.model)
    if args.step:
        cfg["prefill_step_size"] = args.step
    provider = mp.MLXProvider(args.model, cfg, False)
    provider.load_model()
    assert provider.model is not None
    if not provider.is_vlm:
        sys.exit(f"{args.model} is served as text; nothing to compare")

    captured: list[dict] = []
    prompts: list[str] = []
    heylook_calls: list[tuple[int, float]] = []
    recording_active: list[bool] = [False]
    real_prepare = mp.vlm_prepare_inputs
    lm = getattr(provider.model, "language_model", provider.model)

    def recording_prepare(*a, **kw):
        out = real_prepare(*a, **kw)
        captured.append(dict(out))
        prompts.append(kw.get("prompts"))
        return out

    def reference_prompt(content) -> str:
        """The same request as mlx-vlm renders it itself. Replaying heylook's
        captured tensors (below) cannot see a prompt heylook BUILT wrong --
        until 2026-09-24 every MLX image prompt lacked Qwen's vision markers
        and this probe said MATCH."""
        if generate_step is None:
            return None, None
        from mlx_vlm.prompt_utils import apply_chat_template
        text = next(p["text"] for p in content if p["type"] == "text")
        n_imgs = sum(1 for p in content if p.get("type") == "image_url")
        return apply_chat_template(provider.processor, provider.model.config, text,
                                   num_images=n_imgs, enable_thinking=False)

    mp.vlm_prepare_inputs = recording_prepare
    install_margin_recorder(lm, heylook_calls, recording_active)
    tokenizer = provider.get_tokenizer()
    stop_ids = set(provider._stop_tokens)

    def heylook(content) -> tuple[list[int], list[float]]:
        captured.clear()
        prompts.clear()
        heylook_calls.clear()
        recording_active[0] = True
        try:
            toks = [c.token for c in provider.create_chat_completion(
                _request(args.model, content, args.tokens)) if c.token is not None]
        finally:
            recording_active[0] = False
        return toks, align_margins(heylook_calls, [int(t) for t in toks])

    def upstream() -> tuple[list[int], list]:
        if generate_step is None:
            return [], []
        inputs = captured[0]
        extras = {k: v for k, v in inputs.items()
                  if k not in ("input_ids", "pixel_values", "attention_mask")}
        kw = {} if not args.step else {"prefill_step_size": args.step}
        toks, lps = [], []
        for tok, lp in generate_step(
                inputs["input_ids"], provider.model, inputs.get("pixel_values"),
                inputs.get("attention_mask"), max_tokens=args.tokens,
                temperature=0.0, **kw, **extras):
            toks.append(int(tok))
            lps.append(lp)
        return toks, lps

    def compare(label: str, ours: list[int], theirs: list[int], lps, content=None,
                our_margins: list[float | None] | None = None) -> dict:
        if generate_step is None:
            return {
                "case": label,
                "prompt_matches_mlx_vlm": None,
                "heylook_tokens": len(ours),
                "upstream_tokens": 0,
                "compared": 0,
                "first_divergence": None,
                "heylook_text": tokenizer.decode(ours),
                "verdict": "NATIVE_OK" if ours else "EMPTY",
            }
        if not theirs:
            return {
                "case": label,
                "prompt_matches_mlx_vlm": None,
                "heylook_tokens": len(ours),
                "upstream_tokens": 0,
                "compared": 0,
                "first_divergence": None,
                "heylook_text": tokenizer.decode(ours),
                "verdict": "DIVERGED" if ours else "EMPTY",
            }
        n = min(len(ours), len(theirs))
        first = next((i for i in range(n) if ours[i] != theirs[i]), None)
        prompt_ok = None
        if content is not None and prompts:
            prompt_ok = prompts[0] == reference_prompt(content)
        row = {"case": label, "prompt_matches_mlx_vlm": prompt_ok,
               "heylook_tokens": len(ours), "upstream_tokens": len(theirs),
               "compared": n, "first_divergence": first,
               "heylook_text": tokenizer.decode(ours), "upstream_text": tokenizer.decode(theirs[:n])}
        if first is not None:
            top2 = mx.sort(lps[first].reshape(-1))[-2:]
            up_margin = float((top2[1] - top2[0]).tolist())
            row["upstream_top1_top2_margin"] = up_margin
            hl_margin = (
                our_margins[first]
                if our_margins is not None and first < len(our_margins)
                else None
            )
            if hl_margin is not None:
                row["heylook_top1_top2_margin"] = hl_margin
            near_tie = up_margin <= NEAR_TIE_MARGIN or (
                hl_margin is not None and hl_margin <= NEAR_TIE_MARGIN
            )
            row["verdict"] = "NEAR-TIE" if near_tie else "DIVERGED"
        elif len(ours) < len(theirs):
            # heylook ended first: legitimate only if upstream's NEXT token is
            # a stop token (heylook's engine stops without yielding it).
            row["heylook_stopped_at_upstream_stop"] = theirs[len(ours)] in stop_ids
            row["verdict"] = "MATCH" if theirs[len(ours)] in stop_ids else "SHORT"
        else:
            row["verdict"] = "MATCH" if n else "EMPTY"
        return row

    rows = []
    with mx.stream(generation_stream):
        # Text first, so the first vision run inherits whatever position state
        # a text generation leaves on the language model.
        heylook("Say hello in five words.")
        ours_a, margins_a = heylook(_vision_content(0))
        theirs_a, lps_a = upstream()
        rows.append(compare("vision after text", ours_a, theirs_a, lps_a, _vision_content(0),
                            our_margins=margins_a))

        ours_b, margins_b = heylook(_vision_content(1))
        theirs_b, lps_b = upstream()
        rows.append(compare("vision after vision (different image)", ours_b, theirs_b, lps_b,
                            _vision_content(1), our_margins=margins_b))

        # The same image again with the prefix cache emptied and the vision
        # features kept: the prompt is prefilled in full from CACHED features,
        # and must match the cold run token for token. A run that records no
        # feature-cache hit compared nothing and says so.
        from heylook_llm.providers.common import vlm_engine
        vcache = provider._strategies["vision"]._vision_cache
        hits = vcache.stats()["hits"]
        provider._apc = vlm_engine.make_prefix_cache_store()
        ours_c, margins_c = heylook(_vision_content(1))
        theirs_c, lps_c = upstream()
        row = compare("same image, cached features, fresh prefix cache", ours_c, theirs_c,
                      lps_c, _vision_content(1), our_margins=margins_c)
        row["feature_cache_hit"] = vcache.stats()["hits"] > hits
        row["equals_cold_run"] = ours_c == ours_b
        rows.append(row)

        # Mixed aspect-ratio multi-image request (exercises ragged Gemma 4 lists,
        # per-image hashing, and non-uniform visual grid handling).
        multi_content = _multi_aspect_vision_content()
        ours_m, margins_m = heylook(multi_content)
        theirs_m, lps_m = upstream()
        rows.append(
            compare(
                "multi-image mixed aspect ratios",
                ours_m,
                theirs_m,
                lps_m,
                multi_content,
                our_margins=margins_m,
            )
        )

    control_ok = ours_a != ours_b
    warm = rows[2]
    return {"model": args.model, "tokens": args.tokens, "prefill_step_size": args.step,
            "negative_control_images_differ": control_ok, "cases": rows,
            "ok": control_ok and warm["feature_cache_hit"] and warm["equals_cold_run"]
            and all(r["verdict"] in ("MATCH", "NEAR-TIE", "NATIVE_OK")
                    and r["prompt_matches_mlx_vlm"] is not False for r in rows)}


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--model", required=True, help="exact served MLX model id")
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--step", type=int, default=0,
                    help="prefill_step_size for BOTH sides (0 = each side's default)")
    ap.add_argument("--out", type=Path, help="also write the report as JSON here")
    ap.add_argument("--against-mlx-vlm", action="store_true",
                    help="compare against an externally installed mlx-vlm package")
    args = ap.parse_args()

    with ThreadPoolExecutor(max_workers=1) as pool:
        report = pool.submit(_run, args).result()

    print(json.dumps(report, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
    if not report["negative_control_images_differ"]:
        print("VACUOUS: two different images produced the same tokens", file=sys.stderr)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
