"""Is heylook's MLX vision path consistent with itself on a real model?

Opt-in instrument, never part of a suite: it loads a real model. One model per
process, no server. Run it BEFORE and AFTER any change to the vision prefill,
the pre-filled cache, or VLM position state -- unit tests on fakes cannot see
that class of bug, and the eval bank is blind to it.

    uv run python scripts/vlm_parity_probe.py --model Qwen3.5-0.8B-MLX-8bit
    uv run python scripts/vlm_parity_probe.py --model <id> --tokens 64 --out result.json

WHAT IT CHECKS. heylook's path is driven through MLXProvider exactly as a
request would drive it, greedy, since token equality is only expected there:
- Every case generates something, including a request with two pictures of
  different shapes.
- Two different images must produce different tokens. If they do not, the
  pixels are not reaching the model and the run is vacuous.
- The same image again, with the prefix cache emptied, prefills the whole
  prompt from CACHED vision features. It must equal the cold run token for
  token, and must record a feature-cache hit or it tested nothing.
- Vision runs after TEXT and after VISION in one process, because position
  state on the language model can survive between requests.

WHAT IT CANNOT SEE. There is no outside reference, so a prompt heylook builds
wrong the same way every time passes. Read `text` against the pictures
`_image` draws. For cache reuse across turns use chain_probe.py --vision, and
for edited, added and removed pictures media_matrix.py.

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
from _inproc import resolve_config  # noqa: E402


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
        # Every knob that could make two runs sample differently, off.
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


def _run(args) -> dict:
    from heylook_llm.mlx_overlay import activate_all_overlays

    activate_all_overlays(log=False)
    import mlx.core as mx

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

    tokenizer = provider.get_tokenizer()

    def heylook(content) -> list[int]:
        return [int(c.token) for c in provider.create_chat_completion(
            _request(args.model, content, args.tokens)) if c.token is not None]

    def case(label: str, toks: list[int]) -> dict:
        return {"case": label, "tokens": len(toks), "text": tokenizer.decode(toks)}

    rows = []
    with mx.stream(generation_stream):
        # Text first, so the first vision run inherits whatever position state
        # a text generation leaves on the language model.
        heylook("Say hello in five words.")
        first = heylook(_vision_content(0))
        rows.append(case("vision after text", first))

        cold = heylook(_vision_content(1))
        rows.append(case("vision after vision (different image)", cold))

        # The same image again with the prefix cache emptied and the vision
        # features kept: the prompt is prefilled in full from CACHED features.
        from heylook_llm.providers.common import vlm_engine
        vcache = provider._strategies["vision"]._vision_cache
        hits = vcache.stats()["hits"]
        provider._apc = vlm_engine.make_prefix_cache_store()
        warm_toks = heylook(_vision_content(1))
        warm = case("same image, cached features, fresh prefix cache", warm_toks)
        warm["feature_cache_hit"] = vcache.stats()["hits"] > hits
        warm["equals_cold_run"] = warm_toks == cold
        rows.append(warm)

        # Mixed aspect-ratio multi-image request (exercises ragged Gemma 4 lists,
        # per-image hashing, and non-uniform visual grid handling).
        rows.append(case("multi-image mixed aspect ratios", heylook(_multi_aspect_vision_content())))

    control_ok = first != cold
    return {"model": args.model, "tokens": args.tokens, "prefill_step_size": args.step,
            "negative_control_images_differ": control_ok, "cases": rows,
            "ok": control_ok and warm["feature_cache_hit"] and warm["equals_cold_run"]
            and all(r["tokens"] for r in rows)}


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--model", required=True, help="exact served MLX model id")
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--step", type=int, default=0,
                    help="prefill_step_size (0 = the served default)")
    ap.add_argument("--out", type=Path, help="also write the report as JSON here")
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
