#!/usr/bin/env python3
"""Cross-runtime golden parity probe: CoreML ANE vs MLX-BF16 EmbeddingGemma 2.

Verifies cosine agreement, unit-norm/finiteness hygiene, and latency across:
- text (short SearchQuery + long near-2048 tokens exercising seq_2048 on ANE)
- image (compact 140-token ANE bucket 672x480 + large 280-token bucket 960x672)
- audio (short 1.0s + ragged 1.3s + long 26.0s near the 30s AudioANE cap)
- interleaved multimodal ([image, audio], [image, text], [image, text]+prompt,
  [text, image]+prompt, [audio, text], [image, audio, text], and [video, text])
- video (optional 4.0s synthetic MP4 with video_windows when ffmpeg is installed)

Usage:
    uv run python scripts/embedding_ane_parity_probe.py \\
        --server http://127.0.0.1:8000 \\
        --ane-model embeddinggemma-2-ane \\
        --mlx-model embeddinggemma-2-MLX-BF16 \\
        --min-cosine 0.99
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any


def _default_auth_headers(api_key: str | None = None) -> dict[str, str]:
    if api_key:
        return {"x-api-key": api_key}
    try:
        from heylook_llm.auth import client_auth_headers

        return dict(client_auth_headers())
    except Exception:
        return {}


def _http_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    auth_headers: dict[str, str] | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + path
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json", **(auth_headers or {})}
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"{method} {path} -> HTTP {exc.code}: {detail}") from exc


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError(f"dimension mismatch: {len(a)} vs {len(b)}")
    dot = math.fsum(x * y for x, y in zip(a, b))
    na = math.sqrt(math.fsum(x * x for x in a))
    nb = math.sqrt(math.fsum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (na * nb)


def _norm(v: list[float]) -> float:
    return math.sqrt(math.fsum(x * x for x in v))


def _max_abs_diff(a: list[float], b: list[float]) -> float:
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


def _make_synthetic_jpeg_b64(width: int, height: int, seed: int) -> str:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (width, height))
    px = img.load()
    for y in range(height):
        for x in range(width):
            r = (x * 255 // max(1, width - 1) + seed * 37) % 256
            g = (y * 255 // max(1, height - 1) + seed * 73) % 256
            b = ((x + y) * 127 // max(1, width + height - 2) + seed * 113) % 256
            px[x, y] = (r, g, b)
    draw = ImageDraw.Draw(img)
    draw.rectangle(
        [width // 6, height // 6, width // 2, height // 2],
        fill=(220, 60, 40),
        outline=(250, 240, 220),
        width=4,
    )
    draw.ellipse(
        [width // 2, height // 3, width * 5 // 6, height * 5 // 6],
        fill=(40, 170, 210),
        outline=(20, 30, 50),
        width=4,
    )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_synthetic_wav_b64(duration_s: float, *, sample_rate: int = 16_000) -> str:
    n_samples = int(round(duration_s * sample_rate))
    samples = bytearray(n_samples * 2)
    for i in range(n_samples):
        t = i / float(sample_rate)
        # Speech-band harmonics + slow amplitude modulation so long clips vary over time.
        env = 0.55 + 0.45 * math.sin(2.0 * math.pi * 1.7 * t)
        val = env * (
            0.45 * math.sin(2.0 * math.pi * (330.0 + 40.0 * math.sin(2.0 * math.pi * 0.5 * t)) * t)
            + 0.30 * math.cos(2.0 * math.pi * 1120.0 * t)
            + 0.15 * math.sin(2.0 * math.pi * 3400.0 * t)
        )
        s16 = max(-32767, min(32767, int(round(val * 32767.0))))
        struct.pack_into("<h", samples, i * 2, s16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(samples))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_synthetic_video_b64(duration_s: float = 4.0) -> str | None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    with tempfile.TemporaryDirectory(prefix="heylook-parity-vid-") as td:
        out_path = Path(td) / "clip.mp4"
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=640x480:rate=8:duration={duration_s}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        res = subprocess.run(cmd, capture_output=True, check=False)
        if res.returncode != 0 or not out_path.is_file():
            return None
        return base64.b64encode(out_path.read_bytes()).decode("ascii")


def _build_cases(include_video: bool) -> list[dict[str, Any]]:
    long_text = " ".join(
        f"Segment {i}: Apple Neural Engine executes static CoreML graphs while Metal handles unified memory GPU workloads."
        for i in range(65)
    )
    compact_jpg = _make_synthetic_jpeg_b64(672, 480, seed=1)
    short_wav = _make_synthetic_wav_b64(1.0)
    wav_26s = _make_synthetic_wav_b64(26.0)
    wav_36s = _make_synthetic_wav_b64(36.0)
    cases: list[dict[str, Any]] = [
        {
            "name": "text_short_search_query",
            "modality": "text",
            "item": {
                "prompt_name": "SearchQuery",
                "content": [{"type": "text", "text": "a golden retriever running on a sunny beach"}],
            },
        },
        {
            "name": "text_bpe_tricky",
            "modality": "text",
            "item": {
                "prompt_name": "Document",
                "content": [{
                    "type": "text",
                    "text": (
                        "EmbeddingGemma 2: MLXSwiftLMEmbeddingGemma2Engine unbelievable "
                        "antidisestablishmentarianism electroencephalographically | col1 | col2 |"
                    ),
                }],
            },
        },
        {
            "name": "text_long_seq2048",
            "modality": "text",
            "item": {
                "prompt_name": "Document",
                "content": [{"type": "text", "text": long_text}],
            },
        },
        {
            "name": "image_compact_140tok",
            "modality": "image",
            "item": {
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": compact_jpg,
                        },
                    }
                ]
            },
        },
        {
            "name": "image_compact_vt140",
            "modality": "image",
            "vision_tokens": 140,
            "item": {
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": compact_jpg,
                        },
                    }
                ]
            },
        },
        {
            "name": "image_compact_vt280",
            "modality": "image",
            "vision_tokens": 280,
            "item": {
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": compact_jpg,
                        },
                    }
                ]
            },
        },
        {
            "name": "image_large_280tok",
            "modality": "image",
            "item": {
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": _make_synthetic_jpeg_b64(960, 672, seed=2),
                        },
                    }
                ]
            },
        },
        {
            "name": "image_16_9_280tok",
            "modality": "image",
            "item": {
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": _make_synthetic_jpeg_b64(1280, 720, seed=3),
                        },
                    }
                ]
            },
        },
        {
            "name": "image_16_9_vt140",
            "modality": "image",
            "vision_tokens": 140,
            "item": {
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": _make_synthetic_jpeg_b64(1280, 720, seed=3),
                        },
                    }
                ]
            },
        },
        {
            "name": "image_9_16_280tok",
            "modality": "image",
            "item": {
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": _make_synthetic_jpeg_b64(720, 1280, seed=4),
                        },
                    }
                ]
            },
        },
        {
            "name": "audio_short_1s",
            "modality": "audio",
            "item": {
                "content": [
                    {
                        "type": "audio",
                        "source": {
                            "type": "base64",
                            "media_type": "audio/wav",
                            "data": short_wav,
                        },
                    }
                ]
            },
        },
        {
            "name": "audio_ragged_1_3s",
            "modality": "audio",
            "item": {
                "content": [
                    {
                        "type": "audio",
                        "source": {
                            "type": "base64",
                            "media_type": "audio/wav",
                            "data": _make_synthetic_wav_b64(1.3),
                        },
                    }
                ]
            },
        },
        {
            "name": "audio_long_26s",
            "modality": "audio",
            "item": {
                "content": [
                    {
                        "type": "audio",
                        "source": {
                            "type": "base64",
                            "media_type": "audio/wav",
                            "data": wav_26s,
                        },
                    }
                ]
            },
        },
        {
            "name": "audio_26s_windowed",
            "modality": "audio",
            "item": {
                "content": [
                    {
                        "type": "audio",
                        "windows": {"seconds": 12.0, "stride": 6.0},
                        "source": {
                            "type": "base64",
                            "media_type": "audio/wav",
                            "data": wav_26s,
                        },
                    }
                ]
            },
        },
        {
            "name": "audio_36s_windowed",
            "modality": "audio",
            "item": {
                "content": [
                    {
                        "type": "audio",
                        "windows": {"seconds": 20.0, "stride": 16.0},
                        "source": {
                            "type": "base64",
                            "media_type": "audio/wav",
                            "data": wav_36s,
                        },
                    }
                ]
            },
        },
        {
            "name": "interleaved_image_audio",
            "modality": "interleaved",
            "vision_tokens": 140,
            "item": {
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": compact_jpg,
                        },
                    },
                    {
                        "type": "audio",
                        "source": {
                            "type": "base64",
                            "media_type": "audio/wav",
                            "data": short_wav,
                        },
                    },
                ]
            },
        },
        {
            "name": "interleaved_image_text",
            "modality": "interleaved",
            "vision_tokens": 140,
            "item": {
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": compact_jpg,
                        },
                    },
                    {
                        "type": "text",
                        "text": "Smiling playfully while teasing a friend.",
                    },
                ]
            },
        },
        {
            "name": "interleaved_img_txt_prompt",
            "modality": "interleaved",
            "vision_tokens": 140,
            "item": {
                "prompt_name": "SearchQuery",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": compact_jpg,
                        },
                    },
                    {
                        "type": "text",
                        "text": "geometric shapes on a colorful gradient",
                    },
                ],
            },
        },
        {
            "name": "interleaved_txt_img_prompt",
            "modality": "interleaved",
            "vision_tokens": 140,
            "item": {
                "prompt_name": "SearchQuery",
                "content": [
                    {
                        "type": "text",
                        "text": "geometric shapes on a colorful gradient ",
                    },
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": compact_jpg,
                        },
                    },
                ],
            },
        },
        {
            "name": "interleaved_audio_text",
            "modality": "interleaved",
            "item": {
                "content": [
                    {
                        "type": "audio",
                        "source": {
                            "type": "base64",
                            "media_type": "audio/wav",
                            "data": short_wav,
                        },
                    },
                    {
                        "type": "text",
                        "text": "A steady harmonic tone with slow modulation.",
                    },
                ]
            },
        },
        {
            "name": "interleaved_img_aud_txt",
            "modality": "interleaved",
            "vision_tokens": 140,
            "item": {
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/jpeg",
                            "data": compact_jpg,
                        },
                    },
                    {
                        "type": "audio",
                        "source": {
                            "type": "base64",
                            "media_type": "audio/wav",
                            "data": short_wav,
                        },
                    },
                    {
                        "type": "text",
                        "text": "Live camera frame paired with spoken audio.",
                    },
                ]
            },
        },
    ]

    if include_video:
        vid_b64 = _make_synthetic_video_b64(4.0)
        if vid_b64 is not None:
            cases.append(
                {
                    "name": "video_4s_windowed",
                    "modality": "video",
                    "item": {
                        "content": [
                            {
                                "type": "video",
                                "windows": {"seconds": 4.0, "sampling": "fps"},
                                "source": {
                                    "type": "base64",
                                    "media_type": "video/mp4",
                                    "data": vid_b64,
                                },
                            }
                        ]
                    },
                }
            )
            cases.append(
                {
                    "name": "interleaved_video_text",
                    "modality": "interleaved",
                    "item": {
                        "content": [
                            {
                                "type": "video",
                                "source": {
                                    "type": "base64",
                                    "media_type": "video/mp4",
                                    "data": vid_b64,
                                },
                            },
                            {
                                "type": "text",
                                "text": "Color bars and moving test pattern.",
                            },
                        ]
                    },
                }
            )
    return cases


def _discover_models(
    base_url: str,
    ane_arg: str | None,
    mlx_arg: str | None,
    *,
    auth_headers: dict[str, str] | None = None,
) -> tuple[str, str]:
    models = _http_json(base_url, "GET", "/v1/models", auth_headers=auth_headers).get("data", [])
    ane_id = ane_arg
    mlx_id = mlx_arg
    for row in models:
        eng = row.get("engine") or {}
        emb = eng.get("embedding")
        if not emb:
            continue
        if ane_id is None and emb.get("compute") == "ane":
            ane_id = row["id"]
        elif mlx_id is None and emb.get("compute") != "ane" and str((eng.get("runtime") or {}).get("value") or "").startswith("mlx"):
            mlx_id = row["id"]
    if not ane_id or not mlx_id:
        raise RuntimeError(
            f"Could not auto-discover both ANE and MLX embedding models on {base_url} "
            f"(found ane={ane_id!r}, mlx={mlx_id!r}); pass --ane-model and --mlx-model explicitly."
        )
    return ane_id, mlx_id


def _embed_one(
    base_url: str,
    model: str,
    item: dict[str, Any],
    dimensions: int,
    *,
    vision_tokens: int | None = None,
    auth_headers: dict[str, str] | None = None,
) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    payload: dict[str, Any] = {"model": model, "dimensions": dimensions, "input": [item]}
    if vision_tokens is not None:
        payload["vision_tokens"] = vision_tokens
    resp = _http_json(
        base_url,
        "POST",
        "/v1/embeddings",
        payload,
        auth_headers=auth_headers,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    row = resp["data"][0]
    vec = row["embedding"]
    if len(vec) != dimensions or not all(math.isfinite(x) for x in vec):
        raise RuntimeError(f"{model}: invalid embedding vector (len={len(vec)})")
    return row, elapsed_ms


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cross-runtime ANE vs MLX-BF16 EmbeddingGemma 2 parity probe")
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="heylook server base URL")
    parser.add_argument("--api-key", default=None, help="Optional API key (defaults to heylook_llm.auth.client_auth_headers)")
    parser.add_argument("--ane-model", default=None, help="CoreML ANE embedding model ID")
    parser.add_argument("--mlx-model", default=None, help="MLX-BF16 reference embedding model ID")
    parser.add_argument("--dimensions", type=int, default=768, choices=(128, 256, 512, 768))
    parser.add_argument("--min-cosine", type=float, default=0.98, help="Minimum cross-runtime cosine to pass")
    parser.add_argument("--no-video", action="store_true", help="Skip synthetic MP4 video probe")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON report")
    args = parser.parse_args(argv)

    auth_headers = _default_auth_headers(args.api_key)
    ane_model, mlx_model = _discover_models(args.server, args.ane_model, args.mlx_model, auth_headers=auth_headers)
    cases = _build_cases(include_video=not args.no_video)

    results: list[dict[str, Any]] = []
    ane_vecs: dict[str, list[float]] = {}
    mlx_vecs: dict[str, list[float]] = {}
    all_ok = True

    for case in cases:
        vt = case.get("vision_tokens")
        ane_row, ane_ms = _embed_one(
            args.server, ane_model, case["item"], args.dimensions, vision_tokens=vt, auth_headers=auth_headers
        )
        mlx_row, mlx_ms = _embed_one(
            args.server, mlx_model, case["item"], args.dimensions, vision_tokens=vt, auth_headers=auth_headers
        )
        ane_vec = ane_row["embedding"]
        mlx_vec = mlx_row["embedding"]
        ane_vecs[case["name"]] = ane_vec
        mlx_vecs[case["name"]] = mlx_vec
        cos = _cosine(ane_vec, mlx_vec)
        max_diff = _max_abs_diff(ane_vec, mlx_vec)
        ane_norm = _norm(ane_vec)
        mlx_norm = _norm(mlx_vec)
        # Note: compact <=672px images intentionally run in ANE's 140-token bucket by default while MLX uses 280 tokens.
        case_min_cos = 0.97 if case["name"] == "image_compact_140tok" else (0.985 if case["modality"] == "video" else args.min_cosine)
        passed = (
            cos >= case_min_cos
            and abs(ane_norm - 1.0) < 1e-3
            and abs(mlx_norm - 1.0) < 1e-3
        )
        win_cos: float | None = None
        if ane_row.get("windows") and mlx_row.get("windows"):
            if len(ane_row["windows"]) != len(mlx_row["windows"]):
                passed = False
            win_cos = _cosine(ane_row["windows"][0]["embedding"], mlx_row["windows"][0]["embedding"])
            passed = passed and (win_cos >= case_min_cos)
        if not passed:
            all_ok = False
        results.append(
            {
                "case": case["name"],
                "modality": case["modality"],
                "cosine": round(cos, 6),
                "min_cosine": case_min_cos,
                "window0_cosine": round(win_cos, 6) if win_cos is not None else None,
                "max_abs_diff": round(max_diff, 6),
                "ane_norm": round(ane_norm, 6),
                "mlx_norm": round(mlx_norm, 6),
                "ane_ms": round(ane_ms, 1),
                "mlx_ms": round(mlx_ms, 1),
                "passed": passed,
            }
        )

    cross_modal_pairs = [
        ("text_short_search_query", "image_large_280tok"),
        ("text_short_search_query", "audio_short_1s"),
        ("text_short_search_query", "audio_long_26s"),
        ("audio_short_1s", "audio_long_26s"),
        ("text_short_search_query", "text_long_seq2048"),
        ("interleaved_image_audio", "image_compact_vt140"),
        ("interleaved_image_audio", "audio_short_1s"),
        ("interleaved_img_aud_txt", "interleaved_image_audio"),
    ]
    cross_modal: list[dict[str, Any]] = []
    for a_name, b_name in cross_modal_pairs:
        if a_name in ane_vecs and b_name in ane_vecs:
            c_ane = _cosine(ane_vecs[a_name], ane_vecs[b_name])
            c_mlx = _cosine(mlx_vecs[a_name], mlx_vecs[b_name])
            cross_modal.append(
                {
                    "pair": f"{a_name} <-> {b_name}",
                    "ane_cosine": round(c_ane, 6),
                    "mlx_cosine": round(c_mlx, 6),
                    "abs_delta": round(abs(c_ane - c_mlx), 6),
                }
            )

    report = {
        "server": args.server,
        "ane_model": ane_model,
        "mlx_model": mlx_model,
        "dimensions": args.dimensions,
        "min_cosine": args.min_cosine,
        "passed": all_ok,
        "results": results,
        "cross_modal": cross_modal,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"ANE vs MLX-BF16 Parity Probe ({ane_model} vs {mlx_model}, dim={args.dimensions}, min_cos={args.min_cosine})")
        print(f"{'Case':<26} {'Cosine':>9} {'Win0Cos':>9} {'MaxDiff':>9} {'ANE ms':>8} {'MLX ms':>8} {'Status':>7}")
        print("-" * 82)
        for r in results:
            wstr = f"{r['window0_cosine']:.5f}" if r["window0_cosine"] is not None else "   -   "
            status = "PASS" if r["passed"] else "FAIL"
            print(
                f"{r['case']:<26} {r['cosine']:>9.5f} {wstr:>9} {r['max_abs_diff']:>9.5f} "
                f"{r['ane_ms']:>8.1f} {r['mlx_ms']:>8.1f} {status:>7}"
            )
        if cross_modal:
            print("\nCross-Modal Score Band (ANE vs MLX-BF16):")
            print(f"{'Pair':<54} {'ANE cos':>9} {'MLX cos':>9} {'|Delta|':>9}")
            print("-" * 84)
            for cm in cross_modal:
                print(
                    f"{cm['pair']:<54} {cm['ane_cosine']:>9.5f} {cm['mlx_cosine']:>9.5f} {cm['abs_delta']:>9.5f}"
                )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
