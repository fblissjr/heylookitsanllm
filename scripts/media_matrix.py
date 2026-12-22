#!/usr/bin/env python3
"""Do images, cache reuse, forks and samplers agree on a real model?

Runs one MLX model in this process through the provider, the way chat and Loom
do, and prints where answers differ from a cold reference:

  images    picture at the start, added later, swapped, removed, second one
            added; each answered cold, after a chat, and after a fork, with
            the tokens each reused
  samplers  one picture conversation under each sampler, twice on one seed;
            the second run without look-ahead decoding, so the two decode
            loops are compared under every setting

  uv run python scripts/media_matrix.py <model id> [images|samplers ...]

A difference is not a verdict. Models that are sensitive to where the prompt
is split (Qwen4) word things differently after any reuse: read the answers.
Speed is ``perf_ab.py``'s job. A marked line, where a fork leaves clearly less to reuse than a chat, is a bug.
"""

from __future__ import annotations

import base64
import io
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _inproc  # noqa: E402

LOG = "".join(
    f"Entry {i}: the keeper checked lamp {i % 7} and wrote the weather down. " for i in range(110)
)
QUESTION = (
    "Name the shape in the picture, its colour and the background colour, "
    "then say what the keeper checked in entry 9."
)
SAMPLERS: dict[str, dict] = {
    "greedy": {"temperature": 0.0},
    "temp+top_p+top_k": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
    "min_p": {"temperature": 1.0, "min_p": 0.05},
    "top_n_sigma": {"temperature": 1.0, "top_n_sigma": 2.0},
    "xtc": {"temperature": 1.0, "xtc_probability": 0.5, "xtc_threshold": 0.1},
    "repetition": {"temperature": 0.7, "repetition_penalty": 1.1},
    "presence": {"temperature": 0.7, "presence_penalty": 0.6},
    "thinking budget": {"temperature": 0.0, "enable_thinking": True, "thinking_budget_tokens": 24},
    "loop guard": {"temperature": 0.7, "enable_thinking": True, "thinking_loop_guard": "standard"},
}


def picture(bg, fg, shape, size):
    from PIL import Image, ImageDraw

    im = Image.new("RGB", size, bg)
    w, h = size
    box = (w // 4, h // 4, 3 * w // 4, 3 * h // 4)
    draw = ImageDraw.Draw(im)
    (draw.ellipse if shape == "circle" else draw.rectangle)(box, fill=fg)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": url}}


def text(t):
    return {"type": "text", "text": t}


def user(*content):
    return {"role": "user", "content": list(content)}


def reply(t):
    return {"role": "assistant", "content": t}


def image_cases():
    a = picture((30, 60, 200), (230, 40, 30), "circle", (448, 320))
    b = picture((240, 220, 40), (10, 10, 10), "square", (320, 512))
    ready = [user(text(LOG + "\nReply READY."))]
    ready_img = [user(a, text(LOG + "\nReply READY."))]
    added = ready + [reply("READY"), user(a, text(QUESTION))]
    swapped = ready + [reply("READY"), user(b, text(QUESTION))]
    removed = ready + [reply("READY"), user(text("What did the keeper check in entry 9?"))]
    start = ready_img + [reply("READY"), user(text(QUESTION))]
    second = added + [
        reply("A red circle on blue; lamp 2."),
        user(b, text("Compare this second picture with the first, briefly.")),
    ]
    return [
        ("picture at start", ready_img, start),
        ("picture added later", ready, added),
        ("picture swapped", added, swapped),
        ("picture removed", added, removed),
        ("second picture added", added, second),
    ]


class Bench:
    def __init__(self, model_id: str, part: str):
        self.model_id = model_id
        # Look-ahead is for undrafted replies, so the sampler part has no drafter.
        overrides = {"draft_model_path": None} if part == "samplers" else {}
        self.prov, _, self.on_worker = _inproc.load_provider(model_id, overrides)
        self.on_worker(self.prov.load_model)

    def request(self, messages, **kw):
        from heylook_llm.config import ChatRequest

        base = {"max_tokens": 28, "temperature": 0.0, "enable_thinking": False}
        return ChatRequest.model_validate(
            {"model": self.model_id, "messages": messages, **base, **kw}
        )

    def chat(self, messages, **kw):
        out, cache, spec, thinking = "", None, None, ""
        for ch in self.prov.create_chat_completion(self.request(messages, **kw)):
            out += ch.text or ""
            thinking += getattr(ch, "thinking", None) or ""
            cache = getattr(ch, "cache", None) or cache
            spec = getattr(ch, "spec", None) or spec
        return {"text": thinking + out, "cached": cache.cached_tokens if cache else 0,
                "drafted": spec is not None}

    def fork(self, messages):
        assert hasattr(self.prov, "create_branch_completion"), "MLX models only"
        out, cached = ["", ""], 0
        arms = [{"temperature": 0.0}, {"temperature": 0.0}]
        for ch in self.prov.create_branch_completion(self.request(messages), arms):
            out[ch.branch_index] += ch.text or ""
            cached = ch.cache.cached_tokens if ch.cache else cached
        return {"text": out[0], "agree": out[0] == out[1], "cached": cached}

    def clear(self):
        for _ in range(40):
            if self.prov.clear_cache():
                return
            time.sleep(0.05)
        raise SystemExit("cache not cleared")

    def images(self):
        for name, before, after in image_cases():
            self.clear()
            cold = self.chat(after)
            self.clear()
            self.chat(before)
            via_chat = self.chat(after)
            self.clear()
            self.fork(before)
            via_fork = self.chat(after)
            forked = self.fork(after)
            runs = [("after chat", via_chat), ("after fork", via_fork), ("fork itself", forked)]
            verdict = "  ".join(
                f"{lab}: {'same' if r['text'] == cold['text'] else 'DIFFERS'} (reused {r['cached']})"
                for lab, r in runs
            )
            # chat also stores its reply, so it can be a few tokens ahead
            short = via_fork["cached"] + 32 < via_chat["cached"]
            flag = "  <-- LESS REUSE AFTER A FORK" if short else ""
            print(f"{name:22s} drafted={cold['drafted']}  {verdict}  arms agree={forked['agree']}{flag}", flush=True)
            for lab, r in [("cold", cold), *runs]:
                if r is cold or r["text"] != cold["text"]:
                    print(f"      {lab}: {r['text'][:150]!r}", flush=True)

    def samplers(self):
        messages = image_cases()[1][2]
        self.chat(messages)
        for name, kw in SAMPLERS.items():
            kw = {"seed": 7, "max_tokens": 64, **kw}
            os.environ.pop("HEYLOOK_LOOKAHEAD", None)
            fast = self.chat(messages, **kw)
            os.environ["HEYLOOK_LOOKAHEAD"] = "0"
            plain = self.chat(messages, **kw)
            os.environ.pop("HEYLOOK_LOOKAHEAD", None)
            same = fast["text"] == plain["text"]
            print(f"{name:18s} {'same' if same else 'DIFFERS'}  {fast['text'][:90]!r}", flush=True)
            if not same:
                print(f"      without look-ahead: {plain['text'][:150]!r}", flush=True)


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return
    print("==", sys.argv[1], flush=True)
    for part in sys.argv[2:] or ["images", "samplers"]:
        bench = Bench(sys.argv[1], part)
        bench.on_worker(getattr(bench, part))
        bench.on_worker(bench.prov.unload)
    sys.stdout.flush()
    os._exit(0)  # the MLX worker thread would keep the process alive


if __name__ == "__main__":
    main()
