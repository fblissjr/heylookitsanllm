"""Does a restored MLX prompt cache generate what a fresh one does?

Opt-in instrument, never part of a suite: it loads a real model. Run it
before and after any change to the prompt-cache slot, trim, restore or
position state, on each model class the change touches -- unit tests on fakes
stayed green through every live cache failure in this repo, and the eval bank
never hits a restore.

For each hop, the same request runs twice at temperature 0:
  fresh    -- after the model's prefix cache is cleared, so nothing of this
             chain is in it (the store keeps many conversations, so an
             unrelated request no longer evicts it); a fresh run that
             reports reuse fails the probe
  restored -- right after the previous hop, so its prefix is cached
The texts must match.
Hops: extends (multi-turn), then one edit (diverges mid-history).
Only a CHAIN discriminates: single-hop restores have passed on models whose
chained restores were broken. Greedy is right here and nowhere else: this is
a text EQUALITY check, not a throughput measurement. A restored run that
does not report `reused` proves nothing about the restore: every extend
hop is required to restore, an edit may re-prefill (it can diverge before the
earliest kept checkpoint), and the restored hops are printed.

NEAR-TIES. A restored cache and a fresh prefill are different float paths
(different chunking, a copied state), so where the model's top two tokens are
one bf16 quantum apart either can win, and the texts part with nothing wrong.
In-process (the default) the probe judges each divergence the way vLLM's
model tests do: at the FIRST differing token it runs one fresh forward over
the prompt plus the shared reply prefix and reads the top two log-probs.
It is a NEAR-TIE only if the two picked tokens ARE those two and their gap is
at most one quantum (_inproc.NEAR_TIE_MARGIN); the hop is not compared past
it. Anything else is a MISMATCH. Over HTTP (--server) there are no token ids
or log-probs, so every divergence is reported as a mismatch.

Exits 1 on a mismatch or a required restore that did not happen.

  uv run python scripts/chain_probe.py --model ID                # in-process
  uv run python scripts/chain_probe.py --server URL --model ID   # a running server

Results (texts, cache reports, verdicts, commit, conditions) go to --out as
JSON.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--server", help="probe a running server over HTTP (no tie verdicts)")
ap.add_argument("--model", required=True)
ap.add_argument("--max-tokens", type=int, default=48)
ap.add_argument("--config", default="{}",
                help="in-process only: JSON merged into the model's config (a variant, or a moved model_path)")
ap.add_argument("--vision", action="store_true",
                help="run a multi-turn text->image->followup->second-aspect-image cache chain")
ap.add_argument("--out", default="data/chain_probe",
                help="directory for the JSON record (gitignored by default)")
a = ap.parse_args()

# Longer than the MLX prefix cache's checkpoint interval
# (vlm_engine.APC_CHECKPOINT_INTERVAL_TOKENS), so a checkpoint model has a
# boundary to restore from; a shorter prompt proves nothing either way.
SYSTEM = ("You are a concise assistant. Answer in one or two sentences. "
          "Prefer plain words, name the thing you mean, and do not hedge. ") * 8


def http_asker():
    from heylook_llm.auth import client_auth_headers

    def ask(messages):
        body = {"model": a.model, "max_tokens": a.max_tokens, "stream": False,
                "temperature": 0.0, "system": SYSTEM, "messages": messages,
                "thinking": False}
        r = urllib.request.Request(a.server + "/v1/messages", data=json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json", **client_auth_headers()})
        b = json.loads(urllib.request.urlopen(r, timeout=900).read())
        text = "".join(x.get("text") or "" for x in b["content"] if x.get("type") == "text")
        perf = b.get("performance") or {}
        return text, perf.get("cache"), None, text, perf.get("speculative")

    def clear():
        r = urllib.request.Request(a.server + "/v1/cache/clear", method="POST",
                                   data=json.dumps({"model": a.model}).encode(),
                                   headers={"Content-Type": "application/json", **client_auth_headers()})
        if json.loads(urllib.request.urlopen(r, timeout=60).read()).get("deleted_count") != 1:
            sys.exit(f"could not clear {a.model}'s prefix cache; a fresh run would not be fresh")
    return ask, None, clear, lambda: None


def inproc_asker():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _inproc import load_provider, near_tie_verdict

    from heylook_llm.config import ChatRequest
    from heylook_llm.reasoning_parser import parse_reasoning, parser_factory_for

    provider, name, on_worker = load_provider(a.model, json.loads(a.config))
    if name != "mlx":
        sys.exit("the chain probe checks the MLX prefix cache; this model is gguf")
    on_worker(provider.load_model)

    def request(messages):
        return ChatRequest.model_validate({
            "model": a.model, "max_tokens": a.max_tokens, "temperature": 0.0,
            "enable_thinking": False,
            "messages": [{"role": "system", "content": SYSTEM}, *messages]})

    def ask(messages):
        # Compared on the provider's RAW text (stricter), but the history turn
        # is the reply CONTENT, split by the parser the routes use: the split
        # happens above the provider, and a raw harmony reply fed back as
        # assistant content is refused by gpt-oss's template.
        def go():
            req = request(messages)
            text, cache, tokens, spec = "", None, [], None
            for c in provider.create_chat_completion(req):
                text += c.text or ""
                if c.token is not None:
                    tokens.append(int(c.token))
                if getattr(c, "cache", None) is not None:
                    cache = asdict(c.cache)
                if getattr(c, "spec", None) is not None:
                    spec = asdict(c.spec)
            reply, _ = parse_reasoning(text, parser_factory_for(provider, req)())
            return text, cache, tokens, reply, spec
        return on_worker(go)

    def judge(messages, fresh_tokens, restored_tokens):
        return near_tie_verdict(provider, on_worker, request(messages),
                                fresh_tokens, restored_tokens)

    def clear():
        import time

        for _ in range(40):
            if on_worker(provider.clear_cache):
                return
            time.sleep(0.05)
        sys.exit(f"could not clear {a.model}'s prefix cache; a fresh run would not be fresh")

    def close():
        on_worker(lambda: provider.unload(drain=False))

    return ask, judge, clear, close


ask, judge, evict, close = http_asker() if a.server else inproc_asker()


def run_hop(label, msgs, prime):
    evict()
    fresh, fcache, ftoks, reply, fspec = ask(msgs)
    if prime is not None:
        evict()                         # or the restore is of this same prompt
        ask(prime)                      # prime the cache with the previous hop
    restored, rcache, rtoks, _, rspec = ask(msgs)
    hop = {"hop": label, "match": fresh == restored, "fresh_cache": fcache,
           "restored_cache": rcache, "fresh": fresh, "restored": restored,
           # Drafting in force, or not: without this a "drafted" run is
           # unfalsifiable from its own record.
           "fresh_spec": fspec, "restored_spec": rspec}
    if not hop["match"]:
        hop.update(judge(msgs, ftoks, rtoks) if judge else
                   {"verdict": "MISMATCH", "why": "over HTTP: rerun in-process for a tie verdict"})
    return hop, reply


def _synthetic_image_url(variant: int, size: tuple[int, int]) -> str:
    import base64
    import io
    from PIL import Image, ImageDraw

    w, h = size
    bg = (30, 120, 200) if variant == 0 else (240, 210, 40)
    im = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(im)
    if variant == 0:
        draw.ellipse((w // 4, h // 4, (3 * w) // 4, (3 * h) // 4), fill=(240, 60, 40))
    else:
        draw.rectangle((w // 5, h // 5, (4 * w) // 5, (4 * h) // 5), fill=(20, 20, 20))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _build_turns():
    if not a.vision:
        return [
            "Name one planet.",
            "How far is it from the sun, roughly?",
            "What is its largest moon?",
            "Is that moon larger than ours?",
        ], "Name its closest neighbour planet."
    img_landscape = _synthetic_image_url(0, (384, 256))
    img_portrait = _synthetic_image_url(1, (320, 512))
    return [
        "We are going to inspect two images. Reply with READY.",
        [
            {"type": "image_url", "image_url": {"url": img_landscape}},
            {"type": "text", "text": "Name the shape and colours in this first image."},
        ],
        "What colour is the background of that first image?",
        [
            {"type": "image_url", "image_url": {"url": img_portrait}},
            {"type": "text", "text": "Compare this second image with the first one."},
        ],
    ], "Summarize the first image in five words."


questions, edit_question = _build_turns()
hops, convo, prev = [], [], None
try:
    for i, q in enumerate(questions):
        msgs = convo + [{"role": "user", "content": q}]
        hop, fresh = run_hop(f"extend-{i}", msgs, prev)
        hops.append(hop)
        prev = msgs
        convo = msgs + [{"role": "assistant", "content": fresh}]

    # edit hop: rewrite the third user turn (or second in text mode), keep earlier history
    cut = 4 if a.vision and len(convo) >= 4 else 2
    edited = convo[:cut] + [{"role": "user", "content": edit_question}]
    hop, _ = run_hop("edit", edited, prev)
    hops.append(hop)
finally:
    close()

commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = bool(subprocess.run(["git", "status", "--porcelain", "src"], capture_output=True, text=True).stdout.strip())
out = {"model": a.model, "mode": "http" if a.server else "inproc", "commit": commit,
       "src_dirty": dirty, "temperature": 0.0, "max_tokens": a.max_tokens,
       "when": time.strftime("%Y-%m-%dT%H:%M:%S"), "hops": hops}
Path(a.out).mkdir(parents=True, exist_ok=True)
path = Path(a.out) / f"chain_{a.model}_{time.strftime('%Y%m%d-%H%M%S')}.json"
path.write_text(json.dumps(out, indent=2))
for h in hops:
    rc = h["restored_cache"] or {}
    tail = "" if h["match"] else f" {h['verdict']}" + (
        f" at token {h['first_divergence']} (margin {h['margin']})" if "margin" in h else "")
    print(f"{h['hop']:9} match={h['match']} restored={rc.get('outcome')} cause={rc.get('cause')} "
          f"cached={rc.get('cached_tokens')}/{rc.get('prompt_tokens')}"
          f" drafted={(h['restored_spec'] or {}).get('accepted', 'no')}{tail}")
print("wrote", path)
# Per-hop expectation. Every extend hop (the multi-turn follow-up, and the
# exact repeat that opens the chain) MUST restore: if reuse breaks entirely,
# every hop re-prefills, restored == fresh trivially, and only this catches
# it. An edit MAY re-prefill: a checkpoint model keeps a bounded set of
# checkpoints near the end of the previous prompt, so an edit that diverges
# before the earliest one legitimately starts over.
restored = [h["hop"] for h in hops if (h["restored_cache"] or {}).get("outcome") == "reused"]
print("restored:", ", ".join(restored) or "none")
missed = [h["hop"] for h in hops
          if h["hop"].startswith("extend") and h["hop"] not in restored]
ties = [h["hop"] for h in hops if h.get("verdict") == "NEAR-TIE"]
mismatch = [h["hop"] for h in hops if h.get("verdict") == "MISMATCH"]
not_fresh = [h["hop"] for h in hops if (h["fresh_cache"] or {}).get("outcome") == "reused"]
if not_fresh:
    print("FRESH RUN REUSED A PREFIX:", ", ".join(not_fresh))
if missed:
    print("REQUIRED RESTORE MISSED:", ", ".join(missed))
if ties:
    print("NEAR-TIE (not a failure; not compared past the tie):", ", ".join(ties))
if mismatch:
    print("MISMATCH:", ", ".join(mismatch))
if missed or mismatch or not_fresh:
    raise SystemExit(1)
