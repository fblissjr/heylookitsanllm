#!/usr/bin/env python3
# Live smoke test: the v3 contract and the generation lifecycle, against a
# REAL server, once per ENGINE.
#
# Why this exists. A browser check proves the client behaves -- and little about
# whether the server does (the render suite this was written beside drove the
# page against a STUBBED /v1; it was removed in v2.0.281). Everything the client's preset and lifecycle work rests on
# (a preset store that refuses a duplicate name, params that round-trip onto a
# conversation, a run that DETACHES and finishes after the reader walks away)
# is invisible to it. This is the other half.
#
# Why per ARM and not per provider:
#
#   provider "mlx"  -> mlx-vlm, text-only model   (mlx-text)
#                   -> mlx-vlm, vision model      (mlx-vision)
#   provider "gguf" -> llama-server subprocess    (gguf)
#
# Every MLX model runs on mlx-vlm's engine, but a text model and a vision
# model take different paths through heylook (template path, media, vision
# prefill), so "we covered mlx" is a claim about a config value rather than
# about code. The taxonomy is tests/helpers/engines.py.
#
# This tool NEVER spawns a server -- same rule as tests/eval/run.py. Point
# --server at a running `heylookllm`.
#
# Usage:
#   uv run python tests/smoke/run.py --server http://127.0.0.1:8000
#   uv run python tests/smoke/run.py --server ... --contract-only   # no model loads
#   uv run python tests/smoke/run.py --server ... --arm gguf        # one arm
#   uv run python tests/smoke/run.py --server ... --arm audio       # native STT + streaming TTS
#   uv run python tests/smoke/run.py --server ... --model mlx-text=Qwen3.5-0.8B-MLX-8bit
from __future__ import annotations

import argparse
import base64
import io
import json
import socket
import struct
import subprocess
import sys
import threading
import time
import zlib
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# `tests/` on the path: this runs as a SCRIPT, not under pytest, so nothing has
# inserted the rootdir for us. helpers/ is where shared test code already lives
# (mlx_mock, sse).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from helpers.engines import ARMS, auth_headers, classify, format_coverage, model_size_gb, pick_models  # noqa: E402

SMOKE_ARMS = (*ARMS, "audio")

GREEN, RED, YELLOW, DIM, RESET = "\x1b[32m", "\x1b[31m", "\x1b[33m", "\x1b[2m", "\x1b[0m"

def _wav(freq_hz=440, seconds=0.5, rate=16000):
    """A real mono WAV, stdlib only (same rule as the PNG above).

    SHORT and synthetic on purpose: nothing here judges what the model heard --
    that is the eval bank's job. This exists so an audio part is WELL-FORMED,
    because a malformed one gets rejected by the schema and the 400 below would
    then be the schema's, not the provider's, while reading identically.
    """
    import math
    import struct
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(
            struct.pack("<h", int(20000 * math.sin(2 * math.pi * freq_hz * i / rate)))
            for i in range(int(rate * seconds))))
    return buf.getvalue()


def _png(width=64, height=64):
    """A real RGB PNG, built with stdlib only (the eval bank's rule: no deps).

    NOT a 1x1 pixel. The first version of this harness used one and the vision
    arm failed before the model ever saw it: gemma's aspect-ratio-preserving
    resize hands PIL a degenerate (1,1,1) array and PIL refuses it. A
    degenerate fixture tests the preprocessor's edge handling, which is not
    what a smoke test is for -- it should fail only when the ENGINE is broken.
    """
    raw = b"".join(
        b"\x00" + bytes(
            v for x in range(width)
            for v in ((x * 4) % 256, (y * 4) % 256, 128)
        )
        for y in range(height)
    )

    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9))
            + chunk(b"IEND", b""))


SMOKE_PNG = _png()
SMOKE_WAV = _wav()


# ---------------------------------------------------------------------------
# tiny http
# ---------------------------------------------------------------------------

def call(server, method, path, body=None, timeout=120, raw=False) -> tuple[int, Any]:
    """Returns (status, parsed_or_bytes). Never raises on an HTTP status --
    a 409 IS the assertion in places here."""
    data = json.dumps(body).encode() if body is not None else None
    hdrs = dict(auth_headers())
    if data:
        hdrs["Content-Type"] = "application/json"
    req = urllib.request.Request(
        f"{server}{path}", data=data, method=method,
        headers=hdrs,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read()
            if raw:
                return resp.status, payload
            return resp.status, (json.loads(payload) if payload else None)
    except urllib.error.HTTPError as e:
        payload = e.read()
        try:
            return e.code, json.loads(payload)
        except Exception:
            return e.code, payload.decode(errors="replace")


def _dict(body):
    """A response body as a dict, whatever `call` actually returned.

    `call` yields a parsed dict on success, but None on an empty body and a raw
    STRING when an error body is not JSON. Every read of a field therefore has
    to survive both. It did not: one unguarded `got["params"]` turned a failed
    GET into a TypeError that unwound the whole contract half -- a harness that
    reports a server problem as a crash reports nothing at all.
    """
    return body if isinstance(body, dict) else {}


def _params_of(body):
    return _dict(_dict(body).get("params"))


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------

@dataclass
class Report:
    passed: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)

    def ok(self, name):
        self.passed += 1
        print(f"  {GREEN}✓{RESET} {name}")

    def fail(self, name, why):
        self.failed.append((name, why))
        print(f"  {RED}✗{RESET} {name}\n      {RED}{why}{RESET}")

    def skip(self, name, why):
        self.skipped.append((name, why))
        print(f"  {YELLOW}-{RESET} {name} {DIM}({why}){RESET}")

    def check(self, name, cond, why=""):
        self.ok(name) if cond else self.fail(name, why or "assertion failed")
        return bool(cond)


# ---------------------------------------------------------------------------
# discovery: which engine is each model?  (helpers/engines.py -- shared with
# tests/eval/run.py, because two copies of a taxonomy is one drifting copy)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# provider-independent contract
# ---------------------------------------------------------------------------

def contract_checks(server, r):
    """The store's own rules -- the ones the stubbed render suite fakes.
    No model, no load, seconds."""
    print(f"\n{DIM}-- contract (no model) ------------------------------------{RESET}")
    stamp = f"smoke-{int(time.time())}"
    created = []

    try:
        # -- presets: create, and the DUPLICATE-NAME REFUSAL that "Save as new"
        # now depends on. Before v1.79.26 a duplicate name overwrote silently.
        st, p1 = call(server, "POST", "/v1/presets",
                      {"name": stamp, "system_prompt": "SMOKE PROMPT", "params": {"temperature": 1.23}})
        if not r.check("preset create -> 201", st == 201, f"got {st}: {p1}"):
            return
        created.append(p1["id"])

        st, dup = call(server, "POST", "/v1/presets",
                       {"name": stamp, "system_prompt": "SHOULD NOT LAND", "params": {}})
        r.check("a duplicate preset name is REFUSED, not overwritten", st == 409, f"got {st}: {dup}")

        st, back = call(server, "GET", "/v1/presets")
        row = next((p for p in (back or {}).get("presets", []) if p["id"] == p1["id"]), None)
        r.check("the preset round-trips prompt and params",
                row is not None and row["system_prompt"] == "SMOKE PROMPT"
                and row["params"].get("temperature") == 1.23,
                f"read back {row}")

        # -- update is the ONLY overwrite path (v1.79.26)
        st, upd = call(server, "PUT", f"/v1/presets/{p1['id']}",
                       {"system_prompt": "UPDATED PROMPT"})
        r.check("update overwrites the stored prompt", st == 200 and upd.get("system_prompt") == "UPDATED PROMPT",
                f"got {st}: {upd}")

        # -- a preset carrying NO prompt is storable and stays null: this is the
        # "settings only" state the dropdown now labels.
        st, bare = call(server, "POST", "/v1/presets",
                        {"name": f"{stamp}-bare", "system_prompt": None, "params": {"top_p": 0.9}})
        if st == 201:
            created.append(bare["id"])
            r.check("a promptless preset stores as null, not empty string",
                    bare.get("system_prompt") is None, f"stored {bare.get('system_prompt')!r}")
        else:
            r.fail("a promptless preset is storable", f"got {st}: {bare}")

        # -- conversations: params and the applied-preset stamp round-trip.
        # The drawer's whole scope story rests on params living on the ROW.
        st, conv = call(server, "POST", "/v1/conversations",
                        {"title": stamp, "params": {"temperature": 0.5}, "applied_preset_id": p1["id"]})
        if not r.check("conversation create -> 201", st == 201, f"got {st}: {conv}"):
            return
        created.append(("conv", conv["id"]))

        st, got = call(server, "GET", f"/v1/conversations/{conv['id']}")
        params = _params_of(got) if st == 200 else {}
        r.check("conversation params + preset stamp round-trip",
                st == 200 and params.get("temperature") == 0.5
                and _dict(got).get("applied_preset_id") == p1["id"],
                f"got {st}: read back params={params} stamp={_dict(got).get('applied_preset_id')}")

        st, _ = call(server, "PUT", f"/v1/conversations/{conv['id']}",
                     {"params": {"temperature": 0.9, "top_k": 40}})
        st, got = call(server, "GET", f"/v1/conversations/{conv['id']}")
        params = _params_of(got) if st == 200 else {}
        r.check("a params PUT replaces the bag wholesale",
                st == 200 and params.get("temperature") == 0.9 and params.get("top_k") == 40,
                f"got {st}: read back {params}")

        # -- Phase 3, row 4: chat-template source. TWO mechanisms that must
        # stay on their own providers -- `chat_template_source` is MLX-only
        # (it force-installs a template on the tokenizer at load) and
        # `chat_template_path` is gguf-only (`--chat-template-file`, taken at
        # SPAWN, which is why it requires a reload). The failure mode is
        # silence: setting the wrong one for a provider does nothing at all,
        # and the publisher's embedded template goes on picking your prompt
        # format. Model-free, because the settable set is DERIVED from the
        # provider config classes and the endpoint is where that lands.
        st, opts = call(server, "GET", "/v1/admin/model-options")
        providers = ((opts or {}).get("providers") or {}) if st == 200 else {}
        fields = {prov: {f.get("name") for f in (spec.get("fields") or [])}
                  for prov, spec in providers.items()}
        if st != 200 or not fields:
            r.fail("the two chat-template mechanisms stay on their own providers",
                   f"GET /v1/admin/model-options returned {st}: {str(opts)[:200]}")
        else:
            r.check("chat_template_source is offered for mlx and NOT for gguf",
                    "chat_template_source" in fields.get("mlx", set())
                    and "chat_template_source" not in fields.get("gguf", set()),
                    f"mlx={sorted(fields.get('mlx', set()) & {'chat_template_source', 'chat_template_path'})} "
                    f"gguf={sorted(fields.get('gguf', set()) & {'chat_template_source', 'chat_template_path'})}")
            r.check("chat_template_path is offered for gguf and NOT for mlx",
                    "chat_template_path" in fields.get("gguf", set())
                    and "chat_template_path" not in fields.get("mlx", set()),
                    f"mlx={sorted(fields.get('mlx', set()) & {'chat_template_source', 'chat_template_path'})} "
                    f"gguf={sorted(fields.get('gguf', set()) & {'chat_template_source', 'chat_template_path'})}")

        # -- the list carries `generating`, which is what the composer's third
        # state (Stop for a run this page never subscribed to) is built on.
        st, lst = call(server, "GET", "/v1/conversations")
        row = next((c for c in (lst or {}).get("conversations", []) if c["id"] == conv["id"]), None)
        r.check("the conversation list reports `generating`",
                row is not None and "generating" in row, f"row keys: {sorted(row or {})}")
    finally:
        for item in created:
            if isinstance(item, tuple):
                call(server, "DELETE", f"/v1/conversations/{item[1]}", timeout=30)
            else:
                call(server, "DELETE", f"/v1/presets/{item}", timeout=30)


# ---------------------------------------------------------------------------
# per-engine lifecycle
# ---------------------------------------------------------------------------

@dataclass
class StreamResult:
    saw_delta: bool = False       # any text arrived
    completed: bool = False       # the body ended on its own
    text: str = ""                # the deltas WE saw, exactly
    tail: str = ""                # last of the body, so a failure can say why
    http_error: str | None = None # a non-2xx, surfaced instead of raised

    saved_end_reason: str | None = None  # parsed from heylook_saved, not the tail

    @property
    def ended_complete(self) -> bool:
        """The server's own statement that the run finished rather than failed.
        `heylook_saved` is always last (spec §4) and the error path skips
        message_stop entirely, so a stream can END cleanly having FAILED --
        checking only 'did it finish' reports a dead engine as a passing arm.

        Read from the PARSED event, not by substring-matching `tail`. `tail`
        is the last 1500 bytes, and `end_reason` sits before the `messages`
        array in heylook_saved -- so a run whose answer was long enough to
        push the payload past the window failed this check while the server
        was reporting "complete" correctly. Flaky by ANSWER LENGTH, which is
        the worst kind: it reds the board at random and looks like an engine
        fault."""
        return self.saved_end_reason == "complete"


def stream_until(server, conv_id, body, stop_after_bytes=None, timeout=300,
                 first_delta: "threading.Event | None" = None) -> StreamResult:
    """POST the generate stream. If stop_after_bytes is set, DISCONNECT once
    that much has arrived -- the walk-away this harness exists to check.

    Accumulates the delta text WE saw, which is what makes the walk-away check
    able to fail: comparing the persisted answer against this prefix is how you
    tell "the run detached and finished" from "the server truncated at the
    disconnect". Asserting only that a non-empty assistant row exists is true
    of both.

    Never raises on an HTTP status -- a 409 (run already active) or 503
    (model_overloaded) is a result to report, not a traceback that kills every
    later arm."""
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        f"{server}/v1/conversations/{conv_id}/generate", data=data, method="POST",
        headers={"Content-Type": "application/json", "Accept": "text/event-stream", **auth_headers()},
    )
    res = StreamResult()
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        res.http_error = f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"
        return res
    except OSError as e:
        res.http_error = f"{type(e).__name__}: {e}"
        return res

    read = 0
    buf = b""
    tail = b""
    saved_end_reason = None
    try:
        while True:
            chunk = resp.read(256)
            if not chunk:
                res.completed = True
                break
            read += len(chunk)
            tail = (tail + chunk)[-1500:]
            buf += chunk
            # Consume whole lines only; a split JSON payload waits for its rest.
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line.startswith(b"data: "):
                    continue
                try:
                    evt = json.loads(line[6:])
                except Exception:
                    continue
                # heylook_saved is one line and always last. Read it HERE:
                # the body arrives in 256-byte chunks, so the payload spans
                # many of them and any per-chunk parse sees partial JSON.
                # This loop already waits for whole lines.
                if evt.get("type") == "heylook_saved":
                    saved_end_reason = evt.get("end_reason")
                # CONTENT deltas only: a thinking_delta carries `text` too (v3
                # reads it there), and counting it here made a thinking-only
                # reply look truncated against a content-only persisted row.
                delta = evt.get("delta") or {}
                piece = delta.get("text") if delta.get("type") == "text_delta" else None
                if piece:
                    if first_delta is not None and not res.saw_delta:
                        first_delta.set()  # the stop check presses Stop from here, not a timer
                    res.saw_delta = True
                    res.text += piece
            if stop_after_bytes is not None and res.saw_delta and read >= stop_after_bytes:
                break  # walk away mid-stream
    finally:
        resp.close()
        res.tail = tail.decode(errors="replace")
        res.saved_end_reason = saved_end_reason
    return res


def wait_for_idle(server, conv_id, timeout=300) -> Any:
    """Poll until the conversation stops reporting `generating`. Returns the
    conversation, or None on timeout / a run of failed GETs -- and callers must
    treat None as NO ANSWER, never as 'idle'. Reading `(x or {})` off this
    silently converts a stuck run into a weaker assertion that passes."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        st, conv = call(server, "GET", f"/v1/conversations/{conv_id}", timeout=30)
        if st == 200 and not conv.get("generating"):
            return conv
        time.sleep(1.0)
    return None


def assistant_text(conv) -> str:
    rows = [m for m in (conv or {}).get("messages", []) if m.get("role") == "assistant"]
    return (rows[-1].get("content") or "") if rows else ""


# ---------------------------------------------------------------------------
# Phase 3: the same-feature-two-mechanisms invariants
#
# Each of these is ONE feature with TWO implementations, split by engine. That
# is the reason they belong here and not in a unit test: reasoning from the
# provider Literal hides the second implementation, and only a live run of both
# arms can show that they still agree.
#
# The rule for every row: where the precondition is unmet, report UNCOVERED.
# Do not weaken a check to make it runnable.
# ---------------------------------------------------------------------------

def _messages_probe(server, model_id, content, extra=None, timeout=180):
    """One non-streaming POST /v1/messages. Returns (status, body).

    NON-streaming deliberately. The provider's request guards fire at the first
    next(), which on the streaming path is AFTER the headers have flushed -- so
    the same refusal arrives as a 200 carrying an in-band `error` event
    (messages_api types it invalid_request_error, correctly). Only the
    non-streaming form turns it into the status code these checks read.
    """
    body = {"model": model_id, "max_tokens": 24, "stream": False,
            "messages": [{"role": "user", "content": content}]}
    body.update(extra or {})
    return call(server, "POST", "/v1/messages", body, timeout=timeout)


def conformance_checks(server, r, arm, model_id, caps):
    """Anthropic Messages conformance, against a REAL server (v1.79.39-40).

    Unit tests drive StreamingEventTranslator and the Pydantic models
    DIRECTLY, so they prove the pieces and not the route: every one of them
    stayed green while the two Messages-grammar routes disagreed about
    stop_reason. These go over the wire.

    The image row is the one that matters most. Before 1.79.39 the ONLY
    accepted media spelling was heylook's flat `source_type`, so a
    correctly-formed Anthropic request -- what an Anthropic SDK sends -- was
    a 422 from an endpoint advertising itself as Messages-shaped.
    """
    # 1. stop_reason speaks Anthropic's vocabulary, not the provider's
    #    OpenAI finish_reason. Every arm can run this one.
    st, body = _messages_probe(server, model_id, "Say the single word: ok")
    if r.check(f"{arm}: messages responds", st == 200, f"got {st}: {str(body)[:200]}"):
        stop = (body or {}).get("stop_reason")
        r.check(f"{arm}: stop_reason is Anthropic vocabulary",
                stop in ("end_turn", "max_tokens", "stop_sequence"),
                f"got {stop!r} -- 'stop'/'length' is the provider's OpenAI "
                f"finish_reason reaching the wire unrenamed")

    # 1b. The model STOPS on its own. Every other generation here accepts
    #     max_tokens as an ending, so a stop set that resolved empty (text
    #     MLX models, v2.0.86-87: get_tokenizer handed back the Rust backend)
    #     passed every row while each reply ran to its budget. A one-word
    #     answer with a budget far past it must end on end_turn.
    st, body = _messages_probe(server, model_id, "Reply with the single word: ok",
                               extra={"max_tokens": 512, "thinking": False})
    if st == 200:
        stop = (body or {}).get("stop_reason")
        r.check(f"{arm}: a short answer ends on end_turn, not the budget",
                stop == "end_turn",
                f"got {stop!r} with a 512-token budget for a one-word reply: "
                f"the model's stop tokens are not being honoured")
    else:
        r.fail(f"{arm}: a short answer ends on end_turn, not the budget",
               f"got HTTP {st}: {str(body)[:200]}")

    # 2. Anthropic's NESTED source object is accepted on a media block.
    if "vision" not in caps:
        r.skip(f"{arm}: nested image source accepted",
               "this arm's model does not advertise vision -- the conformance "
               "row that regressed hardest is UNCOVERED here")
    else:
        nested = [
            {"type": "text", "text": "Answer in one word: what colour is this?"},
            {"type": "image",
             "source": {"type": "base64", "media_type": "image/png",
                        "data": base64.b64encode(SMOKE_PNG).decode()}},
        ]
        st, body = _messages_probe(server, model_id, nested)
        detail = str((body or {}).get("detail") if isinstance(body, dict) else body)
        if st == 400 and "text-only" in detail:
            # The row asks whether the SPELLING is accepted, and a 400 saying
            # the model cannot take images means it was never reached -- so
            # UNCOVERED rather than red either way. What this branch means
            # CHANGED at v1.79.43: the capability and the provider's guard now
            # come from one resolver, so an MLX model reaching here is no
            # longer the ordinary over-report it was written for. It is now
            # either an explicit `capabilities` override in models.toml
            # (honoured verbatim, so an operator can still assert something the
            # server will not serve) or a real regression in that shared
            # derivation. Kept, and kept loud, because the second reading is
            # the one worth catching -- a run that lands here should be
            # investigated, not filed as a known wart.
            r.skip(f"{arm}: nested image source accepted",
                   f"UNCOVERED: {model_id} advertises the vision capability and "
                   f"the provider refuses images as text-only, so the spelling "
                   f"was never reached. Since v1.79.43 those two answers share "
                   f"one resolver, so this is either a hand-written "
                   f"`capabilities` override or a regression -- not the "
                   f"derived-from-config.json over-report it used to be")
        else:
            r.check(f"{arm}: nested image source accepted", st == 200,
                    f"got {st} -- a 422 means the server rejected Anthropic's own "
                    f"image spelling. body: {str(body)[:300]}")

    # 3. A thinking block names the field Anthropic names it. Only meaningful
    #    where the model actually produces one.
    if "thinking" not in caps:
        r.skip(f"{arm}: thinking block carries `thinking`",
               "this arm's model does not advertise thinking")
        return
    st, body = _messages_probe(
        server, model_id, "Think briefly, then answer: what is 17 + 25?",
        extra={"thinking": True, "max_tokens": 256})
    if st != 200:
        r.fail(f"{arm}: thinking block carries `thinking`", f"got HTTP {st}: {str(body)[:200]}")
        return
    blocks = (body or {}).get("content") or []
    thinking_blocks = [b for b in blocks if b.get("type") == "thinking"]
    if not thinking_blocks:
        r.skip(f"{arm}: thinking block carries `thinking`",
               "the model returned no thinking block for this prompt -- "
               "UNCOVERED, not passing")
        return
    r.check(f"{arm}: thinking block carries `thinking`",
            bool(thinking_blocks[0].get("thinking")),
            f"block has no non-empty `thinking` field (Anthropic's name); "
            f"keys: {sorted(thinking_blocks[0])}")


def audio_checks(server, r, arm, model_id, caps):
    """Audio input: supported on gguf, must fail LOUDLY on MLX.

    MLX loads audio-capable checkpoints with skip_audio=True -- the tower is
    stripped -- so an audio part that reached generation would be silently
    dropped and answered text-only. That is a wrong answer the user cannot see,
    which is why the guard raises rather than skips, and why this is the row
    worth having first.

    Sent to /v1/messages, NOT to the conversation generate endpoint. The
    conversation path drops media the current model cannot take AT THE WIRE,
    with a per-message disclosure (the mid-conversation model-switch rule), so
    the provider guard is unreachable there BY DESIGN and a check aimed at it
    would pass without ever running the guard. (Near-unreachable rather than
    unreachable: the drop keys on the DERIVED capability, so a hand-written
    `capabilities = ["audio"]` override on an MLX entry would route the part
    through and hit the 400 after all.)
    """
    audio = [
        {"type": "text", "text": "Answer in one word: is this a tone or speech?"},
        {"type": "audio", "source_type": "base64", "media_type": "audio/wav",
         "data": base64.b64encode(SMOKE_WAV).decode()},
    ]
    if arm == "gguf":
        if "audio" not in caps:
            r.skip(f"{arm}: audio is accepted", "this gguf model declares no audio modality "
                                                "-- the supported half of the row is UNCOVERED")
            return
        st, body = _messages_probe(server, model_id, audio)
        r.check(f"{arm}: audio is accepted", st == 200, f"got {st}: {str(body)[:300]}")
        return

    # mlx-text / mlx-vision
    st, body = _messages_probe(server, model_id, audio, timeout=60)
    r.check(f"{arm}: audio is REFUSED, loudly", st == 400,
            f"got {st} -- a 200 means the audio part was dropped and the model "
            f"answered text-only, which is the failure this check exists for. "
            f"body: {str(body)[:300]}")
    if st == 400:
        # The message has to name the way out, or a loud failure is just a
        # failure. gguf is where audio works and the text says so.
        detail = str((body or {}).get("detail") if isinstance(body, dict) else body)
        r.check(f"{arm}: the refusal names gguf as the way to run audio",
                "gguf" in detail.lower(), f"detail: {detail[:200]}")


def thinking_checks(server, r, arm, model_id, caps, thinking=None):
    """Thinking, and thinking DEPTH -- one feature, two mechanisms each.

    Both are detected from the in-force template (plan W2) and reported on
    the row as `engine.thinking`. Depth: MLX passes the template's own depth
    variable as an apply_chat_template kwarg; gguf sends it in
    `chat_template_kwargs`.

    What is checked is that a model ADVERTISING the capability ACCEPTS the
    corresponding request, with a value the MODEL ITSELF offers, and that a
    value it does not offer is refused before any stream (a clean 400, where
    llama-server would answer a raised jinja exception with a 500).
    """
    if "thinking" in caps:
        st, body = _messages_probe(server, model_id, "Name one colour.",
                                   {"thinking": True})
        r.check(f"{arm}: a thinking-capable model accepts enable_thinking",
                st == 200, f"got {st}: {str(body)[:300]}")
    else:
        r.skip(f"{arm}: thinking capability", "this arm's model does not advertise thinking "
                                              "-- that mechanism is UNCOVERED on this arm")

    depth = (thinking or {}).get("depth")
    if "reasoning_effort" in caps and depth:
        # A value from the model's OWN list: the accepted set is per model,
        # read off the row rather than guessed.
        value = (depth.get("values") or [depth.get("default") or "medium"])[-1]
        st, body = _messages_probe(server, model_id, "Name one colour.",
                                   {"reasoning_effort": value})
        r.check(f"{arm}: a depth-capable model accepts a depth it offers ({value})",
                st == 200, f"got {st}: {str(body)[:300]}")
        if depth.get("unknown") != "verbatim":
            st, body = _messages_probe(server, model_id, "Name one colour.",
                                       {"reasoning_effort": "zz-not-offered"})
            r.check(f"{arm}: a depth the model does not offer is a 400 naming its values",
                    st == 400 and all(v in str(body) for v in depth.get("values") or []),
                    f"got {st}: {str(body)[:300]}")
    else:
        r.skip(f"{arm}: thinking depth", "this arm's model does not advertise reasoning_effort "
                                         "-- that mechanism is UNCOVERED on this arm")


# A system prompt long enough that reusing it dominates the request. Plain
# prose, no numbers that a template might reformat.
_CACHE_SYSTEM = " ".join([
    "You are a careful assistant for a small workshop that repairs clocks.",
    "You answer briefly, name the part you mean, and never guess a model year.",
    "When a question is ambiguous you say which reading you took and why.",
    "You prefer the simplest repair that restores the movement to service.",
] * 12)
# A user turn longer than a checkpoint model's snapshot spacing
# (vlm_engine.APC_CHECKPOINT_INTERVAL_TOKENS) times its captures.
_CACHE_QUESTION = " ".join(["Consider the escapement, the mainspring, the balance "
                            "wheel and the gear train in turn."] * 16)


def _reply_text(body) -> str:
    return "".join(b.get("text", "") for b in (body or {}).get("content") or []
                   if b.get("type") == "text")


def presence_penalty_checks(server, r, arm, model_id):
    """A sampler extension field ACTS on the engine, not just arrives.

    Replaced a unit test that read `presence_penalty` off a fake provider's
    last request (v2.0.168): it proved the field crossed the route and nothing
    about the engine. Greedy, one seed: the control pair must match, and the
    penalty must change the reply. A control pair that differs means this
    engine is not deterministic here, which is uncovered, not a pass.

    Prose, not a list: counting 1 to 30 is so confident that the maximum
    penalty (2.0) moved no token on Qwen3.5-0.8B (2026-09-25), which is the
    model being sure, not the penalty missing.
    """
    extra = {"max_tokens": 64, "temperature": 0.0, "seed": 7, "thinking": False}
    prompt = "Write a short paragraph about the sea."
    replies = []
    for penalty in (None, None, 2.0):
        body = dict(extra, **({"presence_penalty": penalty} if penalty else {}))
        st, resp = _messages_probe(server, model_id, prompt, body)
        if st != 200:
            r.check(f"{arm}: presence_penalty A/B ran", False, f"got {st}: {str(resp)[:300]}")
            return
        replies.append(_reply_text(resp))
    if replies[0] != replies[1]:
        r.skip(f"{arm}: presence_penalty changes the reply",
               "two identical greedy seeded requests differed -- no A/B is possible on this arm")
        return
    r.check(f"{arm}: presence_penalty changes the reply", replies[2] != replies[0],
            f"same reply with and without the penalty: {replies[0][:120]!r}")


def _server_pid(server):
    """The pid listening on the server's port, when it is on THIS machine."""
    host = urllib.parse.urlsplit(server)
    if host.hostname not in ("127.0.0.1", "localhost", "::1"):
        return None
    try:
        out = subprocess.run(["lsof", "-nP", "-t", f"-iTCP:{host.port or 80}", "-sTCP:LISTEN"],
                             capture_output=True, text=True, timeout=10).stdout.split()
    except (OSError, subprocess.TimeoutExpired):
        return None
    return int(out[0]) if len(out) == 1 else None


def _footprint_bytes(pid):
    """Physical footprint: Metal buffers count, file-backed pages do not
    (heylook_llm.process_memory's struct; it reports resident size instead)."""
    import ctypes
    from heylook_llm import process_memory as pm
    if pm._LIBPROC is None:
        return None
    info = pm._RusageInfoV2()
    if pm._LIBPROC.proc_pid_rusage(pid, pm._RUSAGE_INFO_V2, ctypes.byref(info)) != 0:
        return None
    return info.ri_phys_footprint


def unload_sweep_checks(server, r, arm, model_id):
    """An explicit unload gives the model's memory back (MLX arms).

    Replaced a unit test that counted a monkeypatched `mx.clear_cache` (v2.0.168).
    Freed MLX arrays go into MLX's buffer cache, not back to the system, so
    without the sweep the process footprint stays where it was; with it, the
    footprint falls by at least half the weights. Needs the server's pid, so
    only a server on this machine is covered.
    """
    pid = _server_pid(server)
    size_gb = model_size_gb(server, model_id)
    before = _footprint_bytes(pid) if pid else None
    if before is None or not size_gb:
        r.skip(f"{arm}: an unload gives the memory back",
               "needs a server on this machine and the model's size -- UNCOVERED")
        return
    st, body = call(server, "POST", f"/v1/admin/models/{urllib.parse.quote(model_id, safe='')}/unload",
                    timeout=120)
    if not r.check(f"{arm}: explicit unload", st == 200 and (body or {}).get("status") == "unloaded",
                   f"got {st}: {body}"):
        return
    after = _footprint_bytes(pid) or before
    fell_gb = (before - after) / 1024 ** 3
    r.check(f"{arm}: an unload gives the memory back", fell_gb >= size_gb / 2,
            f"footprint fell {fell_gb:.2f} GiB for a {size_gb:.2f} GB model")


def cache_reuse_checks(server, r, arm, model_id, caps):
    """Prompt reuse across requests, live (plan W5; also W10's acceptance).

    One relation everywhere, never a count: the follow-up REUSES at least half
    of what the request before it sent. That is what fails under the bugs this
    exists for -- a fresh cache per request (MLX vision, W10) reuses nothing,
    and a template that re-renders a finished turn differently makes a
    checkpointed model fall back to a checkpoint before the history.
    `ineligible` is reported as the known gap it is, never as a pass.
    """
    def ask(messages, system=None):
        body = {"model": model_id, "max_tokens": 24, "stream": False,
                "messages": messages,
                "thinking": False}
        if system:
            body["system"] = system
        return call(server, "POST", "/v1/messages", body, timeout=300)

    def whole(body):
        u = (body or {}).get("usage") or {}
        return (u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0)

    def reply(body):
        return "".join(b.get("text") or "" for b in (body or {}).get("content") or []
                       if b.get("type") == "text")

    def judge(name, first, second):
        cache = ((second or {}).get("performance") or {}).get("cache") or {}
        if cache.get("outcome") == "ineligible":
            r.skip(name, f"known gap ({cache.get('cause') or cache.get('reason')})")
            return
        cached = ((second or {}).get("usage") or {}).get("cache_read_input_tokens")
        if cached is None:
            r.skip(name, "the engine reported no cache count")
            return
        r.check(name, cached * 2 >= whole(first),
                f"reused {cached} of a follow-up whose predecessor sent {whole(first)} "
                f"(cause: {cache.get('cause')}; {cache.get('reason')})")

    # -- a repeated system prompt is reused -----------------------------------
    # The user turns are long on purpose: a checkpoint model snapshots near
    # the END of each prompt, so with a short question those snapshots fall
    # inside the system prompt and this passed while a real first message
    # (longer than the snapshot spacing) restored nothing. Only a snapshot at
    # the system prompt's own end (vlm_engine.install_capture_policy) or a
    # block cache satisfies it now.
    st_a, a = ask([{"role": "user", "content": "Which part keeps time? " + _CACHE_QUESTION}],
                  _CACHE_SYSTEM)
    st_b, b = ask([{"role": "user", "content": "Which part stores the energy? "
                    + _CACHE_QUESTION[::-1]}], _CACHE_SYSTEM)
    if st_a != 200 or st_b != 200:
        r.fail(f"{arm}: a repeated system prompt is reused", f"probes answered {st_a}, {st_b}")
    else:
        judge(f"{arm}: a repeated system prompt is reused", a, b)

    # -- a text follow-up processes about the new turn ------------------------
    turn1 = [{"role": "user", "content": "Name one tool a clockmaker uses."}]
    st_1, t1 = ask(turn1, _CACHE_SYSTEM)
    turn2 = turn1 + [{"role": "assistant", "content": reply(t1) or "A loupe."},
                     {"role": "user", "content": "And what is it for?"}]
    st_2, t2 = ask(turn2, _CACHE_SYSTEM)
    if st_1 != 200 or st_2 != 200:
        r.fail(f"{arm}: a text follow-up reuses the conversation", f"turns answered {st_1}, {st_2}")
    else:
        judge(f"{arm}: a text follow-up reuses the conversation", t1, t2)

    # -- a conversation reuses its history after another one ran ------------
    # A, then an unrelated B, then A's next turn: switching chats must not
    # cost A its history (the MLX store once kept one request's snapshots).
    other = [{"role": "user", "content": "Unrelated: " + _CACHE_QUESTION[::-1]}]
    st_x, _ = ask(other)
    st_3, t3 = ask(turn2 + [{"role": "assistant", "content": reply(t2) or "To see."},
                            {"role": "user", "content": "Is it expensive?"}], _CACHE_SYSTEM)
    name = f"{arm}: a conversation reuses its history after another one ran"
    if st_2 != 200 or st_x != 200 or st_3 != 200:
        r.fail(name, f"turns answered {st_2}, {st_x}, {st_3}")
    else:
        judge(name, t2, t3)

    # -- an image conversation reuses its history --------------------------
    if "vision" not in caps:
        r.skip(f"{arm}: an image conversation reuses its history",
               "this arm's model does not advertise vision -- UNCOVERED on this arm")
        return
    def image(png):
        return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                           "data": base64.b64encode(png).decode()}}
    img1 = [{"role": "user", "content": [
        {"type": "text", "text": "Describe this image in one sentence."}, image(SMOKE_PNG)]}]
    st_1, i1 = ask(img1)
    history = img1 + [{"role": "assistant", "content": reply(i1) or "A gradient."}]
    # A text follow-up about the same image: the common case, and W10's
    # main win on MLX (every turn used to re-prefill the image).
    st_2, i2 = ask(history + [{"role": "user", "content": "What colours does it use?"}])
    if st_1 != 200 or st_2 != 200:
        r.fail(f"{arm}: an image conversation reuses its history", f"turns answered {st_1}, {st_2}")
    else:
        judge(f"{arm}: an image conversation reuses its history", i1, i2)
    # A turn that ADDS an image. On MLX, mlx-vlm's prefix cache keys a
    # request's images as ONE hash, so a new image changes every key and
    # the turn re-prefills; the engine reports it as cause `new_image_set`
    # (owner decision 2026-09-23: accepted, recorded in
    # internal/claude/w10/apc_new_image_turns.md). gguf reuses here.
    st_3, i3 = ask(history + [{"role": "user", "content": [
        {"type": "text", "text": "And this one?"}, image(_png(48, 48))]}])
    name = f"{arm}: a new-image turn reuses the history"
    if st_3 != 200:
        r.fail(name, f"answered {st_3}")
    elif (((i3 or {}).get("performance") or {}).get("cache") or {}).get("cause") == "new_image_set":
        r.skip(name, "known gap (new_image_set): the MLX prefix cache keys a request's "
                     "images as one hash, so a turn that adds an image re-prefills")
    else:
        judge(name, i1, i3)


def arm_checks(server, r, arm, model_id, load_timeout):
    print(f"\n{DIM}-- {arm}: {model_id} ---------------------------------------{RESET}")

    st, loaded = call(server, "POST", f"/v1/models/{urllib.parse.quote(model_id, safe='')}/load?warm=true",
                      timeout=load_timeout)
    # `warmed` matters: the endpoint returns 200 with warmed=false + warm_error
    # when the first forward pass RAISED -- the single most informative signal
    # a smoke test can collect, and it used to be discarded into `_`.
    if not r.check(f"{arm}: load + warm",
                   st == 200 and (loaded or {}).get("warmed") is not False,
                   f"load returned {st}: {(loaded or {}).get('warm_error') or loaded}"):
        r.skip(f"{arm}: lifecycle", "model would not load or warm")
        return

    st, models = call(server, "GET", "/v1/models", timeout=30)
    caps = next((set(m.get("capabilities") or []) for m in models["data"] if m["id"] == model_id), set())
    thinking = next(((m.get("engine") or {}).get("thinking") for m in models["data"]
                     if m["id"] == model_id), None)

    # Phase 3 rows, before the lifecycle: they are cheap (one short
    # non-streaming request each) and they run on a model that is now loaded
    # and warm. A failure here says something about the ENGINE rather than
    # about the store, so it is worth knowing before the long checks.
    audio_checks(server, r, arm, model_id, caps)
    thinking_checks(server, r, arm, model_id, caps, thinking)
    conformance_checks(server, r, arm, model_id, caps)
    cache_reuse_checks(server, r, arm, model_id, caps)
    presence_penalty_checks(server, r, arm, model_id)

    conv_id = None
    try:
        # Thinking OFF for the lifecycle checks (v1.79.66): they assert on
        # persisted CONTENT, and since v1.79.62 a thinking-capable model thinks
        # by default, so a small model's whole budget went into the thinking
        # block and "the reply persisted" read an empty content field as a
        # lost reply. Thinking has its own checks above.
        st, conv = call(server, "POST", "/v1/conversations",
                        {"title": f"smoke-{arm}", "model_id": model_id,
                         "params": {"max_tokens": 400, "temperature": 0.7,
                                    "enable_thinking": False}})
        if not r.check(f"{arm}: conversation create", st == 201, f"got {st}: {conv}"):
            return
        conv_id = conv["id"]

        def say(text):
            """Append a user turn. CHECKED: _refuse_while_generating 409s an
            append while a run is active, and an unchecked 409 silently changes
            what the next generation is testing."""
            st, _ = call(server, "POST", f"/v1/conversations/{conv_id}/messages",
                         {"role": "user", "content": text})
            return st == 201

        # -- an ordinary generation completes and persists ------------------
        content = "Say hello in one short sentence."
        if arm == "mlx-vision":
            content = [
                {"type": "text", "text": "Reply with one short sentence about this image."},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                             "data": base64.b64encode(SMOKE_PNG).decode()}},
            ]
        if not r.check(f"{arm}: user message accepted", say(content), "append refused"):
            return

        res = stream_until(server, conv_id, {"mode": "append"})
        # ended_complete, not just `completed`: the error path yields an error
        # event, persists the partial and ends the body cleanly, so "it finished"
        # is true of a FAILED run too.
        r.check(f"{arm}: a generation streams and completes",
                res.saw_delta and res.completed and res.ended_complete,
                f"delta={res.saw_delta} completed={res.completed} "
                f"end_reason_complete={res.ended_complete} err={res.http_error} "
                f"tail={res.tail[-300:]!r}")
        conv = wait_for_idle(server, conv_id)
        r.check(f"{arm}: the reply persisted", bool(assistant_text(conv)),
                "no assistant content" if conv is not None else "the run never went idle")

        # -- an image's tokens are actually COUNTED ---------------------------
        # An image is one placeholder in the text render but hundreds of
        # positions in input_ids. The old vision path handed mlx-lm a
        # one-token seed after its own prefill, and every vision request
        # reported input_tokens=1 until v2.0.47.
        #
        # SELF-CALIBRATING on purpose: the same text, with and without the
        # image, and the image arm must be HIGHER. A fixed threshold would need
        # a number per model and per projector; the comparison needs neither,
        # and it is what discriminates -- under the bug the image arm reported
        # 1, i.e. LOWER than the text arm, so "> 1" alone would have been a
        # weaker check than the one the bug actually fails.
        if arm == "mlx-vision":
            probe = {"model": model_id, "max_tokens": 4, "stream": False}
            say_it = {"type": "text", "text": "Reply with one short sentence."}
            st_t, body_t = call(server, "POST", "/v1/messages",
                                {**probe, "messages": [{"role": "user", "content": [say_it]}]})
            st_i, body_i = call(server, "POST", "/v1/messages",
                                {**probe, "messages": [{"role": "user", "content": [
                                    say_it,
                                    {"type": "image", "source": {
                                        "type": "base64", "media_type": "image/png",
                                        "data": base64.b64encode(SMOKE_PNG).decode()}},
                                ]}]})
            if st_t != 200 or st_i != 200:
                r.skip(f"{arm}: an image's tokens reach the usage report",
                       f"probe did not answer 200 (text={st_t} image={st_i})")
            else:
                # The WHOLE prompt is processed + reused (v2.0.78: usage is
                # Anthropic-shaped, input_tokens = processed only), so a cache
                # hit on the text arm cannot shrink it below the image arm's.
                def whole(body):
                    u = body.get("usage") or {}
                    if not isinstance(u.get("input_tokens"), int):
                        return None
                    return u["input_tokens"] + (u.get("cache_read_input_tokens") or 0)
                text_in, img_in = whole(body_t), whole(body_i)
                r.check(f"{arm}: an image's tokens reach the usage report",
                        isinstance(text_in, int) and isinstance(img_in, int)
                        and img_in > text_in,
                        f"same prompt, +1 image: whole prompt went {text_in} -> {img_in}. "
                        f"An image is one placeholder in the text render but hundreds "
                        f"of positions in input_ids; if the image arm is not higher, "
                        f"the expansion is not being counted.")

        # -- THE walk-away check --------------------------------------------
        # Disconnect mid-stream. The run must DETACH and commit the WHOLE
        # answer. The discriminating comparison is against the prefix WE saw:
        # if the server truncated at the disconnect, the persisted answer is
        # that prefix. Asserting only "a non-empty assistant row exists" is
        # equally true of a truncation, which is the bug this arm exists for.
        if not r.check(f"{arm}: second user message accepted",
                       say("Count slowly from one to twenty, one number per line."),
                       "append refused (is a run still active?)"):
            return
        # Greedy: this checks persistence, not sampling. At 0.7 a small model
        # sometimes answered "1" and ended the turn (Qwen3.5-0.8B after an
        # image turn: <|im_end|> sits right at the top_p boundary), and a
        # whole reply the size of what we saw cannot tell a detach from a
        # truncation.
        res = stream_until(server, conv_id, {"mode": "append", "overrides": {"temperature": 0}},
                           stop_after_bytes=400)
        if res.http_error or not res.saw_delta:
            r.skip(f"{arm}: a walked-away run finishes and commits",
                   res.http_error or "no delta arrived before the disconnect")
            # Wait it out regardless: a run left active 409s every later append
            # and every later check in this arm then measures THIS generation.
            wait_for_idle(server, conv_id, timeout=300)
        else:
            r.check(f"{arm}: disconnected mid-stream", not res.completed,
                    "the stream ended on its own before we could disconnect")
            conv = wait_for_idle(server, conv_id, timeout=300)
            final = assistant_text(conv)
            if conv is None:
                r.fail(f"{arm}: a walked-away run finishes and commits",
                       "the run never went idle -- no answer either way")
            else:
                r.check(f"{arm}: a walked-away run finishes and commits",
                        len(final) > len(res.text),
                        f"persisted {len(final)} chars vs the {len(res.text)} we saw before "
                        f"disconnecting -- the run was TRUNCATED at the disconnect, not detached")

        # -- Stop keeps the partial, and only the partial --------------------
        if not r.check(f"{arm}: third user message accepted",
                       say("Count slowly from one to one thousand, one number per line."),
                       "append refused"):
            return
        holder = {}
        started = threading.Event()

        def _run():
            # Only this thread writes holder; only the main thread reads it,
            # and only after join().
            #
            # Stop is pressed the moment the FIRST delta arrives, not after a
            # fixed sleep: with a three-second timer a fast model finished
            # first and the Stop path was skipped on that arm every run
            # (v1.79.66), and a longer prompt did not help because a small
            # model abbreviates a long count. The 4000-token override keeps
            # the cap from ending the run for us. The skip branch below stays
            # as the honest answer if the whole reply lands as one delta.
            try:
                holder["res"] = stream_until(server, conv_id,
                                             {"mode": "append", "overrides": {"max_tokens": 4000}},
                                             first_delta=started)
            except Exception as e:  # pragma: no cover -- transport oddities
                holder["err"] = e
        th = threading.Thread(target=_run, daemon=True)
        th.start()
        started.wait(30.0)
        st, _ = call(server, "DELETE", f"/v1/conversations/{conv_id}/generate", timeout=30)
        th.join(timeout=120)
        res_stop = holder.get("res")
        finished_first = bool(res_stop and (res_stop.ended_complete or res_stop.completed))
        # 200 ONLY -- a 404 means "no active generation", i.e. nothing was
        # stopped, and accepting it passed the Stop path without exercising it.
        # But a 404 because the run FINISHED inside our sleep window is an
        # unexercised check, not a failed one: a fast small model answers well
        # inside 3s. Say so rather than either passing or failing falsely.
        if (st == 404 or not started.is_set()) and finished_first:
            r.skip(f"{arm}: stop", "the run completed before Stop could be pressed "
                                   "(fast model) -- the Stop path was not exercised")
            return
        r.check(f"{arm}: stop accepted", st == 200,
                f"stop returned {st} (404 = nothing was running, so nothing was stopped)")
        r.check(f"{arm}: the stopped stream ended", not th.is_alive() and "err" not in holder,
                f"thread alive={th.is_alive()} err={holder.get('err')}")
        conv = wait_for_idle(server, conv_id, timeout=120)
        stopped_text = assistant_text(conv)
        r.check(f"{arm}: the conversation is idle after a stop", conv is not None,
                "still reported generating")
        # The endpoint's contract is that the partial IS persisted. Nothing used
        # to look at the content at all, so a regression that dropped it entirely
        # passed this arm unchanged.
        r.check(f"{arm}: the stop persisted its partial", bool(stopped_text),
                "the aborted run committed no content")
    finally:
        if conv_id:
            call(server, "DELETE", f"/v1/conversations/{conv_id}", timeout=60)

    # Last: it unloads the model the checks above ran on.
    if arm != "gguf":
        unload_sweep_checks(server, r, arm, model_id)


# ---------------------------------------------------------------------------
# opt-in native audio arm (--arm audio: STT + streaming TTS + prosody)
# ---------------------------------------------------------------------------

def _voice_reference_wav(seconds: float = 1.4, rate: int = 24000) -> bytes:
    """Synthetic speech-band harmonic WAV so ECAPA-TDNN sees non-degenerate voiced energy."""
    import math
    import wave

    n = int(rate * seconds)
    frames = bytearray()
    for i in range(n):
        t = i / float(rate)
        env = 0.55 + 0.35 * math.sin(2.0 * math.pi * 3.0 * t)
        f0 = 145.0 + 12.0 * math.sin(2.0 * math.pi * 1.5 * t)
        s = env * (
            0.55 * math.sin(2.0 * math.pi * f0 * t)
            + 0.28 * math.sin(2.0 * math.pi * 2.0 * f0 * t)
            + 0.14 * math.sin(2.0 * math.pi * 3.0 * f0 * t)
        )
        frames.extend(struct.pack("<h", max(-30000, min(30000, int(18000.0 * s)))))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(frames))
    return buf.getvalue()


def _multipart_form(
    fields: dict[str, str],
    files: dict[str, tuple[str, bytes, str]],
) -> tuple[bytes, str]:
    boundary = f"----heylooksmoke{int(time.time() * 1000)}"
    body = bytearray()
    for k, v in fields.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode())
        body.extend(str(v).encode("utf-8"))
        body.extend(b"\r\n")
    for field_name, (filename, payload, mime) in files.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode()
        )
        body.extend(f"Content-Type: {mime}\r\n\r\n".encode())
        body.extend(payload)
        body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def _call_with_headers(
    server: str,
    method: str,
    path: str,
    *,
    json_body: Any = None,
    raw_data: bytes | None = None,
    content_type: str | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout: int = 120,
) -> tuple[int, dict[str, str], bytes]:
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        ctype = "application/json"
    else:
        data = raw_data
        ctype = content_type
    hdrs = dict(auth_headers())
    if ctype:
        hdrs["Content-Type"] = ctype
    if extra_headers:
        hdrs.update(extra_headers)
    req = urllib.request.Request(f"{server}{path}", data=data, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp_hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, resp_hdrs, resp.read()
    except urllib.error.HTTPError as e:
        resp_hdrs = {k.lower(): v for k, v in e.headers.items()} if e.headers else {}
        return e.code, resp_hdrs, e.read()


def audio_arm_checks(server: str, r: Report, pinned_ids: list[str], load_timeout: int) -> None:
    """Live STT + streaming TTS + voice-cache header + prosody trajectory smoke checks."""
    import math

    print(f"\n{DIM}-- arm: audio (native STT + streaming TTS) ---------------{RESET}")
    st_m, models_body = call(server, "GET", "/v1/models")
    if not r.check("audio: GET /v1/models -> 200", st_m == 200 and isinstance(models_body, dict),
                   f"got {st_m}: {models_body}"):
        return

    all_rows = list(models_body.get("data") or [])
    audio_rows = [m for m in all_rows if (m.get("engine") or {}).get("audio")]
    if not audio_rows:
        r.skip("audio: whole arm", "no audio models served on this server")
        return

    by_id = {m["id"]: m for m in audio_rows}
    pinned_stt: str | None = None
    pinned_tts: str | None = None
    for pid in pinned_ids:
        if pid not in by_id:
            r.fail("audio: pinned --model audio=ID exists",
                   f"{pid!r} is not a served audio model (have {sorted(by_id)})")
            return
        pkind = ((by_id[pid].get("engine") or {}).get("audio") or {}).get("kind")
        if pkind == "stt":
            pinned_stt = pid
        elif pkind == "tts":
            pinned_tts = pid

    st_adm, adm_body = call(server, "GET", "/v1/admin/models")
    resident_ids: set[str] = set()
    if st_adm == 200 and isinstance(adm_body, dict):
        resident_ids = {
            m["id"] for m in (adm_body.get("models") or []) if isinstance(m, dict) and m.get("loaded")
        }

    stt_rows = [m for m in audio_rows if ((m.get("engine") or {}).get("audio") or {}).get("kind") == "stt"]
    tts_rows = [m for m in audio_rows if ((m.get("engine") or {}).get("audio") or {}).get("kind") == "tts"]

    st_cap, caps_body = call(server, "GET", "/v1/capabilities")
    endpoints = _dict(_dict(caps_body).get("endpoints"))
    if stt_rows:
        r.check("audio: /v1/capabilities lists audio_transcriptions",
                st_cap == 200 and "audio_transcriptions" in endpoints,
                f"got {st_cap}: { sorted(endpoints) }")
    if tts_rows:
        r.check("audio: /v1/capabilities lists audio_speech",
                st_cap == 200 and "audio_speech" in endpoints,
                f"got {st_cap}: { sorted(endpoints) }")

    # -- STT check -----------------------------------------------------------
    if not stt_rows:
        r.skip("audio: stt transcription", "no STT model served")
    else:
        if pinned_stt:
            stt_id = pinned_stt
        else:
            def _stt_rank(row: dict) -> tuple[int, int, str]:
                mid = row["id"]
                rt = (((row.get("engine") or {}).get("runtime") or {}).get("value")) or ""
                return (
                    0 if mid in resident_ids else 1,
                    0 if rt == "coreai-ane" else 1,
                    mid,
                )
            stt_id = sorted(stt_rows, key=_stt_rank)[0]["id"]

        print(f"  {DIM}stt model: {stt_id}{RESET}")
        stt_req_id = f"smoke-stt-{int(time.time())}"
        mp_body, mp_ct = _multipart_form(
            {"model": stt_id, "language": "en"},
            {"file": ("smoke.wav", _wav(freq_hz=440, seconds=0.8, rate=16000), "audio/wav")},
        )
        st_tr, tr_hdrs, tr_raw = _call_with_headers(
            server,
            "POST",
            "/v1/audio/transcriptions",
            raw_data=mp_body,
            content_type=mp_ct,
            extra_headers={"X-Request-ID": stt_req_id},
            timeout=load_timeout,
        )
        try:
            tr_json = json.loads(tr_raw) if tr_raw else {}
        except Exception:
            tr_json = {}
        perf = _dict(tr_json.get("performance"))
        acoustics = _dict(tr_json.get("acoustics"))
        r.check(
            f"audio: STT transcription ({stt_id}) -> 200 + performance & acoustics envelope",
            st_tr == 200
            and tr_hdrs.get("x-request-id") == stt_req_id
            and isinstance(tr_json.get("text"), str)
            and isinstance(tr_json.get("duration_s"), (int, float))
            and math.isfinite(float(tr_json.get("duration_s", 0.0)))
            and float(tr_json.get("duration_s", 0.0)) > 0.0
            and perf.get("model") == stt_id
            and isinstance(perf.get("latency_ms"), (int, float))
            and math.isfinite(float(perf.get("latency_ms", -1.0)))
            and isinstance(acoustics.get("rms_db"), (int, float))
            and math.isfinite(float(acoustics.get("rms_db", 0.0)))
            and isinstance(acoustics.get("pause_ratio"), (int, float)),
            f"status={st_tr} hdr_req={tr_hdrs.get('x-request-id')!r} body={tr_raw[:240]!r}",
        )

    # -- TTS + voice cache + prosody_end trajectory checks -------------------
    if not tts_rows:
        r.skip("audio: tts synthesis", "no TTS model served")
        return

    if pinned_tts:
        tts_row = by_id[pinned_tts]
    else:
        def _tts_rank(row: dict) -> tuple[int, int, int, str]:
            aud = (row.get("engine") or {}).get("audio") or {}
            has_clone = bool(aud.get("supports_ref_audio"))
            has_prosody = bool(aud.get("supports_prosody"))
            return (
                0 if (has_clone and has_prosody) else (1 if has_clone else 2),
                0 if row["id"] in resident_ids else 1,
                0 if bool(aud.get("supports_instruct")) else 1,
                row["id"],
            )
        tts_row = sorted(tts_rows, key=_tts_rank)[0]

    tts_id = tts_row["id"]
    tts_aud = (tts_row.get("engine") or {}).get("audio") or {}
    print(f"  {DIM}tts model: {tts_id}{RESET}")

    load_path = f"/v1/models/{urllib.parse.quote(tts_id, safe='')}/load?warm=true"
    st_ld, ld_body = call(server, "POST", load_path, timeout=load_timeout)
    if not r.check(
        f"audio: TTS load?warm=true ({tts_id}) -> 200",
        st_ld == 200 and _dict(ld_body).get("status") == "loaded",
        f"got {st_ld}: {ld_body}",
    ):
        return

    builtin_voices = list(tts_aud.get("builtin_voices") or [])
    supports_ref = bool(tts_aud.get("supports_ref_audio"))
    supports_prosody = bool(tts_aud.get("supports_prosody"))
    prosody_axes = list(tts_aud.get("prosody_axes") or [])

    if supports_ref:
        ref_wav = _voice_reference_wav(seconds=1.4, rate=24000)
        if builtin_voices:
            bad_body, bad_ct = _multipart_form(
                {"model": tts_id, "name": builtin_voices[0].lower()},
                {"file": ("reserved.wav", ref_wav, "audio/wav")},
            )
            st_resv, _, resv_raw = _call_with_headers(
                server, "POST", "/v1/audio/voices", raw_data=bad_body, content_type=bad_ct, timeout=60
            )
            r.check(
                "audio: built-in speaker name is reserved against overwrite (422)",
                st_resv == 422,
                f"got {st_resv}: {resv_raw[:200]!r}",
            )

        smoke_voice = f"smoke_voice_{int(time.time())}"
        reg_body, reg_ct = _multipart_form(
            {"model": tts_id, "name": smoke_voice, "ref_text": "One two three check."},
            {"file": (f"{smoke_voice}.wav", ref_wav, "audio/wav")},
        )
        st_reg, _, reg_raw = _call_with_headers(
            server, "POST", "/v1/audio/voices", raw_data=reg_body, content_type=reg_ct, timeout=60
        )
        if not r.check(
            "audio: register temporary named voice -> 201",
            st_reg == 201,
            f"got {st_reg}: {reg_raw[:200]!r}",
        ):
            return

        del_path = (
            f"/v1/audio/voices/{urllib.parse.quote(tts_id, safe='')}/"
            f"{urllib.parse.quote(smoke_voice, safe='')}"
        )
        try:
            _, refreshed_models = call(server, "GET", "/v1/models")
            refreshed_row = next(
                (m for m in (_dict(refreshed_models).get("data") or []) if m.get("id") == tts_id),
                {},
            )
            refreshed_aud = _dict(_dict(refreshed_row).get("engine")).get("audio") or {}
            reg_list = list(refreshed_aud.get("registered_voices") or [])
            merged_list = list(refreshed_aud.get("voices") or [])
            r.check(
                "audio: registered voice appears in registered_voices without displacing default",
                smoke_voice in reg_list
                and smoke_voice in merged_list
                and (not builtin_voices or (merged_list and merged_list[0] == builtin_voices[0])),
                f"registered={reg_list} voices[:3]={merged_list[:3]}",
            )

            # Clause 1: cold voice cache -> X-Audio-Voice-Cache in ("prefix_miss", "miss")
            st_c1, h_c1, pcm_c1 = _call_with_headers(
                server,
                "POST",
                "/v1/audio/speech",
                json_body={
                    "model": tts_id,
                    "input": "Wait right here.",
                    "voice": smoke_voice,
                    "response_format": "pcm",
                    "stream": True,
                },
                timeout=120,
            )
            vc1 = h_c1.get("x-audio-voice-cache")
            r.check(
                "audio: streaming PCM clause 1 -> headerless PCM16 + cold X-Audio-Voice-Cache",
                st_c1 == 200
                and len(pcm_c1) > 0
                and len(pcm_c1) % 2 == 0
                and not pcm_c1.startswith(b"RIFF")
                and vc1 in ("prefix_miss", "miss"),
                f"status={st_c1} bytes={len(pcm_c1)} cache={vc1!r}",
            )

            # Clause 2: warm voice cache -> X-Audio-Voice-Cache in ("prefix_hit", "hit")
            st_c2, h_c2, pcm_c2 = _call_with_headers(
                server,
                "POST",
                "/v1/audio/speech",
                json_body={
                    "model": tts_id,
                    "input": "All clear now.",
                    "voice": smoke_voice,
                    "response_format": "pcm",
                    "stream": True,
                },
                timeout=120,
            )
            vc2 = h_c2.get("x-audio-voice-cache")
            r.check(
                "audio: streaming PCM clause 2 -> warm X-Audio-Voice-Cache hit",
                st_c2 == 200
                and len(pcm_c2) > 0
                and len(pcm_c2) % 2 == 0
                and vc2 in ("prefix_hit", "hit"),
                f"status={st_c2} bytes={len(pcm_c2)} cache={vc2!r}",
            )

            # Clause 3: intra-clause prosody -> prosody_end trajectory preserves prefix_hit
            if supports_prosody and len(prosody_axes) >= 2:
                ax0, ax1 = prosody_axes[0], prosody_axes[1]
                st_c3, h_c3, pcm_c3 = _call_with_headers(
                    server,
                    "POST",
                    "/v1/audio/speech",
                    json_body={
                        "model": tts_id,
                        "input": "Wait, listen closely now.",
                        "voice": smoke_voice,
                        "instruct": None,
                        "prosody": {ax0: 0.75},
                        "prosody_end": {ax1: 0.85},
                        "response_format": "pcm",
                        "stream": True,
                    },
                    timeout=120,
                )
                vc3 = h_c3.get("x-audio-voice-cache")
                r.check(
                    f"audio: prosody ({ax0}) -> prosody_end ({ax1}) trajectory preserves prefix_hit",
                    st_c3 == 200
                    and len(pcm_c3) > 0
                    and len(pcm_c3) % 2 == 0
                    and vc3 == "prefix_hit",
                    f"status={st_c3} bytes={len(pcm_c3)} cache={vc3!r}",
                )
            else:
                r.skip("audio: prosody_end trajectory", "selected TTS model has no prosody_axes pack")

            # Non-streaming WAV check
            st_wav, h_wav, wav_bytes = _call_with_headers(
                server,
                "POST",
                "/v1/audio/speech",
                json_body={
                    "model": tts_id,
                    "input": "Short check.",
                    "voice": smoke_voice,
                    "response_format": "wav",
                    "stream": False,
                },
                timeout=120,
            )
            r.check(
                "audio: non-streaming WAV -> RIFF header + warm X-Audio-Voice-Cache",
                st_wav == 200
                and len(wav_bytes) > 44
                and wav_bytes[:4] == b"RIFF"
                and wav_bytes[8:12] == b"WAVE"
                and h_wav.get("x-audio-voice-cache") in ("prefix_hit", "hit"),
                f"status={st_wav} bytes={len(wav_bytes)} cache={h_wav.get('x-audio-voice-cache')!r}",
            )
        finally:
            st_del, _ = call(server, "DELETE", del_path, timeout=30)
            r.check("audio: delete temporary voice -> 200", st_del == 200, f"got {st_del}")
            st_del2, _ = call(server, "DELETE", del_path, timeout=30)
            r.check("audio: repeat delete temporary voice -> 404", st_del2 == 404, f"got {st_del2}")
    else:
        st_d1, h_d1, pcm_d1 = _call_with_headers(
            server,
            "POST",
            "/v1/audio/speech",
            json_body={
                "model": tts_id,
                "input": "Quick synthesis check.",
                "voice": "default",
                "response_format": "pcm",
                "stream": True,
            },
            timeout=120,
        )
        r.check(
            "audio: default-voice streaming PCM -> 200 + X-Audio-Voice-Cache header",
            st_d1 == 200
            and len(pcm_d1) > 0
            and len(pcm_d1) % 2 == 0
            and bool(h_d1.get("x-audio-voice-cache")),
            f"status={st_d1} bytes={len(pcm_d1)} cache={h_d1.get('x-audio-voice-cache')!r}",
        )


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--server", required=True, help="a RUNNING heylookllm (this never spawns one)")
    ap.add_argument("--arm", action="append", choices=SMOKE_ARMS,
                    help="engine arm to run; repeatable. Default: all chat generation arms (pass --arm audio for STT/TTS).")
    ap.add_argument("--model", action="append", default=[], metavar="ARM=ID",
                    help="pin an arm's model, e.g. --model gguf=google_gemma-4-E4B-it-qat-q4_0-gguf or --model audio=ID")
    ap.add_argument("--contract-only", action="store_true",
                    help="skip every model load; run only the store/contract half (seconds)")
    ap.add_argument("--load-timeout", type=int, default=900)
    args = ap.parse_args()

    server = args.server.rstrip("/")
    host = urllib.parse.urlsplit(server)
    s = socket.socket(); s.settimeout(2)
    if s.connect_ex((host.hostname, host.port or 80)) != 0:
        raise SystemExit(f"{RED}nothing listening on {server}{RESET} -- start heylookllm first "
                         "(this harness never spawns one)")
    s.close()

    r = Report()
    contract_checks(server, r)

    if not args.contract_only:
        overrides = {}
        audio_overrides: list[str] = []
        for kv in args.model:
            if "=" not in kv:
                raise SystemExit(f"--model wants ARM=ID, got {kv!r}")
            arm, mid = kv.split("=", 1)
            if arm not in SMOKE_ARMS:
                raise SystemExit(f"--model: unknown arm {arm!r} (choose from {', '.join(SMOKE_ARMS)})")
            if arm == "audio":
                audio_overrides.append(mid)
            else:
                overrides[arm] = mid
        wanted = list(args.arm) if args.arm else (list(ARMS) + (["audio"] if audio_overrides else []))
        chat_wanted = [a for a in wanted if a in ARMS]
        if chat_wanted:
            cov = classify(server)
            chosen = pick_models(server, cov.by_engine, overrides, chat_wanted, cov.resident)
            # Said BEFORE the arms run, not after: the point of the paragraph is to
            # tell you what this run is about to be evidence FOR, and a summary you
            # read after ten minutes of loads has already let you assume.
            print(f"\n{DIM}-- engine coverage ---------------------------------------{RESET}")
            print(format_coverage(cov, spanned=[a for a in ARMS if a in chosen],
                                  narrowed=bool(args.arm or args.model)))
            for arm in chat_wanted:
                if arm not in chosen:
                    r.skip(f"{arm}: whole arm", "no model of this arm is served")
                    continue
                arm_checks(server, r, arm, chosen[arm], args.load_timeout)
        if "audio" in wanted:
            audio_arm_checks(server, r, audio_overrides, args.load_timeout)

    total = r.passed + len(r.failed)
    print(f"\n{'-' * 58}")
    if r.failed:
        print(f"{RED}FAIL{RESET}  {r.passed}/{total} checks passed")
        for name, why in r.failed:
            print(f"  {RED}✗{RESET} {name}: {why}")
    else:
        print(f"{GREEN}PASS{RESET}  {r.passed}/{total} checks passed")
    missing = [n for n, _ in r.skipped if n.endswith(": whole arm")]
    if r.skipped:
        print(f"{YELLOW}{len(r.skipped)} skipped{RESET} — a skipped ENGINE is uncovered, not green:")
        for name, why in r.skipped:
            print(f"  {YELLOW}-{RESET} {name}: {why}")
    # The machine-readable signal has to agree with the banner. `return 1 if
    # failed` printed PASS and exited 0 for a run where every arm was skipped,
    # which any wrapper reads as full engine coverage -- the exact opposite of
    # what this file promises. A run the caller NARROWED (--arm / --model /
    # --contract-only) is a decision and exits on its failures alone.
    narrowed = bool(args.arm or args.model or args.contract_only)
    if missing and not narrowed:
        print(f"{RED}UNCOVERED{RESET}  {len(missing)} engine arm(s) ran no model; "
              "pass --arm to say that was deliberate")
        return 2
    return 1 if r.failed else 0


if __name__ == "__main__":
    sys.exit(main())
