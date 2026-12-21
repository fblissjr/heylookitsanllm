# tests/unit/test_chat_template_files.py
"""chat_template_files checks that need no model directory."""


_CHATML = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
           "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def test_prefix_stability_flags_what_costs_every_turn_its_cache():
    """Plan W3's lint. A generation prompt sharing nothing with the next
    turn's render of the reply (the audit's Qwen3.8 sidecar leaked a newline
    there), and a history that re-renders differently, both fail; a template
    whose generation prompt pre-fills a block the history then drops (Qwen3.5,
    gemma-4) keeps its role header and passes."""
    from heylook_llm.chat_template_files import prefix_stability

    assert prefix_stability(_CHATML)[0] is True
    prefilled = _CHATML.replace("<|im_start|>assistant\n{% endif %}",
                                "<|im_start|>assistant\n<think>\n\n</think>\n\n{% endif %}")
    assert prefix_stability(prefilled)[0] is True
    # (an expression, not a literal newline: trim_blocks eats a newline right
    # after a block tag, the very whitespace rule the real defect tripped on)
    leaked = _CHATML.replace("{% if add_generation_prompt %}<|im_start|>",
                             "{% if add_generation_prompt %}{{ '\\n' }}<|im_start|>")
    stable, why = prefix_stability(leaked)
    assert stable is False and "shares nothing" in why
    rewrites = _CHATML.replace("{{ m.content }}", "{{ m.content }}{% if loop.last %} (brief){% endif %}")
    stable, why = prefix_stability(rewrites)
    assert stable is False and "differently" in why
    assert prefix_stability(None)[0] is None


def test_thinking_replay_stability_catches_a_template_that_adds_to_replayed_thinking():
    """With Include, earlier thinking must render back exactly as the server's
    parser stored it. The pre-v2.0.570 Gemma 4 variant added a newline before
    `<channel|>` that the parser keeps, so every Include turn re-read the
    previous turn's thinking; `prefix_stability` passed it. Every bundled
    variant that replays thinking must pass, and putting that newline back in
    the Gemma variant must fail."""
    from heylook_llm.chat_template_files import prefix_stability, thinking_replay_stability
    from heylook_llm.data.chat_templates import list_bundled_variants, list_families, resolve_bundled_variant

    replaying = 0
    for family in list_families():
        for name, path in list_bundled_variants(family):
            stable, why = thinking_replay_stability(path.read_text(encoding="utf-8"))
            assert stable is not False, f"{family}/{name}: {why}"
            replaying += stable is True
    assert replaying >= 1

    fixed = resolve_bundled_variant("gemma4/01-clean-creative").read_text(encoding="utf-8")
    regressed = fixed.replace("thinking_text + '<channel|>'", "thinking_text + '\\n<channel|>'")
    assert regressed != fixed
    assert prefix_stability(regressed)[0] is True
    stable, why = thinking_replay_stability(regressed)
    assert stable is False and "round trip" in why
    assert thinking_replay_stability(_CHATML)[0] is None


def test_llama_engine_gaps_finds_calls_no_render_reaches():
    """The owner's /word block (2026-11-19): `.isalpha()` sat in a branch only
    a slash command enters, so rendering never reached it. The scan names it
    by line anyway, passes the fix built from methods the engine has, and says
    nothing (None) about a body it cannot parse."""
    from heylook_llm.chat_template_files import llama_engine_gaps

    broken = ("{%- for w in messages[-1].content.split() %}\n"
              "{%- if w.startswith('/') and w[1:2].isalpha() %}{{ w }}{% endif %}\n"
              "{%- endfor %}")
    assert llama_engine_gaps(broken) == (".isalpha() at line 2",)
    fixed = broken.replace("w[1:2].isalpha()", "w[1:2].lower() != w[1:2].upper()")
    assert llama_engine_gaps(fixed) == ()
    assert llama_engine_gaps(_CHATML) == ()
    assert llama_engine_gaps("{% for m in messages %}") is None


def test_template_sources_mark_download_state_and_in_force(tmp_path):
    """Plan W3: each copy says where it came from. A file whose bytes still
    hash to huggingface_hub's download record (a small file's etag is its git
    blob SHA-1) is downloaded; an edit makes it modified; no record is no
    record. The in-force copy is the one whose body the ladder resolved."""
    import hashlib

    from heylook_llm.chat_template_files import template_sources

    body = "{% for m in messages %}{{ m.content }}{% endfor %}"
    (tmp_path / "chat_template.jinja").write_text(body)
    record = tmp_path / ".cache" / "huggingface" / "download"
    record.mkdir(parents=True)
    blob = hashlib.sha1(b"blob %d\0" % len(body.encode()) + body.encode()).hexdigest()
    (record / "chat_template.jinja.metadata").write_text(f"abc123\n{blob}\n0\n")
    (tmp_path / "chat_template.heylook.jinja").write_text(body + "!")
    cfg = {"model_path": str(tmp_path)}

    rows = {r["source"]: r for r in template_sources("m", "mlx", cfg, body + "!")}
    assert rows["heylook override"]["in_force"] and rows["heylook override"]["provenance"] == "heylook override"
    assert rows["chat_template.jinja"]["provenance"] == "downloaded" and rows["chat_template.jinja"]["download_commit"] == "abc123"
    assert not rows["chat_template.jinja"]["in_force"]

    (tmp_path / "chat_template.jinja").write_text(body + " edited")
    rows = {r["source"]: r for r in template_sources("m", "mlx", cfg, None)}
    assert rows["chat_template.jinja"]["provenance"] == "modified since download"
    (record / "chat_template.jinja.metadata").unlink()
    assert {r["source"]: r for r in template_sources("m", "mlx", cfg, None)}["chat_template.jinja"]["provenance"] \
        == "no download record"


def test_block_system_content_warning_flags_string_only_system_branch(tmp_path):
    """A template whose system branch renders `messages[0]['content']` directly
    without iterating block-form list content emits `{'type': 'text', ...}` into
    the prompt on MLX VLM paths; `block_system_content_warning` and `view()`
    surface that warning while passing templates that branch on `is string` / `is sequence`."""
    from heylook_llm.chat_template_files import block_system_content_warning, view

    broken = (
        "{% if messages[0]['role'] == 'system' %}{{ messages[0]['content'] | trim }}\n{% endif %}"
        "{% for m in messages %}{% if m['role'] != 'system' %}{{ m['content'] }}{% endif %}{% endfor %}"
    )
    warn = block_system_content_warning(broken)
    assert warn is not None and "{'type':" in warn

    good = (
        "{% for m in messages %}"
        "{% if m['content'] is string %}{{ m['content'] }}"
        "{% else %}{% for c in m['content'] %}{{ c['text'] }}{% endfor %}{% endif %}"
        "{% endfor %}"
    )
    assert block_system_content_warning(good) is None

    (tmp_path / "chat_template.jinja").write_text(broken)
    v = view("test-vlm", "mlx", {"model_path": str(tmp_path)})
    assert any("{'type':" in n for n in v.notes)


def test_template_handles_media_matches_in_membership_list():
    """Templates using ``item['type'] in ['image', 'image_url']`` (e.g. DeepSeek-V4)
    must pass ``template_handles_media`` so operator overrides are not silently skipped."""
    from heylook_llm.chat_template_files import template_handles_media

    assert template_handles_media("item['type'] == 'image'")
    assert template_handles_media("item['type'] in ['image', 'image_url']")
    assert template_handles_media('p.type in ("audio", "text")')
    assert not template_handles_media("message['role'] == 'user'")
    assert not template_handles_media("item['type'] in ['text', 'reasoning']")


def test_template_sources_discover_local_and_bundled_variants(tmp_path):
    """Named local variants (`chat_template.heylook.<name>.jinja`) and matching
    bundled library variants appear after ladder rungs so `in_force` always
    stays owned by the winning rung, and incompatible families are excluded."""
    import json

    from heylook_llm.chat_template_files import template_sources
    from heylook_llm.data.chat_templates import resolve_bundled_variant

    assert resolve_bundled_variant("gemma4/../presets/normal") is None
    assert resolve_bundled_variant("gemma4/01-clean-creative") is not None

    vendor = "{% for m in messages %}{{ m.content }}{% endfor %}<turn|>"
    (tmp_path / "chat_template.jinja").write_text(vendor)
    (tmp_path / "chat_template.heylook.custom.jinja").write_text(vendor + " ")
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gemma4"}))
    rows = template_sources("g4", "mlx", {"model_path": str(tmp_path)}, vendor)
    by_source = {r["source"]: r for r in rows}
    assert by_source["chat_template.jinja"]["in_force"] is True
    assert by_source["variant: custom"]["provenance"] == "heylook variant"
    assert by_source["variant: custom"]["in_force"] is False
    assert by_source["library: gemma4/01-clean-creative"]["provenance"] == "bundled variant"
    assert by_source["library: gemma4/01-clean-creative"]["in_force"] is False
    assert not any(k.startswith("library: muse_glimmer_1_5/") for k in by_source)

    # Muse 1.5 matches via use_ij_pos_encoding; Muse 1.0 matches via
    # reasoning_strength; Qwen4 matches via qwen4_moe; Qwen3.8 matches via
    # qwen3_5 + reasoning_effort; plain qwen3_5, DiffusionGemma, and
    # EmbeddingGemma 2 must NOT pull in incompatible variants.
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "muse_glimmer", "vision_config": {"use_ij_pos_encoding": True}})
    )
    rows_m15 = template_sources("m15", "mlx", {"model_path": str(tmp_path)}, vendor)
    assert any(r["source"] == "library: muse_glimmer_1_5/01-clean-toggle" for r in rows_m15)

    m10_tpl = "to=self<|message|>{{ reasoning_strength | default('high') }}<|eot|>"
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "muse_glimmer"}))
    (tmp_path / "chat_template.jinja").write_text(m10_tpl)
    rows_m10 = template_sources("m10", "mlx", {"model_path": str(tmp_path)}, m10_tpl)
    assert any(r["source"] == "library: muse_glimmer_1_0/01-clean-toggle" for r in rows_m10)
    assert not any(r["source"].startswith("library: muse_glimmer_1_5/") for r in rows_m10)

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    (tmp_path / "chat_template.jinja").write_text(vendor)
    rows_q4 = template_sources("q4", "mlx", {"model_path": str(tmp_path)}, vendor)
    assert any(r["source"] == "library: qwen4/01-clean-creative" for r in rows_q4)

    q38_tpl = "{{ reasoning_effort | default('xhigh') }}<think></think><|im_end|>"
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    (tmp_path / "chat_template.jinja").write_text(q38_tpl)
    rows_q38 = template_sources("q38", "mlx", {"model_path": str(tmp_path)}, q38_tpl)
    assert any(r["source"] == "library: qwen3_8/01-clean-medium" for r in rows_q38)

    (tmp_path / "chat_template.jinja").write_text(vendor)
    for cfg_obj in (
        {"model_type": "qwen3_5"},
        {"model_type": "diffusion_gemma"},
        {"model_type": "embedding_gemma2"},
    ):
        (tmp_path / "config.json").write_text(json.dumps(cfg_obj))
        rows_other = template_sources("x", "mlx", {"model_path": str(tmp_path)}, vendor)
        assert not any(r["provenance"] == "bundled variant" for r in rows_other)


def test_preview_template_renders_off_on_diff_badges_and_errors():
    """`preview_template` renders off/on samples inside the engine-mirroring
    Jinja env, honors `preserve_thinking`, diffs against baseline, derives
    concise badges, and reports broken Jinja via `error` without raising."""
    from heylook_llm.chat_template_files import preview_template

    vendor = (
        "{%- for m in messages -%}"
        "{%- if m.role == 'assistant' and m.reasoning_content %}<|start|>assistant to=self<|message|>{{ m.reasoning_content }}<|eom|>{% endif -%}"
        "<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>"
        "{%- endfor -%}"
        "{%- if add_generation_prompt %}<|start|>assistant{% endif -%}"
    )
    cand = (
        "{%- set enable_thinking = enable_thinking | default(false) -%}"
        "{%- set preserve_thinking = true if (preserve_thinking is undefined or preserve_thinking is none) else preserve_thinking -%}"
        "{%- for m in messages -%}"
        "{%- if m.role == 'assistant' and m.reasoning_content and preserve_thinking %}<|start|>assistant to=self<|message|>{{ m.reasoning_content }}<|eom|>{% endif -%}"
        "<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>"
        "{%- endfor -%}"
        "{%- if add_generation_prompt %}{{ '<|start|>assistant' if enable_thinking else '<|start|>assistant to=user<|message|>' }}{% endif -%}"
    )

    res = preview_template(cand, baseline=vendor, baseline_source="chat_template.jinja")
    assert res["error"] is None
    assert res["preserve_thinking_supported"] is True
    assert res["preserve_thinking_default"] is True
    assert res["off"].endswith("to=user<|message|>")
    assert res["on"].endswith("<|start|>assistant")
    assert "Anchor on sound and light" in res["on"]
    assert res["delta_off_chars"] > 0
    assert "--- vendor (thinking off)" in res["diff_off"]
    assert "supports Off" in res["badges"]
    assert "keeps old thinking" in res["badges"]
    assert "prefills reply opener" in res["badges"]
    assert "no default persona" in res["badges"]

    dropped = preview_template(cand, baseline=vendor, baseline_source="chat_template.jinja", preserve_thinking=False)
    assert "Anchor on sound and light" not in dropped["on"]
    assert "drops old thinking" in dropped["badges"]

    broken = preview_template("{% for m in messages %}{{ m.content }}")
    assert broken["error"] and "jinja" in broken["error"].lower()
    assert broken.get("off") is None and broken.get("on") is None


def test_preview_badges_cover_qwen4_and_tool_call_preserve_scope():
    """Qwen 4's compact `<think></think>` opener and `Reasoning effort is set to`
    header, plus stock Gemma 4's tool-call-only `preserve_thinking` scope, must
    emit truthful badges instead of silently falling through."""
    from heylook_llm.chat_template_files import preview_template

    qwen4 = (
        "{%- set enable_thinking = enable_thinking | default(false) -%}"
        "{{- '<|im_start|>system\\nReasoning effort is set to ' ~ ('low' if enable_thinking else 'off') ~ '.<|im_end|>\\n' -}}"
        "{%- for m in messages -%}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor -%}"
        "{%- if add_generation_prompt -%}{{ '<|im_start|>assistant\\n<think>' if enable_thinking else '<|im_start|>assistant\\n<think></think>' }}{%- endif -%}"
    )
    q4_res = preview_template(qwen4)
    assert "prefills reply opener" in q4_res["badges"]
    assert "no persona (adds strength)" in q4_res["badges"]

    tool_only = (
        "{%- set enable_thinking = enable_thinking | default(false) -%}"
        "{%- set preserve_thinking = preserve_thinking | default(false) -%}"
        "{%- for m in messages -%}"
        "{%- if m.role == 'assistant' and m.reasoning_content and preserve_thinking and m.get('tool_calls') %}<|channel>thought\n{{ m.reasoning_content }}\n<channel|>{% endif -%}"
        "<|turn>{{ m.role }}\n{{ m.content }}<turn|>\n{%- endfor -%}"
        "{%- if add_generation_prompt %}<|turn>model\n{% if not enable_thinking %}<|channel>thought\n<channel|>{% endif %}{% endif -%}"
    )
    t_off = preview_template(tool_only, preserve_thinking=False)
    assert "drops old thinking" in t_off["badges"]
    t_on = preview_template(tool_only, preserve_thinking=True)
    assert "drops old thinking (plain chat; tool turns only)" in t_on["badges"]


def test_chat_template_probe_analyzers_flag_leaks_preambles_and_diversity():
    """`scripts/chat_templates.py` probe helpers detect leaked control markers,
    assistant-slop preambles, opening collapse, and distinct-n lexical diversity
    purely on CPU without loading weights."""
    import importlib.util
    from pathlib import Path
    import sys

    script = Path(__file__).resolve().parents[2] / "scripts" / "chat_templates.py"
    spec = importlib.util.spec_from_file_location("chat_templates_script", script)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)

    assert mod.find_leaked_markers("Clean prose with no markers.") == []
    assert "to=commentary" in mod.find_leaked_markers("Wait to=commentary oops <|eot|>")
    assert "<|eot|>" in mod.find_leaked_markers("Wait to=commentary oops <|eot|>")

    assert mod.has_assistant_preamble("Sure, here is a noir opening:")
    assert mod.has_assistant_preamble("Here's your list:")
    assert not mod.has_assistant_preamble("Sodium lamps bled across wet slate.")

    div = mod.compute_diversity_metrics([
        "Lint drifted across the glass drum while Spin Cycle 4 groaned.",
        "Lint drifted across the glass drum while Spin Cycle 9 hummed.",
        "Sure, here's a dark opening in zero-g.",
    ])
    assert div["n_samples"] == 3
    assert div["unique_openings"] == 2
    assert div["preamble_hits"] == 1
    assert 0.0 < div["distinct_2"] < 1.0

    summary = mod._summarize_probe_variant(
        "01-clean-creative",
        direct={"reply": "umbrella, puddle, ticket", "thinking": None, "finish_reason": "stop", "prompt_tokens": 42},
        turn1={"reply": "Storm hit.", "thinking": "keep sharp", "finish_reason": "stop", "cache": {"outcome": "miss"}},
        turn2={"reply": "Keeper woke.", "thinking": "add face", "finish_reason": "stop", "cache": {"outcome": "reused", "cached_tokens": 50, "prompt_tokens": 60}},
        samples=[{"reply": "Coins spun in zero-g.", "thinking": None, "finish_reason": "stop"}],
    )
    assert summary["off_clean"] is True
    assert summary["eos_ok"] is True
    assert summary["leaked_markers"] == []
    assert summary["t2_cache_outcome"] == "reused"
    table = mod._format_probe_table([summary])
    assert "01-clean-creative" in table and "reused" in table

    # Vision compliance evaluator + summary/table extension
    assert mod.evaluate_vision_probe("SHAPE=circle FG=red BG=blue")["ok"] is True
    assert mod.evaluate_vision_probe("Sure! SHAPE=circle FG=red BG=blue")["ok"] is False
    assert mod.evaluate_vision_probe("SHAPE=square FG=green BG=yellow")["ok"] is False
    v_summary = mod._summarize_probe_variant(
        "01-clean-creative",
        direct={"reply": "umbrella, puddle, ticket", "thinking": None, "finish_reason": "stop", "prompt_tokens": 42},
        turn1={"reply": "Storm hit.", "thinking": "keep sharp", "finish_reason": "stop", "cache": {"outcome": "miss"}},
        turn2={"reply": "Keeper woke.", "thinking": "add face", "finish_reason": "stop", "cache": {"outcome": "reused", "cached_tokens": 50, "prompt_tokens": 60}},
        samples=[{"reply": "Coins spun in zero-g.", "thinking": None, "finish_reason": "stop"}],
        vision={"reply": "SHAPE=circle FG=red BG=blue", "thinking": None, "finish_reason": "stop"},
        vision_repeat={"reply": "Red circle.", "thinking": None, "finish_reason": "stop", "cache": {"vision_feature_hits": 1}},
    )
    assert v_summary["vision"]["ok"] is True
    assert v_summary["vision"]["repeat_vision_hits"] == 1
    v_table = mod._format_probe_table([v_summary])
    assert "VisOK" in v_table and "VHit" in v_table


def test_template_summary_and_preview_reasoning_effort(tmp_path):
    """`template_sources` populates `summary` from leading Jinja comments and
    `preview_template` exposes `reasoning_effort_supported`/`values` (excluding
    off-aliases) while forwarding `reasoning_effort` under the template's depth
    variable on thinking-on renders."""
    import json

    from heylook_llm.chat_template_files import preview_template, template_sources, template_summary

    assert template_summary("{#- Muse Glimmer 1.5 -- 01: Clean baseline. -#}\nbody") == "Clean baseline."
    assert template_summary("{#\n  Template: Google Gemma 4 Canonical Chat Template\n#}\nbody") == "Google Gemma 4 Canonical Chat Template"
    assert template_summary("no comment here") is None

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "gemma4"}))
    (tmp_path / "chat_template.jinja").write_text("{% for m in messages %}{{ m.content }}{% endfor %}<turn|>")
    rows = {r["source"]: r for r in template_sources("g4", "mlx", {"model_path": str(tmp_path)}, None)}
    assert rows["chat_template.jinja"]["summary"] is None
    assert rows["library: gemma4/01-clean-creative"]["summary"]
    assert "02-preserve-thinking" not in " ".join(rows)

    depth_tpl = (
        "{%- set enable_thinking = enable_thinking | default(false) -%}"
        "{%- set reasoning_strength = reasoning_strength | default('medium', true) -%}"
        "{%- if enable_thinking and reasoning_strength not in ('off', 'low', 'medium', 'high') %}{{ raise_exception('bad') }}{% endif -%}"
        "{%- if enable_thinking and reasoning_strength != 'off' %}STRENGTH={{ reasoning_strength }}\n{% endif -%}"
        "{%- for m in messages %}{{ m.content }}\n{% endfor -%}"
    )
    res_auto = preview_template(depth_tpl)
    assert res_auto["reasoning_effort_supported"] is True
    assert set(res_auto["reasoning_effort_values"]) == {"low", "medium", "high"}
    assert "off" not in res_auto["reasoning_effort_values"]
    assert "STRENGTH=medium" in res_auto["on"]
    assert "STRENGTH=" not in res_auto["off"]

    res_high = preview_template(depth_tpl, reasoning_effort="high")
    assert "STRENGTH=high" in res_high["on"]
    assert "STRENGTH=" not in res_high["off"]

