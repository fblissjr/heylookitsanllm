"""Parity between the public wire and the internal request model.

heylook has one internal request model (`ChatRequest`, what providers are
driven with; until v1.79.66 it was also the OpenAI wire) and one public
Anthropic-shaped wire (`MessageCreateRequest`, which converts into it). Most
of their fields overlap, so every new knob is a decision made TWICE -- and
getting it wrong is silent: a knob added to ChatRequest that the wire does not
carry is unreachable by every client, and a wire field ChatRequest does not
carry never reaches the provider, with no error either way.

That has already happened in this repo in a sibling form, recorded beside
`_SAMPLER_KEYS` in `conversation_generate_api.py`: that copy drifted from
`REQUEST_SAMPLER_FIELDS` and dropped `reasoning_effort` from the only surface
that generates server-side. These
tests are the guard for the schema-level version of it. They do NOT demand the
two models be identical -- they demand every asymmetry be DECLARED, so adding
a knob to one forces a decision about the other rather than a silence.
"""

import pytest

from heylook_llm.config import ChatRequest
from heylook_llm.samplers import REQUEST_SAMPLER_FIELDS
from heylook_llm.schema.messages import MessageCreateRequest


# Knobs that exist on BOTH wires under different names. The Messages wire
# renames deliberately: `thinking` carries the switch (a bool, or Anthropic's
# object form) and the budget (`thinking.budget_tokens`, plan W7); v3 derives
# the rename in messagesParams() rather than keeping a second bag.
WIRE_ALIASES = {"enable_thinking": "thinking", "thinking_budget_tokens": "thinking",
                "thinking_prefix": "thinking"}

# Fields that live on ONE side ON PURPOSE, each with the reason. A field that
# shows up here without being added deliberately is the bug this file exists to
# catch -- the fix is to mirror it, or to add it here with why not.
#
# History worth keeping: this table once carried the OpenAI route's own knobs
# (processing_mode, return_individual, include_timing, include_performance and
# the five server-side resize params). Two of them had been exempted on
# rationales naming mechanisms that did not exist (an endpoint that was never
# built; a rename that never happened), which is the rot this file exists to
# catch. All of them left with the route in v1.79.66.
INTERNAL_ONLY = {
    "enable_thinking": "spelled `thinking` on Messages (see WIRE_ALIASES)",
    "thinking_budget_tokens": "`thinking.budget_tokens` on Messages (see WIRE_ALIASES)",
    "thinking_prefix": "`thinking.prefix` on Messages (and /v1/cache/warm)",
    "continue_final_message": (
        "explicit override of the continuation CONVENTION. Messages can still "
        "continue -- ChatRequest.is_continuation() falls back to 'final message "
        "is an assistant turn' -- it just cannot force the flag against that "
        "convention. It is reachable: /v1/conversations/{id}/generate's "
        "continue mode sets it server-side, which is how v3's Save & Continue "
        "works."
    ),
    "warm_only": (
        "prefill-only prefix cache warm flag (0 generated tokens), set exclusively by "
        "POST /v1/cache/warm (CacheWarmRequest -> warm_to_chat_request); never exposed on /v1/messages"
    ),
    "background": (
        "opportunistic warm that gives way to any request, set by the warm routes "
        "(CacheWarmRequest.background, POST /v1/conversations/{id}/warm); a reply "
        "someone waits for is never background"
    ),
    "open_final_user_turn": (
        "POST /v1/cache/warm flag (CacheWarmRequest.open_final_user_turn) that leaves the "
        "trailing user turn open before its closer so recurrent/DeltaNet caches checkpoint "
        "right after media or prefix text"
    ),
}

MESSAGES_ONLY = {
    "system": "top-level on Messages; a system ROLE in the message array internally",
    "thinking": "the Messages spelling of enable_thinking and thinking_budget_tokens "
                "(see WIRE_ALIASES)",
    "metadata": "Anthropic passthrough; the provider request has no use for it",
    "stop_sequences": "applied to the reply text at the Messages boundary "
                      "(stop_sequences.py), the same on every engine; no provider "
                      "sees it",
}

# Shared fields whose SHAPE legitimately differs -- the wire's own message and
# tool types (Anthropic shapes on MessageCreateRequest, OpenAI dicts on
# internal ChatRequest). Everything else shared must agree exactly.
STRUCTURAL_FIELDS = {"messages", "tools", "tool_choice"}


@pytest.mark.unit
class TestRequestSchemaParity:
    def test_every_sampler_knob_reaches_both_wires(self):
        """The sampler roster is the registry's (REQUEST_SAMPLER_FIELDS), never
        a hand-list here -- a knob added there must appear on both sides or a
        Messages client silently loses it."""
        missing = []
        for field in REQUEST_SAMPLER_FIELDS:
            if field not in ChatRequest.model_fields:
                missing.append(f"ChatRequest is missing {field!r}")
            messages_name = WIRE_ALIASES.get(field, field)
            if messages_name not in MessageCreateRequest.model_fields:
                missing.append(
                    f"MessageCreateRequest is missing {messages_name!r} "
                    f"(sampler knob {field!r})")
        assert not missing, "\n".join(missing)

    def test_asymmetries_are_declared(self):
        """Every field on one wire and not the other must be in the tables
        above WITH a reason. Failing here is not "fix the test" -- it means a
        knob landed on one surface and the other was never considered."""
        openai = set(ChatRequest.model_fields)  # the internal model
        messages = set(MessageCreateRequest.model_fields)

        undeclared_internal = (openai - messages) - set(INTERNAL_ONLY)
        undeclared_messages = (messages - openai) - set(MESSAGES_ONLY)
        assert not undeclared_internal, (
            f"on ChatRequest only, undeclared: {sorted(undeclared_internal)} "
            "-- no client can reach it; mirror onto MessageCreateRequest, or add "
            "to INTERNAL_ONLY with why not")
        assert not undeclared_messages, (
            f"on /v1/messages only, undeclared: {sorted(undeclared_messages)} "
            "-- mirror onto ChatRequest, or add to MESSAGES_ONLY with why not")

        # And the tables must not rot the other way: an entry for a field that
        # is now on both sides (or on neither) is a stale claim.
        stale_internal = set(INTERNAL_ONLY) - (openai - messages)
        stale_messages = set(MESSAGES_ONLY) - (messages - openai)
        assert not stale_internal, f"INTERNAL_ONLY names non-exclusive fields: {sorted(stale_internal)}"
        assert not stale_messages, f"MESSAGES_ONLY names non-exclusive fields: {sorted(stale_messages)}"

        # ...and every declared entry carries its reason.
        for table, name in ((INTERNAL_ONLY, "INTERNAL_ONLY"), (MESSAGES_ONLY, "MESSAGES_ONLY")):
            for field, reason in table.items():
                assert reason.strip(), f"{name}[{field!r}] has no reason"

    def test_shared_knobs_agree_on_type_and_default(self):
        """A knob present on both sides with different bounds is the same
        defect one step later: a value the wire accepts and the converter
        cannot carry.
        (The reasoning_effort Literal is shared for exactly this reason.)"""
        from heylook_llm.schema.messages import ThinkingConfig

        def _bounds(field_info):
            out = {}
            for meta in getattr(field_info, "metadata", ()) or ():
                for attr in ("ge", "gt", "le", "lt"):
                    val = getattr(meta, attr, None)
                    if val is not None:
                        out[attr] = val
            return out

        mismatches = []
        for field in sorted(set(ChatRequest.model_fields) & set(MessageCreateRequest.model_fields)):
            if field in STRUCTURAL_FIELDS:
                continue
            a = ChatRequest.model_fields[field]
            b = MessageCreateRequest.model_fields[field]
            if str(a.annotation) != str(b.annotation):
                mismatches.append(f"{field}: {a.annotation} vs {b.annotation}")
            elif a.default != b.default:
                mismatches.append(f"{field}: default {a.default!r} vs {b.default!r}")
            elif _bounds(a) != _bounds(b):
                mismatches.append(f"{field}: bounds {_bounds(a)!r} vs {_bounds(b)!r}")

        # Wire alias: ChatRequest.thinking_budget_tokens <-> ThinkingConfig.budget_tokens
        tb_a = ChatRequest.model_fields["thinking_budget_tokens"]
        tb_b = ThinkingConfig.model_fields["budget_tokens"]
        if _bounds(tb_a) != _bounds(tb_b):
            mismatches.append(
                f"thinking_budget_tokens vs ThinkingConfig.budget_tokens: {_bounds(tb_a)!r} vs {_bounds(tb_b)!r}"
            )
        assert not mismatches, "shared fields disagree:\n" + "\n".join(mismatches)

    def test_derived_sampler_keys_and_frontend_param_meta_parity(self):
        """Pin derived EFFECTIVE_SAMPLER_KEYS / REQUEST_SAMPLER_FIELDS against ChatRequest
        and verify frontend PARAM_META keys, requiresCap, and widget bounds stay synced with
        build_sampler_schema()."""
        import json
        from pathlib import Path
        import shutil
        import subprocess

        from heylook_llm.samplers import (
            EFFECTIVE_SAMPLER_KEYS,
            REQUEST_SAMPLER_FIELDS,
            build_sampler_schema,
        )

        expected_effective = {
            "temperature", "top_p", "top_k", "min_p", "top_n_sigma",
            "xtc_probability", "xtc_threshold", "max_tokens",
            "repetition_penalty", "repetition_context_size", "presence_penalty",
            "enable_thinking", "preserve_thinking", "reasoning_effort", "thinking_budget_tokens",
            "thinking_loop_guard", "layer_contrast",
        }
        assert set(EFFECTIVE_SAMPLER_KEYS) == expected_effective
        assert set(REQUEST_SAMPLER_FIELDS) == expected_effective | {"seed", "thinking_prefix"}

        node = shutil.which("node")
        if not node:
            pytest.skip("node not installed")

        repo_root = Path(__file__).resolve().parents[2]
        proc = subprocess.run(
            [
                node,
                "--input-type=module",
                "-e",
                "import { PARAM_META } from './frontend/js/settings.js'; console.log(JSON.stringify(PARAM_META));",
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"failed to import PARAM_META from frontend/js/settings.js: {proc.stderr}"
        param_meta = json.loads(proc.stdout)

        schema = build_sampler_schema()
        assert set(param_meta.keys()) == set(schema.keys()), (
            f"PARAM_META keys drifted from /v1/presets/schema: "
            f"only_js={sorted(set(param_meta) - set(schema))}, "
            f"only_py={sorted(set(schema) - set(param_meta))}"
        )
        cap_mismatches = [
            f"{k}: PARAM_META.requiresCap={param_meta[k].get('requiresCap')!r} vs schema.capability={schema[k]['capability']!r}"
            for k in sorted(schema)
            if param_meta[k].get("requiresCap") != schema[k]["capability"]
        ]
        assert not cap_mismatches, "PARAM_META capability drift:\n" + "\n".join(cap_mismatches)

        bound_mismatches: list[str] = []
        for k, meta in sorted(param_meta.items()):
            spec = schema[k]
            w_min = meta.get("min")
            w_max = meta.get("max")
            if w_min is not None:
                if "min" in spec and w_min < spec["min"]:
                    bound_mismatches.append(f"{k}: widget min {w_min} < server min {spec['min']}")
                if "exclusive_min" in spec and w_min <= spec["exclusive_min"]:
                    bound_mismatches.append(
                        f"{k}: widget min {w_min} <= server exclusive_min {spec['exclusive_min']}"
                    )
            if w_max is not None:
                if "max" in spec and w_max > spec["max"]:
                    bound_mismatches.append(f"{k}: widget max {w_max} > server max {spec['max']}")
                if "exclusive_max" in spec and w_max >= spec["exclusive_max"]:
                    bound_mismatches.append(
                        f"{k}: widget max {w_max} >= server exclusive_max {spec['exclusive_max']}"
                    )
        assert not bound_mismatches, "PARAM_META widget bounds outside ChatRequest:\n" + "\n".join(bound_mismatches)

    def test_every_sampler_field_carries_valid_help_metadata(self):
        from heylook_llm.samplers import REQUEST_SAMPLER_FIELDS, VALID_HELP_BADGES, build_sampler_schema

        schema = build_sampler_schema()
        assert set(schema.keys()) == set(REQUEST_SAMPLER_FIELDS)
        for key in REQUEST_SAMPLER_FIELDS:
            help_meta = schema[key].get("help")
            assert isinstance(help_meta, dict), f"{key} missing help dict"
            assert isinstance(help_meta.get("summary"), str) and help_meta["summary"].strip(), key
            assert isinstance(help_meta.get("watch_out"), str) and help_meta["watch_out"].strip(), key
            assert isinstance(help_meta.get("sweet_spot"), dict) and help_meta["sweet_spot"], key
            badges = help_meta.get("badges")
            assert isinstance(badges, list), key
            unknown = set(badges) - VALID_HELP_BADGES
            assert not unknown, f"{key} uses unknown help badges: {sorted(unknown)}"

    def test_branch_arm_params_matches_non_thinking_request_samplers(self):
        import json
        from pathlib import Path
        import shutil
        import subprocess

        from heylook_llm.schema.messages import BranchArmParams

        thinking_and_contrast = {
            "enable_thinking",
            "reasoning_effort",
            "preserve_thinking",
            "thinking_budget_tokens",
            "thinking_loop_guard",
            "thinking_prefix",
            "layer_contrast",
        }
        expected = (set(REQUEST_SAMPLER_FIELDS) - thinking_and_contrast) | {"stop_sequences"}
        assert set(BranchArmParams.model_fields) == expected, (
            f"BranchArmParams drifted from non-thinking REQUEST_SAMPLER_FIELDS: "
            f"only_arm={sorted(set(BranchArmParams.model_fields) - expected)}, "
            f"only_expected={sorted(expected - set(BranchArmParams.model_fields))}"
        )

        node = shutil.which("node")
        if not node:
            pytest.skip("node not installed")

        repo_root = Path(__file__).resolve().parents[2]
        proc = subprocess.run(
            [
                node,
                "--input-type=module",
                "-e",
                "import { PARAM_META } from './frontend/js/settings.js'; console.log(JSON.stringify(PARAM_META));",
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"failed to import PARAM_META: {proc.stderr}"
        param_meta = json.loads(proc.stdout)
        js_arm_keys = {
            k for k, m in param_meta.items()
            if m.get("section") != "thinking" and k not in {"layer_contrast", "thinking_loop_guard"}
        } | {"stop_sequences"}
        assert js_arm_keys == set(BranchArmParams.model_fields), (
            f"loom/runner.js _BRANCH_ARM_KEYS derivation drifted from BranchArmParams: "
            f"only_js={sorted(js_arm_keys - set(BranchArmParams.model_fields))}, "
            f"only_py={sorted(set(BranchArmParams.model_fields) - js_arm_keys)}"
        )
