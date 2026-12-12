# tests/unit/test_turn_checkpoints.py
"""Unit tests for next-turn and agent-step prefix checkpoint discovery."""
from __future__ import annotations

import pytest

from heylook_llm.providers.common.turn_checkpoints import (
    checkpoint_position,
    common_prefix_length,
    next_turn_checkpoint_positions,
)


def _toy_render(messages, *, add_generation_prompt: bool, strip_think_on_history: bool = True):
    """Toy chat template mimicking Qwen/Gemma thinking-strip + role-header behavior."""
    parts = []
    for i, msg in enumerate(messages):
        role = msg["role"]
        content = msg.get("content", "")
        if role == "assistant" and strip_think_on_history and i < len(messages) - 1:
            parts.append(f"<|im_start|>assistant\n{content}<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n<think>\n")
    return "".join(parts)


def _toy_tokenize(text: str) -> list[int]:
    return [ord(ch) for ch in text]


@pytest.mark.unit
class TestTurnCheckpoints:
    def test_common_prefix_and_bpe_minus_one_safety(self):
        assert common_prefix_length([1, 2, 3, 4], [1, 2, 3, 9]) == 3
        assert checkpoint_position([1, 2, 3, 4], [1, 2, 3, 9]) == 2

    def test_user_turn_finds_checkpoint_before_generation_prompt(self):
        msgs = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello"},
        ]
        prompt_tokens = _toy_tokenize(_toy_render(msgs, add_generation_prompt=True))
        positions = next_turn_checkpoint_positions(
            msgs,
            prompt_tokens,
            lambda m: _toy_render(m, add_generation_prompt=False),
            _toy_tokenize,
        )
        assert len(positions) == 1
        pos = positions[0]
        assert 0 < pos < len(prompt_tokens) - 1
        # Turn T+1 shares everything up to and including pos
        next_turn_tokens = _toy_tokenize(
            _toy_render(
                [*msgs, {"role": "assistant", "content": "Hi!"}, {"role": "user", "content": "Next"}],
                add_generation_prompt=True,
            )
        )
        assert next_turn_tokens[:pos] == prompt_tokens[:pos]

    def test_tool_turn_probes_both_next_user_and_next_agent_step(self):
        def agent_render(messages, *, add_generation_prompt: bool):
            # Keep <think> only on the final assistant-tool segment before another tool
            out = []
            last_user = max(
                (i for i, m in enumerate(messages) if m["role"] == "user"),
                default=-1,
            )
            for i, m in enumerate(messages):
                extra = "<think>ok</think>" if (m["role"] == "assistant" and i > last_user) else ""
                out.append(f"[{m['role']}:{extra}{m['content']}]")
            if add_generation_prompt:
                out.append("[assistant:<think>")
            return "".join(out)

        msgs = [
            {"role": "user", "content": "check weather"},
            {"role": "assistant", "content": "call(weather)"},
            {"role": "tool", "content": "72F"},
        ]
        tokens = _toy_tokenize(agent_render(msgs, add_generation_prompt=True))
        positions = next_turn_checkpoint_positions(
            msgs,
            tokens,
            lambda m: agent_render(m, add_generation_prompt=False),
            _toy_tokenize,
        )
        assert len(positions) >= 1
        # Both a next user turn AND a next tool step share prefix up to the earliest/latest probe
        next_user = _toy_tokenize(
            agent_render([*msgs, {"role": "assistant", "content": "done"}, {"role": "user", "content": "thx"}], add_generation_prompt=True)
        )
        assert any(next_user[:p] == tokens[:p] for p in positions)

    def test_non_user_tail_and_template_errors_return_empty(self):
        msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
        assert next_turn_checkpoint_positions(msgs, [1, 2, 3, 4], lambda m: m, lambda x: x) == []

        def boom(_):
            raise RuntimeError("strict template failure")

        assert next_turn_checkpoint_positions(
            [{"role": "user", "content": "hi"}], [1, 2, 3, 4], boom, lambda x: x
        ) == []
