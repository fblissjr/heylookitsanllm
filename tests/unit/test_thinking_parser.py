# tests/unit/test_thinking_parser.py
"""
Unit tests for the <think>-block thinking parser
(StreamingThinkingParser + the HybridThinkingParser wrapper).

The plain-text, complete-block, split-tag, long-block and angle-bracket
cases are rows of test_reasoning_parser.py TestParserInvariants (CORPUS
"think" and TOKEN_FREE), which run them through the factory's
HybridThinkingParser, the adapter over StreamingThinkingParser.
"""
import pytest
from heylook_llm.thinking_parser import (
    StreamingThinkingParser,
    HybridThinkingParser,
)


class TestStreamingThinkingParser:
    """Tests for the StreamingThinkingParser class."""

    def test_reset(self):
        """Reset should allow parser reuse."""
        parser = StreamingThinkingParser()

        # First use
        parser.process_chunk("<think>First</think>Content1")
        parser.flush()

        # Reset and reuse
        parser.reset()
        results = []
        results.extend(parser.process_chunk("<think>Second</think>Content2"))
        results.extend(parser.flush())

        results = [(t, txt) for t, txt in results if txt]
        full_text = ''.join(txt for _, txt in results)
        assert "Second" in full_text or "Content2" in full_text
        assert "First" not in full_text

    def test_content_before_thinking(self):
        """Content before thinking block should be emitted as content."""
        parser = StreamingThinkingParser()
        results = []

        results.extend(parser.process_chunk("Prefix"))
        results.extend(parser.process_chunk("<think>"))
        results.extend(parser.process_chunk("Thinking"))
        results.extend(parser.process_chunk("</think>"))
        results.extend(parser.process_chunk("Suffix"))
        results.extend(parser.flush())

        results = [(t, txt) for t, txt in results if txt]

        content_text = ''.join(txt for t, txt in results if t == 'content')
        thinking_text = ''.join(txt for t, txt in results if t == 'thinking')

        assert "Prefix" in content_text
        assert "Suffix" in content_text
        assert "Thinking" in thinking_text


class TestEdgeCases:
    """Edge cases through the streaming parser (the production path)."""

    def _run(self, chunks):
        p = StreamingThinkingParser()
        out = []
        for ch in chunks:
            out += p.process_chunk(ch)
        out += p.flush()
        content = "".join(x for k, x in out if k == "content")
        thinking = "".join(x for k, x in out if k == "thinking")
        return content, thinking

    def test_unclosed_think_tag_flushes_to_thinking(self):
        # streaming semantics: an opened-never-closed block is thinking at
        # flush (abort mid-thought), unlike the old regex extractor
        content, thinking = self._run(["<think>never closed, stream aborts"])
        assert content == ""
        assert thinking == "never closed, stream aborts"


class TestHybridThinkingParser:
    """Text-based contract: token_id is accepted and IGNORED (the retired
    token-level mode hardcoded Qwen3 vocab ids and silently failed to split
    for any other <think>-family vocabulary)."""

    def _collect(self, parser, chunks, token_ids=None):
        results = []
        for i, ch in enumerate(chunks):
            tid = token_ids[i] if token_ids else None
            results.extend(parser.process_chunk(ch, token_id=tid))
        results.extend(parser.flush())
        thinking = ''.join(t for k, t in results if k == 'thinking')
        content = ''.join(t for k, t in results if k == 'content')
        return content, thinking

    def test_splits_markers_even_with_foreign_token_ids(self):
        # the regression the hardcoded-id mode caused: token ids present but
        # from a different vocab -> the split must still happen on TEXT
        parser = HybridThinkingParser()
        content, thinking = self._collect(
            parser,
            ['<think>', 'Thinking', '</think>', 'Answer'],
            token_ids=[11, 22, 33, 44],
        )
        assert thinking == 'Thinking'
        assert content == 'Answer'


class TestUnclosedThinkToolExit:
    """Tool calls emitted before </think> exit reasoning cleanly without false positives."""

    def _run(self, text: str, parser_name: str, *, char_by_char: bool = False):
        from heylook_llm.tool_calling import tool_exit_spec

        spec = tool_exit_spec(parser_name)
        parser = HybridThinkingParser(initial_thinking=True, tool_exit_spec=spec)
        chunks = list(text) if char_by_char else [text]
        out = []
        for ch in chunks:
            out.extend(parser.process_chunk(ch))
        out.extend(parser.flush())
        content = "".join(t for k, t in out if k == "content")
        thinking = "".join(t for k, t in out if k == "thinking")
        return content, thinking

    @pytest.mark.parametrize("char_by_char", [False, True])
    def test_qwen4_unclosed_think_tool_call_exits_to_content(self, char_by_char):
        raw = (
            "Need to inspect the file.\n"
            "<tool_call>\n<function=edit_file>\n<parameter=path>\na.py\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        content, thinking = self._run(raw, "qwen4", char_by_char=char_by_char)
        assert thinking == "Need to inspect the file.\n"
        assert content.startswith("<tool_call>\n<function=edit_file>")
        assert content.endswith("</tool_call>")

    @pytest.mark.parametrize("char_by_char", [False, True])
    def test_json_tools_unclosed_think_with_late_close_drops_close(self, char_by_char):
        raw = 'Checking preset.\n<tool_call>{"name": "get_preset", "arguments": {"name": "a"}}</tool_call>\n</think>'
        content, thinking = self._run(raw, "json_tools", char_by_char=char_by_char)
        assert thinking == "Checking preset.\n"
        assert content == '<tool_call>{"name": "get_preset", "arguments": {"name": "a"}}</tool_call>'

    @pytest.mark.parametrize("char_by_char", [False, True])
    def test_multiple_tool_calls_before_close_both_exit(self, char_by_char):
        raw = (
            "Two calls.\n"
            "<tool_call>\n<function=a>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=b>\n</function>\n</tool_call>"
        )
        content, thinking = self._run(raw, "qwen4", char_by_char=char_by_char)
        assert thinking == "Two calls.\n"
        assert content.count("<tool_call>") == 2
        assert content.count("</tool_call>") == 2

    @pytest.mark.parametrize("char_by_char", [False, True])
    def test_mention_draft_and_truncated_calls_stay_in_thinking(self, char_by_char):
        mention = "Maybe call <tool_call> edit_file later.</think>Hi"
        c1, t1 = self._run(mention, "qwen4", char_by_char=char_by_char)
        assert t1 == "Maybe call <tool_call> edit_file later."
        assert c1 == "Hi"

        draft = (
            "Suppose I emit <tool_call>\n<function=edit_file>\n</function>\n</tool_call>\n"
            "Wait, no, I should check first.</think>Done"
        )
        c2, t2 = self._run(draft, "qwen4", char_by_char=char_by_char)
        assert "<function=edit_file>" in t2
        assert "Wait, no, I should check first." in t2
        assert c2 == "Done"

        truncated = "Thinking...\n<tool_call>\n<function=edit_file>\n<parameter=path>\na.py"
        c3, t3 = self._run(truncated, "qwen4", char_by_char=char_by_char)
        assert c3 == ""
        assert "<function=edit_file>" in t3
