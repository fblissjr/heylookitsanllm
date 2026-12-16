# src/heylook_llm/thinking_parser.py
"""
Parser for <think>...</think> thinking blocks in generated text.

Text-based only, deliberately: the tag STRINGS are the format grammar
(like the harmony/gemma channel parsers in reasoning_parser.py), while
token IDs are per-model vocabulary -- an earlier token-level mode
hardcoded Qwen3's ids (151667/151668) and silently failed to split for
any other <think>-family vocabulary.

``initial_thinking=True`` supports templates that PRE-FILL ``<think>\\n``
into the generation prompt when thinking is enabled (Qwen3.5 style): the
model's output then starts inside the block and never emits the opening
tag itself. Selection is driven by ``ModelTemplateInfo.prefills_thinking``
+ the request's effective thinking flag (see select_reasoning_parser).
"""
from typing import Any, Tuple, Optional, List


class StreamingThinkingParser:
    """
    Stateful parser for streaming thinking content.

    Tracks whether we're currently inside a <think> block and yields
    appropriate deltas for thinking vs content.
    """

    def __init__(
        self,
        initial_thinking: bool = False,
        *,
        allow_open: bool = True,
        strip_leading_open: bool = False,
        tool_exit_spec: Any = None,
    ):
        self._initial_thinking = initial_thinking
        self._allow_open = allow_open
        self._strip_leading_open = strip_leading_open
        self._tool_exit_spec = tool_exit_spec
        self.reset()

    def process_chunk(self, chunk_text: str) -> list[Tuple[str, str]]:
        """
        Process a chunk of streamed text and return deltas.

        Args:
            chunk_text: The next chunk of generated text

        Returns:
            List of tuples (delta_type, text) where delta_type is 'thinking' or 'content'
        """
        if not chunk_text:
            return []

        self.buffer += chunk_text
        results = []

        if self._at_output_start:
            # Strip an echoed `<think>` only at byte 0 of a prefilled thinking
            # stream (Qwen4/Qwen3.5): hold while the buffer is still a strict
            # prefix of `<think>`, then resolve once and never strip later ones.
            if "<think>".startswith(self.buffer) and self.buffer != "<think>":
                return []
            if self.buffer.startswith("<think>"):
                self.buffer = self.buffer[7:]
            self._at_output_start = False

        while True:
            if not self.in_thinking and not self.thinking_complete:
                # Looking for <think> start
                if '<think>' in self.buffer:
                    idx = self.buffer.index('<think>')
                    # Emit any content before <think>
                    if idx > 0:
                        results.append(('content', self.buffer[:idx]))
                    self.buffer = self.buffer[idx + 7:]  # Skip <think>
                    self.in_thinking = True
                else:
                    # Check if buffer might contain partial <think> tag
                    # Keep last 6 chars in case of partial match
                    if len(self.buffer) > 6:
                        # No <think> found and buffer is long enough - emit as content
                        emit_len = len(self.buffer) - 6
                        results.append(('content', self.buffer[:emit_len]))
                        self.buffer = self.buffer[emit_len:]
                    break

            elif self.in_thinking:
                spec = self._tool_exit_spec
                if spec is None:
                    # Inside thinking block, looking for </think>
                    if '</think>' in self.buffer:
                        idx = self.buffer.index('</think>')
                        # Emit thinking content
                        if idx > 0:
                            results.append(('thinking', self.buffer[:idx]))
                        self.buffer = self.buffer[idx + 8:]  # Skip </think>
                        self.in_thinking = False
                        self.thinking_complete = True
                    else:
                        # Check for partial </think> tag
                        if len(self.buffer) > 8:
                            emit_len = len(self.buffer) - 8
                            results.append(('thinking', self.buffer[:emit_len]))
                            self.buffer = self.buffer[emit_len:]
                        break
                else:
                    open_m = spec.open_marker
                    close_m = spec.close_marker
                    think_idx = self.buffer.find('</think>')
                    open_idx = self.buffer.find(open_m)
                    if open_idx == -1 or (think_idx >= 0 and think_idx < open_idx):
                        if think_idx >= 0:
                            if think_idx > 0:
                                results.append(('thinking', self.buffer[:think_idx]))
                            self.buffer = self.buffer[think_idx + 8:]
                            self.in_thinking = False
                            self.thinking_complete = True
                        else:
                            keep = max(8, len(open_m) - 1)
                            if len(self.buffer) > keep:
                                emit_len = len(self.buffer) - keep
                                results.append(('thinking', self.buffer[:emit_len]))
                                self.buffer = self.buffer[emit_len:]
                            break
                    else:
                        if open_idx > 0:
                            results.append(('thinking', self.buffer[:open_idx]))
                            self.buffer = self.buffer[open_idx:]
                            continue
                        body = self.buffer[len(open_m):]
                        close_in_body = body.find(close_m)
                        think_in_body = body.find('</think>')
                        if think_in_body >= 0 and (close_in_body == -1 or think_in_body < close_in_body):
                            results.append(('thinking', self.buffer[:len(open_m) + think_in_body]))
                            self.buffer = self.buffer[len(open_m) + think_in_body + 8:]
                            self.in_thinking = False
                            self.thinking_complete = True
                            continue
                        state = spec.head_state(body)
                        if state == "reject":
                            results.append(('thinking', open_m))
                            self.buffer = body
                            continue
                        if state == "pending":
                            break
                        if close_in_body == -1:
                            break
                        call_end = len(open_m) + close_in_body + len(close_m)
                        after = self.buffer[call_end:]
                        after_stripped = after.lstrip(" \t\r\n")
                        if not after_stripped:
                            break
                        if after_stripped.startswith('</think>'):
                            results.append(('content', self.buffer[:call_end]))
                            self.buffer = after_stripped[8:]
                            self.in_thinking = False
                            self.thinking_complete = True
                            continue
                        if after_stripped.startswith(open_m):
                            results.append(('content', self.buffer[:call_end]))
                            self.buffer = self.buffer[call_end:]
                            self.in_thinking = False
                            self.thinking_complete = True
                            continue
                        if '</think>'.startswith(after_stripped) or open_m.startswith(after_stripped):
                            break
                        results.append(('thinking', self.buffer[:call_end]))
                        self.buffer = self.buffer[call_end:]
                        continue

            else:
                # Thinking complete, everything else is content
                if self.buffer:
                    results.append(('content', self.buffer))
                    self.buffer = ""
                break

        return results

    def flush(self) -> list[Tuple[str, str]]:
        """
        Flush any remaining buffer content.

        Call this when the stream ends to get any remaining content.

        Returns:
            List of tuples (delta_type, text)
        """
        results = []
        if self.buffer:
            spec = self._tool_exit_spec
            if self.in_thinking and spec is not None and self.buffer.startswith(spec.open_marker):
                body = self.buffer[len(spec.open_marker):]
                close_in_body = body.find(spec.close_marker)
                if (
                    close_in_body >= 0
                    and spec.head_state(body) == "match"
                    and not body[close_in_body + len(spec.close_marker):].strip()
                ):
                    results.append(('content', self.buffer))
                    self.buffer = ""
                    self.in_thinking = False
                    self.thinking_complete = True
                    return results
            if self.in_thinking:
                results.append(('thinking', self.buffer))
            else:
                results.append(('content', self.buffer))
            self.buffer = ""
        return results

    def reset(self):
        """Reset parser state for reuse."""
        self.buffer = ""
        self.in_thinking = self._initial_thinking
        self.thinking_complete = (not self._initial_thinking) and (not self._allow_open)
        self._at_output_start = bool(self._initial_thinking and self._strip_leading_open)


class HybridThinkingParser:
    """ReasoningParser adapter over StreamingThinkingParser (text-based;
    see module docstring).

    The name and the ``token_id`` parameter survive from the retired
    token-level mode so existing call sites and the ReasoningParser
    protocol stay stable; ``token_id`` is ignored.

    Declared-specials stripping is NOT here: its rolling holdback -- born in
    this class, because the inner parser's tag-holdback splits specials
    across deltas -- now serves all four parsers as
    ``reasoning_parser.StripSpecials``, which the factory composes over this
    one (docs/parser_strip_unification.md).
    """

    def __init__(
        self,
        initial_thinking: bool = False,
        *,
        allow_open: bool = True,
        strip_leading_open: bool = False,
        tool_exit_spec: Any = None,
    ):
        self._parser = StreamingThinkingParser(
            initial_thinking=initial_thinking,
            allow_open=allow_open,
            strip_leading_open=strip_leading_open,
            tool_exit_spec=tool_exit_spec,
        )

    def process_chunk(
        self, text: str, token_id: Optional[int] = None
    ) -> List[Tuple[str, str]]:
        return [d for d in self._parser.process_chunk(text) if d[1]]

    def flush(self) -> List[Tuple[str, str]]:
        return [d for d in self._parser.flush() if d[1]]

    def reset(self):
        self._parser.reset()
