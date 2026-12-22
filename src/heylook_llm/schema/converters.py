# src/heylook_llm/schema/converters.py
#
# Conversion between the Messages wire (schema.MessageCreateRequest /
# schema.MessageResponse) and the INTERNAL request every provider takes
# (config.ChatRequest, which still speaks OpenAI's vocabulary: content_parts,
# finish_reason). The conversion lives in the route layer so the provider
# interface never changes with the wire. The OpenAI chat route that once
# passed ChatRequest through untouched was removed in v1.79.66; ChatRequest
# stays because the providers are written against it.
#
# Flow:
#   client -> /v1/messages -> MessageCreateRequest
#     -> to_chat_request() -> ChatRequest -> provider -> chunks
#     -> from_openai_response_dict() -> MessageResponse -> client

import json
import uuid
from typing import Dict, List, Optional

from heylook_llm.config import ChatMessage, ChatRequest
from heylook_llm.schema.content_blocks import (
    AudioBlock,
    ImageBlock,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    VideoBlock,
)
from heylook_llm.schema.messages import CacheWarmRequest, MessageCreateRequest
from heylook_llm.schema.responses import (
    MessageResponse,
    PerformanceInfo,
    StopReason,
    Usage,
)
from heylook_llm.tool_calling import (
    anthropic_tool_choice_to_openai,
    anthropic_tools_to_openai,
    openai_tool_call_to_anthropic,
)


def thinking_switch(thinking) -> Optional[bool]:
    """The thinking switch from either wire form: a bool as given, the
    object form's ``type`` as a bool (or ``True`` when ``prefix`` is set with
    ``type`` absent), absent as None (the model's default)."""
    if thinking is None or isinstance(thinking, bool):
        return thinking
    if thinking.type is None:
        return True if getattr(thinking, "prefix", None) else None
    return thinking.type == "enabled"


def _image_block_to_part(block: ImageBlock) -> Optional[Dict]:
    """Convert an ImageBlock (flat or normalized from nested source) into an
    OpenAI-wire image_url content part, or None if it carries neither data nor url."""
    if block.source_type == "base64" and block.data:
        url = f"data:{block.media_type};base64,{block.data}"
    elif block.url:
        url = block.url
    else:
        return None
    return {
        "type": "image_url",
        "image_url": {"url": url} | ({"max_tokens": block.max_tokens} if block.max_tokens else {}),
    }


def _video_block_to_part(block: VideoBlock) -> Optional[Dict]:
    """Convert a VideoBlock (frames, base64, or url) to an internal input_video part."""
    payload: Dict = {}
    if block.source_type == "frames" and block.frames:
        payload["frames"] = [
            f"data:{frame.media_type};base64,{frame.data}" for frame in block.frames
        ]
    elif block.source_type == "base64" and block.data:
        payload["data"] = block.data
        if block.media_type:
            payload["media_type"] = block.media_type
    elif block.url:
        payload["url"] = block.url
        if block.media_type:
            payload["media_type"] = block.media_type
    else:
        return None
    if block.fps is not None:
        payload["fps"] = float(block.fps)
    return {"type": "input_video", "input_video": payload}


def _system_to_chat_message(system) -> Optional[ChatMessage]:
    """Convert top-level `system` (str or list[TextBlock | ImageBlock]) to a
    system ChatMessage, preserving exact block order when images are present."""
    if not system:
        return None
    if isinstance(system, str):
        return ChatMessage(role="system", content=system)
    parts: List[Dict] = []
    has_image = False
    for block in system:
        if isinstance(block, TextBlock):
            if block.text:
                parts.append({"type": "text", "text": block.text})
        elif isinstance(block, ImageBlock):
            img_part = _image_block_to_part(block)
            if img_part is not None:
                parts.append(img_part)
                has_image = True
    if not parts:
        return None
    if not has_image:
        return ChatMessage(role="system", content="\n".join(p["text"] for p in parts))
    return ChatMessage(role="system", content=parts)


def _convert_messages_list(messages) -> List[ChatMessage]:
    """Convert Messages-wire Message objects into internal ChatMessage objects."""
    chat_messages: List[ChatMessage] = []
    for msg in messages:
        if isinstance(msg.content, str):
            chat_messages.append(ChatMessage(role=msg.role, content=msg.content))
        else:
            content_parts = []
            thinking_parts: List[str] = []
            tool_calls: List[Dict] = []
            tool_results: List[ChatMessage] = []
            for block in msg.content:
                if isinstance(block, ThinkingBlock):
                    if block.thinking:
                        thinking_parts.append(block.thinking)
                elif isinstance(block, ToolUseBlock):
                    tool_calls.append({
                        "id": block.id,
                        "type": "function",
                        "function": {
                            "name": block.name,
                            "arguments": json.dumps(block.input, ensure_ascii=False),
                        },
                    })
                elif isinstance(block, ToolResultBlock):
                    if isinstance(block.content, str):
                        res_content: str | List[Dict] = block.content
                        if block.is_error:
                            if not res_content:
                                res_content = "[Error]"
                            elif not res_content.startswith("[Error]"):
                                res_content = f"[Error] {res_content}"
                    else:
                        has_image = any(isinstance(part, ImageBlock) for part in block.content)
                        if has_image:
                            res_parts: List[Dict] = []
                            for part in block.content:
                                if isinstance(part, TextBlock):
                                    res_parts.append({"type": "text", "text": part.text})
                                elif isinstance(part, ImageBlock):
                                    img_part = _image_block_to_part(part)
                                    if img_part is not None:
                                        res_parts.append(img_part)
                            if block.is_error:
                                first_text = next((p for p in res_parts if p.get("type") == "text"), None)
                                if first_text is not None:
                                    txt = first_text.get("text") or ""
                                    if not txt:
                                        first_text["text"] = "[Error]"
                                    elif not txt.startswith("[Error]"):
                                        first_text["text"] = f"[Error] {txt}"
                                else:
                                    res_parts.insert(0, {"type": "text", "text": "[Error]"})
                            res_content = res_parts
                        else:
                            text_parts = [part.text for part in block.content if isinstance(part, TextBlock)]
                            res_content = "\n".join(text_parts)
                            if block.is_error:
                                if not res_content:
                                    res_content = "[Error]"
                                elif not res_content.startswith("[Error]"):
                                    res_content = f"[Error] {res_content}"
                    tool_results.append(ChatMessage(
                        role="tool",
                        tool_call_id=block.tool_use_id,
                        content=res_content,
                    ))
                elif isinstance(block, TextBlock):
                    content_parts.append({"type": "text", "text": block.text})
                elif isinstance(block, ImageBlock):
                    img_part = _image_block_to_part(block)
                    if img_part is not None:
                        content_parts.append(img_part)
                elif isinstance(block, VideoBlock):
                    vid_part = _video_block_to_part(block)
                    if vid_part is not None:
                        content_parts.append(vid_part)
                elif isinstance(block, AudioBlock):
                    input_audio: dict = {}
                    if block.source_type == "base64" and block.data:
                        input_audio["data"] = block.data
                        if block.media_type and "/" in block.media_type:
                            input_audio["format"] = block.media_type.split("/", 1)[1]
                    elif block.url:
                        input_audio["url"] = block.url
                    else:
                        continue
                    content_parts.append({
                        "type": "input_audio",
                        "input_audio": input_audio,
                    })

            if tool_results:
                chat_messages.extend(tool_results)
                if content_parts:
                    chat_messages.append(ChatMessage(role=msg.role, content=content_parts))
            else:
                msg_content = content_parts if content_parts else ("" if tool_calls else content_parts)
                chat_messages.append(ChatMessage(
                    role=msg.role,
                    content=msg_content,
                    thinking=("".join(thinking_parts) or None) if msg.role == "assistant" else None,
                    tool_calls=(tool_calls or None) if msg.role == "assistant" else None,
                ))
    return chat_messages


def to_chat_request(request: MessageCreateRequest) -> ChatRequest:
    """Convert a new-format MessageCreateRequest to the existing ChatRequest.

    This is the key bridge: the provider layer only speaks ChatRequest,
    so we translate before handing off to the router.
    """
    chat_messages: List[ChatMessage] = []

    sys_msg = _system_to_chat_message(request.system)
    if sys_msg is not None:
        chat_messages.append(sys_msg)

    chat_messages.extend(_convert_messages_list(request.messages))

    return ChatRequest(
        model=request.model,
        messages=chat_messages,
        temperature=request.temperature,
        top_p=request.top_p,
        top_k=request.top_k,
        min_p=request.min_p,
        top_n_sigma=request.top_n_sigma,
        xtc_probability=request.xtc_probability,
        xtc_threshold=request.xtc_threshold,
        repetition_penalty=request.repetition_penalty,
        repetition_context_size=request.repetition_context_size,
        presence_penalty=request.presence_penalty,
        layer_contrast=request.layer_contrast,
        max_tokens=request.max_tokens,
        stream=request.stream,
        seed=request.seed,
        enable_thinking=thinking_switch(request.thinking),
        thinking_budget_tokens=getattr(request.thinking, "budget_tokens", None),
        thinking_prefix=getattr(request.thinking, "prefix", None),
        thinking_loop_guard=request.thinking_loop_guard,
        reasoning_effort=request.reasoning_effort,
        preserve_thinking=request.preserve_thinking,
        tools=anthropic_tools_to_openai(request.tools),
        tool_choice=anthropic_tool_choice_to_openai(request.tool_choice),
        cache_prompt=request.cache_prompt,
    )


def warm_to_chat_request(request: CacheWarmRequest) -> ChatRequest:
    """Convert a CacheWarmRequest to an internal warm-only ChatRequest."""
    chat_messages: List[ChatMessage] = []
    sys_msg = _system_to_chat_message(request.system)
    if sys_msg is not None:
        chat_messages.append(sys_msg)
    chat_messages.extend(_convert_messages_list(request.messages))
    return ChatRequest(
        model=request.model,
        messages=chat_messages,
        stream=False,
        enable_thinking=thinking_switch(request.thinking),
        thinking_budget_tokens=getattr(request.thinking, "budget_tokens", None),
        thinking_prefix=getattr(request.thinking, "prefix", None),
        reasoning_effort=request.reasoning_effort,
        preserve_thinking=request.preserve_thinking,
        tools=anthropic_tools_to_openai(request.tools),
        tool_choice=anthropic_tool_choice_to_openai(request.tool_choice),
        warm_only=True,
        background=request.background,
        open_final_user_turn=bool(request.open_final_user_turn),
    )


# OpenAI finish_reason -> Anthropic stop_reason. ONE copy on purpose: this
# lived as an inline if/elif here AND as a raw passthrough in
# messages_api.py's streaming path, so the two wires disagreed about the same
# generation -- the streaming arm reported the provider's "length" while the
# non-streaming arm reported it too, and neither was a value the Messages
# spec defines. Providers speak OpenAI's vocabulary because the internal
# ChatRequest does; the boundary that renames it is here.
STOP_REASON_FROM_FINISH_REASON: Dict[str, StopReason] = {
    "stop": "end_turn",
    "length": "max_tokens",
    "stop_sequence": "stop_sequence",
    "tool_calls": "tool_use",
    # Already-Anthropic values pass through, so a provider that learns the
    # richer vocabulary needs no change here.
    "end_turn": "end_turn",
    "max_tokens": "max_tokens",
    "tool_use": "tool_use",
}


def to_stop_reason(finish_reason: Optional[str]) -> StopReason:
    """Map a provider finish_reason onto the Messages stop_reason vocabulary.

    Unknown and absent both mean "the model stopped on its own": that is what
    an absent finish_reason has always meant on this path, and inventing a
    new value for an unrecognised one would put a non-spec string back on the
    wire -- the exact defect this function exists to remove.
    """
    default: StopReason = "end_turn"
    return STOP_REASON_FROM_FINISH_REASON.get(finish_reason or "stop", default)


def from_openai_response_dict(
    response_dict: Dict,
    metadata: Optional[Dict[str, str]] = None,
) -> MessageResponse:
    """Convert a provider-shaped (OpenAI-vocabulary) response dict to a
    MessageResponse. The dict is what the non-streaming Messages handler
    assembles from provider chunks; it never touches the wire itself.
    """
    content_blocks = []

    # Extract text and thinking from choices
    choices = response_dict.get("choices", [])
    if choices:
        choice = choices[0]
        message = choice.get("message", {})

        # Thinking content
        thinking = message.get("thinking")
        if thinking:
            content_blocks.append(ThinkingBlock(text=thinking))

        # Main text content
        text = message.get("content", "")
        if text:
            content_blocks.append(TextBlock(text=text))

        # Tool calls -> Anthropic ToolUseBlock(s)
        raw_tool_calls = message.get("tool_calls") or []
        for tc in raw_tool_calls:
            anth = openai_tool_call_to_anthropic(tc)
            content_blocks.append(ToolUseBlock(
                id=anth["id"],
                name=anth["name"],
                input=anth["input"],
            ))

    # Usage
    usage_dict = response_dict.get("usage", {})
    # `input_tokens` / `cache_read_input_tokens` are already in Anthropic's
    # sense when the caller computed them (messages_api, via
    # perf_collector.usage_counts); a bare OpenAI-shaped dict's prompt_tokens
    # is taken as-is, with nothing known about reuse.
    usage = Usage(
        input_tokens=usage_dict.get("input_tokens", usage_dict.get("prompt_tokens", 0)),
        cache_read_input_tokens=usage_dict.get("cache_read_input_tokens"),
        output_tokens=usage_dict.get("completion_tokens", 0),
        thinking_tokens=usage_dict.get("thinking_tokens"),
        content_tokens=usage_dict.get("content_tokens"),
    )

    # Performance
    performance = None
    perf_dict = response_dict.get("performance")
    if perf_dict:
        # `.get(key)` throughout, never `.get(key, 0)`: the rates defaulted to
        # 0 while the model declared them required, which made a DROPPED rate
        # indistinguishable from a measured zero -- and that is exactly what
        # made `test_rates_and_duration_are_present` unable to fail (v1.79.51).
        # Absent now means None, which the model declares and a client can see.
        # Validated WHOLE, never re-listed: build_performance already emits
        # only PerformanceInfo's declared fields, and a field list here was a
        # hand copy that silently dropped every field added after it (the W5
        # cache/speculative reports, found by their route test).
        performance = PerformanceInfo.model_validate(perf_dict)

    # Determine stop reason
    raw_finish = choices[0].get("finish_reason") if choices else None
    if any(isinstance(b, ToolUseBlock) for b in content_blocks) and raw_finish in (None, "stop", "end_turn"):
        raw_finish = "tool_calls"
    finish_reason = to_stop_reason(raw_finish)

    return MessageResponse(
        id=f"msg_{uuid.uuid4().hex[:16]}",
        model=response_dict.get("model", "unknown"),
        content=content_blocks,
        stop_reason=finish_reason,
        usage=usage,
        performance=performance,
        metadata=metadata,
    )


