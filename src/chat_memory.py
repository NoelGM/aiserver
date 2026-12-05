"""Offline token budgets for every request sent through the chat proxy."""

import copy
import json
import threading
from collections import OrderedDict
from pathlib import Path

from configuration import settings

TOKENIZER_LOCK = threading.Lock()
TOKENIZERS = OrderedDict()
MEMORY_HEADERS = (
    "X-Chat-Context-Trimmed", "X-Chat-Messages-Dropped",
    "X-Chat-Input-Tokens", "X-Chat-Input-Token-Limit", "X-Chat-Output-Token-Limit",
)


class ChatMemoryError(ValueError):
    """An invalid or uncountable request must not reach the backend."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def _load_tokenizer(path):
    # Use MLX-LM's wrapper, including model-specific chat_template_type support,
    # but not utils.load_tokenizer, which can download repository files.
    from active_models import _json
    from mlx_lm.tokenizer_utils import load

    if _json(path / "tokenizer_config.json").get("auto_map"):
        raise ValueError("Tokenizers requiring remote code are not supported.")
    return load(path, tokenizer_config_extra={
        "local_files_only": True, "trust_remote_code": False,
    })


def _tokenizer(path):
    key = str(path)
    while len(TOKENIZERS) > settings.chat.tokenizer_cache_size:
        TOKENIZERS.popitem(last=False)
    if key not in TOKENIZERS:
        # Evict before loading to keep the retained cache bounded during a switch.
        while len(TOKENIZERS) >= settings.chat.tokenizer_cache_size:
            TOKENIZERS.popitem(last=False)
        TOKENIZERS[key] = _load_tokenizer(path)
    TOKENIZERS.move_to_end(key)
    return TOKENIZERS[key]


def _validate(data):
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ChatMemoryError("messages must be a nonempty array.")
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in (
                "system", "developer", "user", "assistant", "tool", "function"):
            raise ChatMemoryError("Each message must have a supported OpenAI role.")
        content = message.get("content")
        if isinstance(content, list):
            if any(not isinstance(part, dict) or part.get("type") != "text"
                   or not isinstance(part.get("text"), str) for part in content):
                raise ChatMemoryError("Only text content parts are supported by MLX-LM.")
        elif content is not None and not isinstance(content, str):
            raise ChatMemoryError("Message content must be text, text parts or null.")
        if content is None and not message.get("tool_calls") and not message.get("function_call"):
            raise ChatMemoryError("A message requires content or a tool/function call.")
        for field in ("name", "tool_call_id"):
            if field in message and not isinstance(message[field], str):
                raise ChatMemoryError(f"Message {field} must be a string.")
        if message.get("tool_calls") is not None:
            calls = message["tool_calls"]
            if not isinstance(calls, list):
                raise ChatMemoryError("tool_calls must be an array.")
            for call in calls:
                if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
                    raise ChatMemoryError("Each tool call requires a function object.")
                arguments = call["function"].get("arguments")
                if arguments is not None and not isinstance(arguments, str):
                    raise ChatMemoryError("Tool function arguments must be a JSON string.")
                if arguments:
                    try:
                        json.loads(arguments)
                    except ValueError as exc:
                        raise ChatMemoryError("Tool function arguments must contain valid JSON.") from exc
    if data.get("tools") is not None and not isinstance(data["tools"], list):
        raise ChatMemoryError("tools must be an array.")
    kwargs = data.get("chat_template_kwargs")
    if kwargs is not None and (not isinstance(kwargs, dict) or {
            "tokenize", "tools", "add_generation_prompt", "return_tensors",
            "return_dict", "truncation", "max_length", "padding", "chat_template",
            "tokenizer_kwargs", "return_assistant_tokens_mask",
    }.intersection(kwargs)):
        raise ChatMemoryError("chat_template_kwargs contains invalid tokenization overrides.")
    mapping = data.get("role_mapping")
    if mapping is not None and (not isinstance(mapping, dict)
                               or any(not isinstance(value, str) for value in mapping.values())):
        raise ChatMemoryError("role_mapping must map roles to strings.")


def _output_budget(payload):
    for field in ("max_tokens", "max_completion_tokens"):
        value = payload.get(field)
        if value is not None:
            if type(value) is not int or value < 1:
                raise ChatMemoryError(f"{field} must be a positive integer.")
            payload[field] = min(value, settings.chat.max_output_tokens)
    if payload.get("max_tokens") is None:
        payload["max_tokens"] = min(settings.chat.max_tokens, settings.chat.max_output_tokens)


def _count(tokenizer, messages, payload):
    from mlx_lm.server import convert_chat, process_message_content

    if tokenizer.has_chat_template:
        normalized = copy.deepcopy(messages)
        process_message_content(normalized)
        tokens = tokenizer.apply_chat_template(
            normalized, tools=payload.get("tools"), tokenize=True,
            add_generation_prompt=True, **(payload.get("chat_template_kwargs") or {}),
        )
    else:
        tokens = tokenizer.encode(convert_chat(messages, payload.get("role_mapping")))
    if not isinstance(tokens, list) or any(type(token) is not int for token in tokens):
        raise ValueError("Tokenizer did not return a list of token IDs.")
    return len(tokens)


def _groups(messages):
    instructions = []
    turns = []
    for index, message in enumerate(messages):
        if message["role"] in ("system", "developer"):
            instructions.append(index)
        else:
            if not turns or message["role"] == "user":
                turns.append([])
            turns[-1].append(index)
    return instructions, turns


def _oversized_message(tokenizer, messages, limit):
    for index, message in enumerate(messages):
        content = message.get("content") or ""
        if isinstance(content, list):
            content = "".join(part["text"] for part in content)
        fields = [content]
        for name, value in message.items():
            if name not in ("role", "content") and value is not None:
                fields.append(value if isinstance(value, str)
                              else json.dumps(value, ensure_ascii=False))
        if sum(len(tokenizer.encode(field, add_special_tokens=False))
               for field in fields) > limit:
            return index
    return None


def protect_chat_request(data, selection):
    """Cap generation and trim old turns using the captured model's tokenizer.

    Args:
        data (dict): OpenAI-compatible request, never modified in place.
        selection (dict): Captured selection with a pinned path or startup model.

    Returns:
        tuple: Backend payload pinned to the counted snapshot and response headers.

    Raises:
        ChatMemoryError: 400 for invalid input, 413 for an oversized retained message or
            retained context, 503 for local tokenizer/template failures.
    """
    _validate(data)
    payload = copy.deepcopy(data)
    _output_budget(payload)
    limit = settings.chat.max_input_tokens
    try:
        from active_models import _snapshot

        path = (Path(selection["path"]).expanduser().resolve() if selection["path"]
                else _snapshot(selection["model"]))
        if not path.is_dir():
            raise ValueError("The active model's local directory is missing.")
        payload["model"] = str(path)
        with TOKENIZER_LOCK:
            tokenizer = _tokenizer(path)
            instructions, turns = _groups(payload["messages"])
            remaining = list(turns)
            messages = payload["messages"]
            count = _count(tokenizer, messages, payload)
            oversized = (_oversized_message(tokenizer, messages, limit)
                         if count <= limit else None)
            while (count > limit or oversized is not None) and len(remaining) > 1:
                remaining.pop(0)
                keep = set(instructions + [index for turn in remaining for index in turn])
                messages = [message for index, message in enumerate(payload["messages"])
                            if index in keep]
                count = _count(tokenizer, messages, payload)
                oversized = (_oversized_message(tokenizer, messages, limit)
                             if count <= limit else None)
            if oversized is not None:
                raise ChatMemoryError(
                    f"Retained message {oversized} exceeds the input token limit "
                    f"({limit}); shorten it explicitly.", status=413)
            if count > limit:
                raise ChatMemoryError(
                    f"Instructions, tools and the most recent turn exceed the input "
                    f"token limit ({limit}); shorten them explicitly.", status=413)
    except ChatMemoryError:
        raise
    except Exception as exc:
        # Tokenizer libraries use heterogeneous exceptions (including Jinja errors).
        # Fail closed, never approximate a token count or forward an unbounded prompt.
        raise ChatMemoryError(f"Active model tokenizer/template failed: {exc}", status=503) from exc
    dropped = len(payload["messages"]) - len(messages)
    payload["messages"] = messages
    return payload, {
        "X-Chat-Context-Trimmed": "true" if dropped else "false",
        "X-Chat-Messages-Dropped": str(dropped),
        "X-Chat-Input-Tokens": str(count),
        "X-Chat-Input-Token-Limit": str(limit),
        "X-Chat-Output-Token-Limit": str(settings.chat.max_output_tokens),
    }
