"""Focused stdlib tests using tiny local tokenizers, never real model weights."""

import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from email.message import Message
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import active_models as active
import chat_memory as memory
import chat_server
from api_docs import openapi_spec
from chat_server import ChatHandler
from configuration import browser_settings, settings

ORIGINAL_SNAPSHOT = active._snapshot

TEMPLATE = (
    "{% if tools %}{{ tools | tojson }} {% endif %}"
    "{% for message in messages %}"
    "{{ message.role }} {{ message.content }} "
    "{% if message.name %}{{ message.name }} {% endif %}"
    "{% if message.tool_call_id %}{{ message.tool_call_id }} {% endif %}"
    "{% if message.tool_calls %}{{ message.tool_calls | tojson }} {% endif %}"
    "{% endfor %}"
    "{% if enable_thinking %}think {% endif %}"
    "{% if add_generation_prompt %}assistant {% endif %}"
)


def local_tokenizer(path, template=TEMPLATE):
    from tokenizers import Tokenizer, models, pre_tokenizers

    path.mkdir()
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path / "tokenizer.json"))
    config = {"tokenizer_class": "PreTrainedTokenizerFast"}
    if template:
        config["chat_template"] = template
    (path / "tokenizer_config.json").write_text(json.dumps(config))
    return path


class BackendResponse(io.BytesIO):
    def __init__(self, body=b'{"choices":[]}', status=200, content_type="application/json"):
        super().__init__(body)
        self.status = status
        self.headers = Message()
        self.headers["Content-Type"] = content_type
        self.headers["X-Chat-Input-Tokens"] = "999999"


class ChatMemoryTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory(prefix=".test-memory-", dir=ROOT)
        self.addCleanup(workspace.cleanup)
        self.workspace = Path(workspace.name)
        self.path = local_tokenizer(self.workspace / "chat")
        self.selection = {"model": "test/chat", "path": str(self.path)}
        memory.TOKENIZERS.clear()
        self.addCleanup(memory.TOKENIZERS.clear)
        self.budgets(4096, 2048)
        snapshot = patch.object(active, "_snapshot", return_value=self.path)
        snapshot.start()
        self.addCleanup(snapshot.stop)
        for target in ("mlx_lm.utils.load", "mlx_lm.utils.sharded_load",
                       "huggingface_hub.snapshot_download"):
            guard = patch(target, side_effect=AssertionError("No weights/downloads allowed"))
            guard.start()
            self.addCleanup(guard.stop)

    def budgets(self, input_tokens, output_tokens, cache_size=1):
        config = patch.object(memory, "settings", SimpleNamespace(chat=SimpleNamespace(
            max_input_tokens=input_tokens, max_output_tokens=output_tokens,
            max_tokens=5000, tokenizer_cache_size=cache_size,
        )))
        config.start()
        self.addCleanup(config.stop)

    def protect(self, messages, **options):
        return memory.protect_chat_request({"messages": messages, **options}, self.selection)

    def test_safe_defaults_and_output_precedence(self):
        self.assertEqual(settings.chat.max_input_tokens, 4096)
        self.assertEqual(settings.chat.max_output_tokens, 2048)
        for options, expected in (
            ({}, (2048, None)),
            ({"max_tokens": None}, (2048, None)),
            ({"max_tokens": 99999}, (2048, None)),
            ({"max_tokens": 7}, (7, None)),
            ({"max_completion_tokens": 99999}, (2048, 2048)),
            ({"max_tokens": 8, "max_completion_tokens": 3}, (8, 3)),
            ({"max_completion_tokens": None, "max_tokens": 9}, (9, None)),
        ):
            payload, _ = self.protect([{"role": "user", "content": "hello"}], **options)
            self.assertEqual((payload["max_tokens"], payload.get("max_completion_tokens")), expected)
        for field in ("max_tokens", "max_completion_tokens"):
            for value in (True, False, 0, -1, 1.5, "10"):
                with self.subTest(field=field, value=value), self.assertRaises(memory.ChatMemoryError) as error:
                    self.protect([{"role": "user", "content": "hello"}], **{field: value})
                self.assertEqual(error.exception.status, 400)

    def test_template_count_matches_mlx_with_tools_and_options(self):
        from mlx_lm.server import ResponseGenerator

        data = {
            "messages": [
                {"role": "developer", "content": "follow rules", "name": "policy"},
                {"role": "user", "content": [{"type": "text", "text": "hello "},
                                             {"type": "text", "text": "world"}]},
                {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "lookup", "arguments": '{"query":"hello"}'},
                }]},
                {"role": "tool", "tool_call_id": "call_1", "content": "result"},
                {"role": "assistant", "content": "answer"},
            ],
            "tools": [{"type": "function", "function": {
                "name": "lookup", "parameters": {"type": "object"},
            }}],
            "chat_template_kwargs": {"enable_thinking": True},
            "tool_choice": "auto", "response_format": {"type": "json_object"},
            "stream_options": {"include_usage": True}, "temperature": 0.7,
            "model": "untrusted/model", "stream": True,
        }
        original = copy.deepcopy(data)
        payload, headers = memory.protect_chat_request(data, self.selection)
        tokenizer = memory.TOKENIZERS[str(self.path)]
        generator = ResponseGenerator.__new__(ResponseGenerator)
        generator.model_provider = SimpleNamespace(cli_args=SimpleNamespace(chat_template_args={}))
        request = SimpleNamespace(request_type="chat", messages=copy.deepcopy(data["messages"]),
                                  tools=data["tools"], role_mapping=None)
        tokens, *_ = generator._tokenize(
            tokenizer, request, SimpleNamespace(chat_template_kwargs=data["chat_template_kwargs"]))
        self.assertEqual(int(headers["X-Chat-Input-Tokens"]), len(tokens))
        self.assertEqual(data, original)
        for key in data.keys() - {"model"}:
            self.assertEqual(payload[key], data[key])
        self.assertEqual(payload["model"], str(self.path))
        self.assertEqual(headers["X-Chat-Context-Trimmed"], "false")
        _, without_tools = self.protect([{"role": "user", "content": "hello"}])
        self.assertGreater(len(tokens), int(without_tools["X-Chat-Input-Tokens"]))

    def test_oldest_turns_removed_including_tool_pairs(self):
        self.budgets(10, 4)
        old_turn = [
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "a", "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }]},
            {"role": "tool", "tool_call_id": "a", "content": "old result"},
        ]
        # Use a plain old turn for this small budget; call JSON itself has overhead.
        old_turn[1].pop("tool_calls")
        messages = [
            {"role": "system", "content": "rules"},
            *old_turn,
            {"role": "user", "content": "recent"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "newest"},
        ]
        payload, headers = self.protect(messages)
        self.assertEqual(payload["messages"], [messages[0], *messages[-3:]])
        self.assertEqual(headers["X-Chat-Messages-Dropped"], "3")
        self.assertEqual(headers["X-Chat-Context-Trimmed"], "true")
        self.assertLessEqual(int(headers["X-Chat-Input-Tokens"]), 10)
        # A real tool call and all its results are removed together.
        old_turn[1]["tool_calls"] = [{
            "id": "a", "type": "function", "function": {"name": "lookup", "arguments": "{}"},
        }]
        self.budgets(40, 4)
        tool_history = [*old_turn, {"role": "user", "content": "newest"}]
        _, original_headers = self.protect(tool_history)
        self.budgets(int(original_headers["X-Chat-Input-Tokens"]) - 1, 4)
        payload, headers = self.protect(tool_history)
        self.assertEqual(payload["messages"], tool_history[-1:])
        self.assertEqual(headers["X-Chat-Messages-Dropped"], "3")

    def test_newest_turn_instructions_and_large_individual_inputs_fail(self):
        self.budgets(6, 4)
        histories = [
            [{"role": "user", "content": "word " * 7}],
            [{"role": "developer", "content": "word " * 7},
             {"role": "user", "content": "newest"}],
            [{"role": "system", "content": "one two three four"},
             {"role": "user", "content": "latest"}],
            [{"role": "user", "content": "one two three"},
             {"role": "assistant", "content": "four five six"}],
            [{"role": "assistant", "content": "one two three",
              "reasoning_content": "four five six seven"}],
            [{"role": "user", "content": "latest"}],
        ]
        for messages in histories[:-1]:
            with self.subTest(messages=messages), self.assertRaises(memory.ChatMemoryError) as error:
                self.protect(messages)
            self.assertEqual(error.exception.status, 413)
        # Exact boundary includes the generation prompt and role delimiters.
        self.budgets(3, 4)
        _, headers = self.protect(histories[-1])
        self.assertEqual(headers["X-Chat-Input-Tokens"], "3")
        self.budgets(2, 4)
        with self.assertRaises(memory.ChatMemoryError) as error:
            self.protect(histories[-1])
        self.assertEqual(error.exception.status, 413)

    def test_oversized_old_turn_is_discarded_not_rejected(self):
        text = ("a " * 7585) + "x"
        self.assertEqual(len(text), 15171)
        for old_message in (
            {"role": "user", "content": text},
            {"role": "user", "content": "old", "reasoning_content": text},
        ):
            messages = [
                {"role": "system", "content": "rules"},
                old_message,
                {"role": "assistant", "content": "old answer"},
                {"role": "user", "content": "newest"},
            ]
            self.budgets(4096, 4)
            payload, headers = self.protect(messages)
            self.assertEqual(payload["messages"], [messages[0], messages[-1]])
            self.assertEqual(headers["X-Chat-Context-Trimmed"], "true")
            self.assertEqual(headers["X-Chat-Messages-Dropped"], "2")
            self.assertLessEqual(int(headers["X-Chat-Input-Tokens"]), 4096)

    def test_tools_and_template_overhead_cannot_escape_input_cap(self):
        self.budgets(10, 4)
        with self.assertRaises(memory.ChatMemoryError) as error:
            self.protect([{"role": "user", "content": "hello"}],
                         tools=[{"type": "function", "function": {
                             "name": "tool", "description": "word " * 20,
                         }}])
        self.assertEqual(error.exception.status, 413)
        for kwargs in ({"tokenize": False}, {"truncation": True}, {"max_length": 1},
                       {"chat_template": "{{ '' }}"}, {"tools": []}, {"return_dict": True},
                       {"tokenizer_kwargs": {"truncation": True, "max_length": 1}}):
            with self.assertRaises(memory.ChatMemoryError) as error:
                self.protect([{"role": "user", "content": "hello"}], chat_template_kwargs=kwargs)
            self.assertEqual(error.exception.status, 400)

    def test_template_failure_invalid_tokenizer_and_missing_default_fail_closed(self):
        broken = local_tokenizer(
            self.workspace / "broken", "{{ raise_exception('incompatible roles') }}")
        cases = (broken, self.workspace / "missing")
        for path in cases:
            selection = {"model": "test/broken", "path": str(path)}
            with self.assertRaises(memory.ChatMemoryError) as error:
                memory.protect_chat_request(
                    {"messages": [{"role": "user", "content": "hello"}]}, selection)
            self.assertEqual(error.exception.status, 503)
            self.assertIn("tokenizer/template failed", str(error.exception))
        corrupt = local_tokenizer(self.workspace / "corrupt")
        (corrupt / "tokenizer.json").write_text("not JSON")
        with self.assertRaises(memory.ChatMemoryError):
            memory.protect_chat_request(
                {"messages": [{"role": "user", "content": "hello"}]},
                {"model": "test/corrupt", "path": str(corrupt)})
        with patch.object(active, "_snapshot", side_effect=active.SelectionError("not downloaded")):
            with self.assertRaises(memory.ChatMemoryError) as error:
                memory.protect_chat_request(
                    {"messages": [{"role": "user", "content": "hello"}]},
                    {"model": "not/cached", "path": None})
        self.assertEqual(error.exception.status, 503)

    def test_local_default_snapshot_is_pinned_and_cache_is_bounded(self):
        # Exercise the real configured-local-path resolver without loading weights.
        with patch.object(active.settings.chat, "model", str(self.path)):
            with patch.object(active, "_snapshot", wraps=ORIGINAL_SNAPSHOT) as resolver:
                payload, _ = memory.protect_chat_request(
                    {"messages": [{"role": "user", "content": "hello"}]},
                    {"model": str(self.path), "path": None})
                resolver.assert_called_once_with(str(self.path))
        self.assertEqual(payload["model"], str(self.path))
        other = local_tokenizer(self.workspace / "other")
        with patch.object(memory, "_load_tokenizer", wraps=memory._load_tokenizer) as loader:
            memory.protect_chat_request(
                {"messages": [{"role": "user", "content": "hello"}]},
                {"model": "test/other", "path": str(other)})
            self.protect([{"role": "user", "content": "hello"}])
            self.assertEqual(loader.call_count, 2)
            self.assertEqual(list(memory.TOKENIZERS), [str(self.path)])

    def test_no_template_uses_backend_role_mapping_exactly(self):
        from mlx_lm.server import convert_chat

        path = local_tokenizer(self.workspace / "no-template", template=None)
        data = {"messages": [{"role": "user", "content": "hello"}],
                "role_mapping": {"user": "human: ", "assistant": "bot: ", "stop": "\n"}}
        payload, headers = memory.protect_chat_request(
            data, {"model": "test/plain", "path": str(path)})
        expected = memory.TOKENIZERS[str(path)].encode(
            convert_chat(data["messages"], data["role_mapping"]))
        self.assertEqual(int(headers["X-Chat-Input-Tokens"]), len(expected))
        self.assertEqual(payload["role_mapping"], data["role_mapping"])

    def test_tokenizer_load_is_offline_and_remote_code_is_rejected(self):
        from transformers import AutoTokenizer

        with patch.object(AutoTokenizer, "from_pretrained",
                          wraps=AutoTokenizer.from_pretrained) as loader:
            self.protect([{"role": "user", "content": "hello"}])
        self.assertEqual(loader.call_args.args[0], self.path)
        self.assertTrue(loader.call_args.kwargs["local_files_only"])
        self.assertFalse(loader.call_args.kwargs["trust_remote_code"])
        remote = local_tokenizer(self.workspace / "remote")
        (remote / "tokenizer_config.json").write_text(json.dumps({
            "auto_map": {"AutoTokenizer": ["custom.Tokenizer", None]},
        }))
        with patch.object(AutoTokenizer, "from_pretrained") as loader:
            with self.assertRaises(memory.ChatMemoryError) as error:
                memory.protect_chat_request(
                    {"messages": [{"role": "user", "content": "hello"}]},
                    {"model": "remote/code", "path": str(remote)})
            self.assertEqual(error.exception.status, 503)
            loader.assert_not_called()

    def test_tokenizer_counting_and_loading_are_serialized(self):
        entered = threading.Event()
        release = threading.Event()
        second_entered = threading.Event()
        results = []
        errors = []
        count = memory._count

        def blocked_count(*args):
            if entered.is_set():
                second_entered.set()
            else:
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("Test did not release tokenizer")
            return count(*args)

        def protect():
            try:
                results.append(self.protect([{"role": "user", "content": "hello"}]))
            except Exception as exc:
                errors.append(exc)

        with patch.object(memory, "_count", side_effect=blocked_count):
            with patch.object(memory, "_load_tokenizer", wraps=memory._load_tokenizer) as loader:
                first = threading.Thread(target=protect)
                second = threading.Thread(target=protect)
                first.start()
                try:
                    self.assertTrue(entered.wait(5))
                    second.start()
                    self.assertFalse(second_entered.wait(0.1))
                finally:
                    release.set()
                    first.join(5)
                    if second.ident is not None:
                        second.join(5)
                self.assertEqual(loader.call_count, 1)
        self.assertTrue(second_entered.is_set())
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)

    def test_invalid_messages_and_nontext_parts_are_explicit(self):
        for messages in (None, [], "hello", [42], [{"content": "hello"}],
                         [{"role": "invented", "content": "hello"}],
                         [{"role": "user", "content": 4}],
                         [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}],
                         [{"role": "assistant", "content": None}],
                         [{"role": "assistant", "tool_calls": [{"function": {"arguments": "{"}}]}]):
            with self.subTest(messages=messages), self.assertRaises(memory.ChatMemoryError) as error:
                self.protect(messages)
            self.assertEqual(error.exception.status, 400)

    def web(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), partial(ChatHandler, directory=str(ROOT / "web")))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}{active.CHAT_ROUTE}"

    def test_http_headers_json_sse_backend_errors_and_no_forward_on_rejection(self):
        url = self.web()
        self.budgets(3, 4)
        body = {"messages": [{"role": "user", "content": ("a " * 7585) + "x"},
                             {"role": "user", "content": "newest"}],
                "model": "/arbitrary/path", "adapters": "bad", "draft_model": "bad",
                "max_completion_tokens": 99999}
        with patch("chat_server.read_selections", return_value={"chat": self.selection}):
            for streaming in (False, True):
                body["stream"] = streaming
                expected_body = b"data: [DONE]\n\n" if streaming else b'{"choices":[]}'
                backend = BackendResponse(
                    expected_body,
                    content_type="text/event-stream" if streaming else "application/json")
                with patch.object(active, "urlopen", return_value=backend) as forwarded:
                    with urlopen(Request(url, json.dumps(body).encode()), timeout=5) as response:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(response.headers["X-Chat-Context-Trimmed"], "true")
                        self.assertEqual(response.headers["X-Chat-Messages-Dropped"], "1")
                        self.assertEqual(response.headers["X-Chat-Input-Tokens"], "3")
                        self.assertIn("X-Chat-Context-Trimmed",
                                      response.headers["Access-Control-Expose-Headers"])
                        self.assertEqual(response.read(), expected_body)
                sent = json.loads(forwarded.call_args.args[0].data)
                self.assertEqual(sent["max_completion_tokens"], 4)
                self.assertEqual(sent["model"], str(self.path))
                self.assertIsNone(sent["adapters"])
                self.assertIsNone(sent["draft_model"])
                self.assertEqual(sent["messages"], body["messages"][-1:])
            for backend_body in (b'{"error":"busy"}', b"<html>busy</html>",
                                 b'{"choices":[]}', b"invalid", b"x" * (4 * 1024 * 1024 + 1)):
                error = HTTPError(url, 429, "busy", Message(), io.BytesIO(backend_body))
                with patch.object(active, "urlopen", side_effect=error):
                    with self.assertRaises(HTTPError) as response:
                        urlopen(Request(url, json.dumps(body).encode()), timeout=5)
                    with response.exception as result:
                        self.assertEqual(result.code, 429)
                        for name in memory.MEMORY_HEADERS:
                            self.assertIsNone(result.headers.get(name))
                        self.assertIn("application/json", result.headers["Content-Type"])
                        payload = json.loads(result.read())
                        self.assertTrue(payload["error"])
                        if backend_body == b'{"error":"busy"}':
                            self.assertEqual(payload, {"error": "busy"})
            for messages, expected in (([], 400), ([{"role": "user", "content": "word " * 10}], 413)):
                with patch.object(active, "urlopen") as forwarded:
                    with self.assertRaises(HTTPError) as response:
                        urlopen(Request(url, json.dumps({"messages": messages}).encode()), timeout=5)
                    with response.exception as result:
                        self.assertEqual(result.code, expected)
                        self.assertIn("error", json.loads(result.read()))
                        self.assertIsNone(result.headers.get("X-Chat-Context-Trimmed"))
                    forwarded.assert_not_called()
            with patch.object(memory, "_count", side_effect=RuntimeError("tokenizer failure")):
                with patch.object(active, "urlopen") as forwarded:
                    with self.assertRaises(HTTPError) as response:
                        urlopen(Request(url, json.dumps(body).encode()), timeout=5)
                    with response.exception as result:
                        self.assertEqual(result.code, 503)
                        self.assertIn("tokenizer", json.loads(result.read())["error"])
                        self.assertIsNone(result.headers.get("X-Chat-Context-Trimmed"))
                    forwarded.assert_not_called()

    def test_docs_browser_budgets_and_startup_flags(self):
        config = browser_settings()["chat"]
        self.assertEqual(config["max_input_tokens"], settings.chat.max_input_tokens)
        self.assertLessEqual(config["max_tokens"], config["max_output_tokens"])
        spec = openapi_spec({}, {})
        responses = spec["paths"][active.CHAT_ROUTE]["post"]["responses"]
        self.assertTrue({"400", "413", "429", "503"}.issubset(responses))
        self.assertEqual(set(responses["200"]["headers"]), set(memory.MEMORY_HEADERS))
        script = (ROOT / "bash" / "start.sh").read_text()
        for flag in ("prompt-cache-size", "prompt-cache-bytes", "prompt-concurrency",
                     "decode-concurrency", "max-tokens"):
            self.assertIn("--" + flag, script)

    def test_configuration_defaults_overrides_and_invalid_limits(self):
        from dynaconf import Dynaconf

        names = {
            "chat.max_input_tokens", "chat.max_output_tokens", "chat.tokenizer_cache_size",
            "chat.prompt_cache_size", "chat.prompt_cache_bytes",
            "chat.prompt_concurrency", "chat.decode_concurrency",
            "chat.max_concurrent_requests",
        }
        validators = [validator for validator in settings.validators
                      if set(validator.names).issubset(names)]
        defaults = Dynaconf(envvar_prefix=False, environments=False, validators=validators)
        defaults.validators.validate()
        self.assertEqual(defaults.chat.max_input_tokens, 4096)
        self.assertEqual(defaults.chat.max_output_tokens, 2048)
        self.assertEqual(defaults.chat.prompt_concurrency, 1)
        self.assertEqual(defaults.chat.decode_concurrency, 1)
        self.assertEqual(defaults.chat.max_concurrent_requests, 1)
        env = {**os.environ, "AISERVER_CHAT__MAX_INPUT_TOKENS": "512",
               "AISERVER_CHAT__MAX_OUTPUT_TOKENS": "128",
               "AISERVER_CHAT__PROMPT_CACHE_SIZE": "0",
               "AISERVER_CHAT__PROMPT_CACHE_BYTES": "0"}
        code = ("import sys,json; sys.path.insert(0,'src'); "
                "from configuration import browser_settings; "
                "print(json.dumps(browser_settings()['chat']))")
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env,
                                capture_output=True, text=True, check=True)
        config = json.loads(result.stdout)
        self.assertEqual(config["max_input_tokens"], 512)
        self.assertEqual(config["max_output_tokens"], 128)
        self.assertEqual(config["max_tokens"], 128)
        for name in ("MAX_INPUT_TOKENS", "MAX_OUTPUT_TOKENS", "TOKENIZER_CACHE_SIZE",
                     "PROMPT_CONCURRENCY", "DECODE_CONCURRENCY", "MAX_CONCURRENT_REQUESTS"):
            invalid = {**env, "AISERVER_CHAT__" + name: "0"}
            result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=invalid,
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("ValidationError", result.stderr)

    def test_proxy_admission_rejects_without_queueing_and_holds_slot_through_stream(self):
        url = self.web()
        entered = threading.Event()
        release = threading.Event()
        errors = []
        results = []
        request_body = json.dumps({"messages": [{"role": "user", "content": "hello"}],
                                   "stream": True}).encode()

        class BlockingResponse(BackendResponse):
            def read1(self, size=-1):
                entered.set()
                if not release.wait(5):
                    raise OSError("Test did not release stream")
                return super().read1(size)

        def first_request():
            try:
                with urlopen(Request(url, request_body), timeout=5) as response:
                    results.append(response.read())
            except Exception as exc:
                errors.append(exc)

        with patch.object(chat_server, "CHAT_SLOTS", threading.BoundedSemaphore(1)):
            with patch("chat_server.read_selections", return_value={"chat": self.selection}) as selection:
                with patch.object(active, "urlopen", side_effect=[
                    BlockingResponse(b"data: [DONE]\n\n", content_type="text/event-stream"),
                    BackendResponse(),
                ]) as forwarded:
                    thread = threading.Thread(target=first_request)
                    thread.start()
                    try:
                        self.assertTrue(entered.wait(5))
                        for _ in range(3):
                            # Invalid input would return 400 if its body were parsed.
                            with self.assertRaises(HTTPError) as error:
                                urlopen(Request(url, b"invalid JSON"), timeout=2)
                            with error.exception as response:
                                self.assertEqual(response.code, 429)
                                self.assertIn("busy", json.loads(response.read())["error"])
                                self.assertIsNone(response.headers.get("X-Chat-Context-Trimmed"))
                        self.assertEqual(selection.call_count, 1)
                        self.assertEqual(forwarded.call_count, 1)
                    finally:
                        release.set()
                        thread.join(5)
                    with urlopen(Request(url, request_body), timeout=5) as response:
                        self.assertEqual(response.code, 200)
                        response.read()
                    self.assertEqual(forwarded.call_count, 2)
        self.assertEqual(errors, [])
        self.assertEqual(results, [b"data: [DONE]\n\n"])

    def test_proxy_slot_released_on_unexpected_failure_and_disconnect(self):
        slot = threading.BoundedSemaphore(1)
        handler = ChatHandler.__new__(ChatHandler)
        handler.path = active.CHAT_ROUTE
        with patch.object(chat_server, "CHAT_SLOTS", slot):
            with patch.object(handler, "_chat_post", side_effect=RuntimeError("unexpected")):
                with self.assertRaisesRegex(RuntimeError, "unexpected"):
                    handler.do_POST()
            self.assertTrue(slot.acquire(blocking=False))
            slot.release()
            with patch.object(handler, "_chat_post", side_effect=BrokenPipeError("disconnected")):
                with self.assertRaises(BrokenPipeError):
                    handler.do_POST()
            self.assertTrue(slot.acquire(blocking=False))
            slot.release()


if __name__ == "__main__":
    unittest.main()
