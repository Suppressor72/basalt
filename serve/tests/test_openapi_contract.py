"""Validate both sides of HTTP exchanges against the document from the same listener."""
import http.client
import json
import unittest
from unittest.mock import patch

from jsonschema import Draft202012Validator

from serve.engine.errors import QueueFull, QueueTimeout
from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.handler_routes import WEB_PATHS
from serve.service import Service
from serve.tests.test_completions_stream import ndjson
from serve.tests.test_openapi import TEMPLATE, public_routes
from serve.tests.test_sleep_control import ControlledEngine
from serve.util.text import ByteTokenizer

MESSAGES = [{"role": "user", "content": "Hi"}]
CHAT = {"messages": MESSAGES}
SESSION = "/v1/completions/stream"
KOBOLD = {"prompt": "Hi", "stop_sequence": ["STOP"], "max_length": 32}


def exchange(server, path, body=None):
    connection = http.client.HTTPConnection(*server.server_address[:2], timeout=10)
    try:
        media = "application/x-ndjson" if isinstance(body, bytes) else "application/json"
        data = json.dumps(body) if isinstance(body, dict) else body
        connection.request("GET" if body is None else "POST", path, data, {"Content-Type": media})
        response = connection.getresponse()
        return response.status, response.headers, response.read()
    finally:
        connection.close()


def document(server):
    status, _, raw = exchange(server, "/openapi.json")
    assert status == 200
    return json.loads(raw)


class Contract(unittest.TestCase):
    def start(self, *, split=False, keyed=False, controls=False):
        tok = ByteTokenizer()
        engine = ControlledEngine(tok) if controls else MockEngine(tok, "Hello STOP more", max_context=4096)
        self.svc = Service(engine, tok, ChatTemplate.from_file(TEMPLATE), model_name="demo")
        if keyed:
            self.svc.api_key = "test"
        self.server = serve(self.svc, port=0, web_port=0 if split else None)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.spec = document(self.server)
        self.paths = self.spec["paths"]

    def validator(self, schema):
        return Draft202012Validator({**schema, "components": self.spec["components"]})

    def check(self, target, body=None, *, status=200, invalid=False, media="application/json"):
        path = target.split("?")[0]
        if path.startswith("/v1/models/"):
            path = "/v1/models/{model}"
        operation = self.paths[path]["get" if body is None else "post"]
        if body is not None:
            content = operation["requestBody"]["content"]
            if isinstance(body, bytes):
                doc = content["application/x-ndjson"]
                self.validator(doc["schema"]).validate(body.decode())
                for i, line in enumerate(body.splitlines()):
                    schema = doc["x-next-line-schema" if i else "x-first-line-schema"]
                    self.validator(schema).validate(json.loads(line))
            else:
                validator = self.validator(content["application/json"]["schema"])
                if invalid:
                    self.assertFalse(validator.is_valid(body), (path, body))
                else:
                    validator.validate(body)
        code, headers, data = exchange(self.server, target, body)
        self.assertEqual(code, status, (path, data[:300]))
        response = operation["responses"][str(code)]
        self.assertEqual(headers.get_content_type(), media)
        for name in ("X-Request-Id", "Retry-After"):
            if name in headers:
                self.assertIn(name, response["headers"])
        if status in (429, 503):
            self.assertGreaterEqual(int(headers["Retry-After"]), 0)
        if code == 200 and "X-Request-Id" in response.get("headers", {}):
            self.assertTrue(headers.get("X-Request-Id"))
        doc = response["content"][media]
        result = json.loads(data) if media == "application/json" else data.decode()
        self.validator(doc["schema"]).validate(result)
        if media != "text/event-stream":
            return result
        validator = self.validator(doc["x-event-schema"])
        records = [line[6:] for line in result.splitlines() if line.startswith("data: ")]
        if path in (SESSION, "/v1/chat/completions", "/v1/completions"):
            self.assertEqual(records.pop(), "[DONE]")
        self.assertTrue(records)
        events = [json.loads(record) for record in records]
        for event in events:
            validator.validate(event)
        return events

    def test_document(self):
        self.start()
        self.assertEqual(self.spec["security"], [])
        ids = set()
        for path, methods in self.paths.items():
            for method, operation in methods.items():
                with self.subTest(path=path, method=method):
                    self.assertNotIn(operation["operationId"], ids)
                    ids.add(operation["operationId"])
                    self.assertIn("200", operation["responses"])
                    for response in operation["responses"].values():
                        self.assertTrue(response["content"])
                        for media in response["content"].values():
                            Draft202012Validator.check_schema(media["schema"])
                    if method == "post":
                        self.assertTrue(operation["requestBody"]["content"])
                    params = [(p["in"], p["name"].lower()) for p in operation.get("parameters", [])]
                    self.assertEqual(len(params), len(set(params)))
        for name, schema in self.spec["components"]["schemas"].items():
            with self.subTest(name=name):
                Draft202012Validator.check_schema(schema)
        for name in ("Error", "Usage", "ChatCompletion", "ChatChunk", "ResponseObject", "MessagesResponse",
                     "CountTokensResponse", "Tokens", "Health"):
            self.assertFalse(self.validator(self.spec["components"]["schemas"][name]).is_valid({}), name)

    def test_split_and_auth(self):
        self.start(split=True, keyed=True)
        web = document(self.server.web)
        self.assertEqual(set(self.paths) & set(web["paths"]), {"/health"})
        self.assertEqual(set(self.paths) | set(web["paths"]), {path for _, path in public_routes()})
        self.assertFalse(WEB_PATHS.intersection(self.paths))
        self.assertIn("/v1/load", web["paths"])
        self.assertIn("/v1/chat/completions", self.paths)
        self.assertEqual(exchange(self.server, "/status")[0], 404)
        self.assertEqual(exchange(self.server.web, "/v1/models")[0], 404)
        for spec in (self.spec, web):
            self.assertEqual(spec["security"], [{"bearerAuth": []}, {"apiKey": []}])
            self.assertEqual(spec["paths"]["/health"]["get"]["security"], [])
        self.assertEqual(self.paths["/api/extra/version"]["get"]["security"], [])
        self.check("/api/extra/version")
        for path in ("/props", "/slots", "/v1/models"):
            self.check(path, status=401)

    def test_discovery_and_utilities(self):
        self.start()
        for path in ("/health", "/metrics", "/props?model=demo", "/slots", "/status", "/v1/status", "/v1/models",
                     "/v1/models/demo", "/api/extra/version"):
            with self.subTest(path=path):
                self.check(path)
        self.assertIn("# TYPE", self.check("/metrics?format=prometheus", media="text/plain"))
        self.check("/props?model=missing", status=404)
        self.check("/metrics?model=missing", status=404)
        tokens = self.check("/tokenize", {"content": "Hi"})
        self.assertEqual(self.check("/detokenize", tokens)["content"], "Hi")
        self.check("/apply-template", CHAT)
        self.check("/api/extra/tokencount", {"prompt": "Hi"})
        self.check("/v1/messages/count_tokens", CHAT)

    def test_generation(self):
        self.start()
        kobold = self.spec["components"]["schemas"]["KoboldRequest"]["properties"]
        self.assertTrue({"stop_sequence", "max_length", "trim_stop"} <= kobold.keys())
        self.assertNotIn("stop", kobold)
        for path, body in (("/v1/chat/completions", CHAT), ("/v1/messages", CHAT),
                           ("/v1/completions", {"prompt": "Hi"}), ("/v1/responses", {"input": "Hi"})):
            with self.subTest(path=path):
                self.check(path, body)
                request = {**body, "stream": True}
                if path == "/v1/chat/completions":
                    request["stream_options"] = {"include_usage": True}
                events = self.check(path, request, media="text/event-stream")
                if path == "/v1/chat/completions":
                    self.assertIsNone(events[-2]["usage"])
                    self.assertEqual(events[-1]["choices"], [])
                elif path == "/v1/messages":
                    self.assertEqual(events[-1]["type"], "message_stop")
                elif path == "/v1/responses":
                    self.assertEqual(events[-1]["type"], "response.completed")
        for kind in ("agent_message", "compaction", "context_compaction"):
            item = {"type": kind, "content": [{"type": "input_text", "text": "Earlier"}]}
            self.check("/v1/responses", {"input": [item, *MESSAGES]})
        self.assertEqual(self.check("/api/v1/generate", KOBOLD)["results"][0]["text"], "Hello ")
        events = self.check("/api/extra/generate/stream", KOBOLD, media="text/event-stream")
        self.assertEqual(events[-1]["text"], "Hello ")
        self.check(SESSION, ndjson({"stream": False}, {"prompt": "Hi"}))
        self.check(SESSION, ndjson({}, {"prompt": "Hi"}), media="text/event-stream")

    def test_rejected_inputs(self):
        self.start()
        for path, body in (
            ("/v1/responses", {"input": [{}]}), ("/v1/responses", {"input": "Hi", "background": True}),
            ("/v1/responses", {"input": "Hi", "previous_response_id": "old"}),
            ("/v1/responses", {"input": "Hi", "conversation": "old"}),
            ("/v1/responses", {"input": "Hi", "prompt": {"id": "old"}}),
            ("/v1/messages", {"messages": [{}]}), ("/v1/messages/count_tokens", {"messages": [{}]}),
            ("/v1/chat/completions", {**CHAT, "logprobs": True, "top_logprobs": -1}),
            ("/v1/chat/completions", {**CHAT, "top_logprobs": 1}),
            ("/v1/messages", {**CHAT, "top_logprobs": 1}),
            ("/v1/chat/completions", {"messages": []}), ("/v1/completions", {"prompt": "Hi", "max_tokens": -2}),
            ("/api/extra/tokencount", {}), ("/api/v1/generate", {}), ("/api/extra/generate/stream", {}),
            ("/detokenize", {"tokens": [-1]}), ("/v1/vram", {"reserve_mib": -1}),
            ("/v1/answer_now", {"request_id": 2}),
        ):
            with self.subTest(path=path, body=body):
                self.check(path, body, status=400, invalid=True)

    def test_queue_errors(self):
        self.start()
        for exception, status in ((QueueFull, 429), (QueueTimeout, 503)):
            with patch.object(self.server.router, "join", side_effect=exception("busy")):
                for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                    with self.subTest(path=path, status=status):
                        self.check(path, {"input": "Hi"} if path == "/v1/responses" else CHAT, status=status)

    def test_controls(self):
        self.start(controls=True)
        router = self.server.router
        self.addCleanup(router.stop)
        with patch.object(self.svc, "_sleep_fits", return_value=None):
            self.check("/sleep", {})
            self.check("/wake", {})
        self.check("/pause", {})
        self.check("/v1/chat/completions", CHAT, status=503)
        self.check("/wake", {})
        with patch.object(self.svc.engine, "trace", side_effect=ValueError("disabled")):
            self.check("/v1/trace", {}, status=409)
        with patch.object(self.svc.engine, "trace", side_effect=TimeoutError("timeout")):
            self.check("/v1/trace", {}, status=504)
        with patch.object(self.svc.engine, "trace", return_value={"path": "dump"}):
            self.check("/v1/trace", {})
        with patch.object(self.svc.engine, "clear_cache", create=True, return_value={}):
            self.check("/v1/cache/clear", {})
        with patch.object(router, "vram", return_value={"status": "pending", "reserve_mib": 10}) as vram:
            self.check("/v1/vram", {"reserve_mib": 10}, status=202)
            vram.assert_called_once_with(10)
            vram.return_value = {"status": "ok"}
            self.check("/v1/vram", {"reserve_mib": None})
            vram.assert_called_with(None)
        live = router.live.open("sample", session="test")
        try:
            self.check("/v1/answer_now", {"session_id": "test"})
            self.assertTrue(live.answer_now.is_set())
        finally:
            router.live.close(live)
        self.check("/v1/answer_now", {"request_id": "sample"}, status=409)
        self.check("/v1/answer_now", {"request_id": "other"}, status=404)
        self.check("/v1/unload", {})
        self.check("/v1/load", {})
