"""The K/V budget refusal on a STREAMED request. The stream's status line is already 200 when the engine refuses, so
what a client retries on is the type of the error event in the band: the Anthropic one only for overloaded_error."""
import json
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import request_err  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.handler import serve  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
KV_BUSY = ("elastic KV: 172527 cells would take the sessions' KV past the --kv-max-mib 12288 budget "
           "(13372 MiB with this request)")
KV_FLOOR = ("elastic KV: 245766 cells of KV (+76 MiB) would take the expert cache below the 292 slots the next "
            "prompt chunk needs (296 now, 0 MiB free above the reserve)")
REFUSALS = (KV_BUSY, KV_FLOOR)     # the sessions' budget, and the expert cache's floor
BROKEN = "verify: a device wait timed out (mid chain: kind 2, line 69, block 3); the window is discarded"


class RefusingEngine(MockEngine):
    """Refuses the request as its first act, before any content - the engine's ordering for an admission refusal."""

    def __init__(self, tokenizer, err: str, **kw):
        super().__init__(tokenizer, "xy", **kw)
        self.err = err

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        raise request_err(self.err)
        yield 0


def streamed(path, body, err):
    """(status, the raw response text) of one streamed request against an engine that refuses with `err`."""
    tok = ByteTokenizer()
    svc = Service(RefusingEngine(tok, err, max_context=4096), tok, ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))
    httpd = serve(svc, port=0)
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}{path}",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read().decode()
    finally:
        httpd.shutdown()
        httpd.server_close()


AGAIN = "send the request again later"
class KvBusyStream(unittest.TestCase):
    BODY = {"model": "basalt", "stream": True, "max_tokens": 20, "messages": [{"role": "user", "content": "hi"}]}

    def anthropic_errors(self, text):
        return [d["error"] for d in (json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: "))
                if d.get("type") == "error"]

    def test_anthropic_stream_names_the_type_a_client_retries_on(self):
        for err in REFUSALS:
            with self.subTest(err=err[:52]):
                status, text = streamed("/v1/messages", self.BODY, err)
                self.assertEqual(status, 200)                # the status line went out before the engine refused
                self.assertEqual(self.anthropic_errors(text)[0]["type"], "overloaded_error")
                self.assertIn(err, self.anthropic_errors(text)[0]["message"])

    def test_chat_stream_carries_the_error_in_the_band(self):
        # the status line is gone, so the refusal is an error event in the stream - never a second status line
        # written into the open stream
        for err in REFUSALS:
            with self.subTest(err=err[:52]):
                status, text = streamed("/v1/chat/completions", self.BODY, err)
                self.assertEqual(status, 200)
                self.assertIn(AGAIN, text)
                self.assertIn(err, text)
                self.assertEqual(text.count("HTTP/1.1"), 0)
                self.assertTrue(text.rstrip().endswith("data: [DONE]"))

    def test_responses_stream_fails_with_the_reason(self):
        body = {"model": "basalt", "stream": True, "max_output_tokens": 20, "input": "hi"}
        for err in REFUSALS:
            with self.subTest(err=err[:52]):
                status, text = streamed("/v1/responses", body, err)
                self.assertEqual(status, 200)
                self.assertIn("response.failed", text)
                self.assertIn(AGAIN, text)
                self.assertEqual(text.count("HTTP/1.1"), 0)

    def test_a_broken_engine_is_not_made_retryable(self):
        # an engine failure on each path: api_error on the Anthropic one (not retried), and no "send it again"
        _, text = streamed("/v1/messages", self.BODY, BROKEN)
        self.assertEqual(self.anthropic_errors(text)[0]["type"], "api_error")
        _, text = streamed("/v1/chat/completions", self.BODY, BROKEN)
        self.assertIn("timed out", text)
        self.assertNotIn(AGAIN, text)


if __name__ == "__main__":
    unittest.main()
